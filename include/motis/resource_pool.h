#pragma once

#include <deque>
#include <mutex>
#include <vector>

#include "utl/helpers/algorithm.h"
#include "utl/verify.h"

#include "ctx/condition_variable_any.h"

#include "motis/ctx_data.h"

#ifdef NO_DATA
#undef NO_DATA
#endif

namespace motis {

template <typename T>
struct resource_pool {
  struct entry {
    bool has_features(unsigned const needed) const {
      return (features_ & needed) == needed;
    }

    T res_{};
    unsigned features_{0U};
    bool is_free_{true};
  };

  struct lease {
    explicit lease(resource_pool const& p, unsigned const needed_features = 0U)
        : pool_{p}, entry_{p.take(needed_features)} {}
    ~lease() { pool_.give_back(entry_); }

    lease(lease const&) = delete;
    lease& operator=(lease const&) = delete;

    T& operator*() const { return entry_.res_; }
    T* operator->() const { return &entry_.res_; }

    resource_pool const& pool_;
    entry& entry_;
  };

  template <typename Init>
  void init(unsigned const n, Init&& fn) {
    init(std::vector<unsigned>(n, 0U), [&](T& r, unsigned) { fn(r); });
  }

  template <typename Init>
  void init(std::vector<unsigned> const& features, Init&& fn) {
    utl::verify(!features.empty(),
                "resource_pool: needs at least one resource");
    entries_ = std::vector<entry>(features.size());
    for (auto i = 0U; i != features.size(); ++i) {
      entries_[i].features_ = features[i];
      fn(entries_[i].res_, features[i]);
    }
  }

  bool empty() const { return entries_.empty(); }

  bool has_features(unsigned const needed) const {
    return utl::any_of(entries_,
                       [&](entry const& e) { return e.has_features(needed); });
  }

  lease acquire(unsigned const needed_features = 0U) const {
    return lease{*this, needed_features};
  }

private:
  struct waiter {
    unsigned needed_features_{0U};
    entry* entry_{nullptr};
    ctx::condition_variable_any<ctx_data> cv_{};
  };

  entry& take(unsigned const needed) const {
    utl::verify(has_features(needed),
                "resource_pool: no resource with features {}", needed);

    auto l = std::unique_lock{mutex_};
    auto const it = utl::find_if(entries_, [&](entry const& e) {
      return e.is_free_ && e.has_features(needed);
    });
    if (it != end(entries_)) {
      it->is_free_ = false;
      return *it;
    }

    auto w = waiter{.needed_features_ = needed};
    waiting_.push_back(&w);
    w.cv_.wait(l, [&]() { return w.entry_ != nullptr; });
    return *w.entry_;
  }

  void give_back(entry& e) const {
    auto const l = std::lock_guard{mutex_};
    auto const it = utl::find_if(waiting_, [&](waiter const* w) {
      return e.has_features(w->needed_features_);
    });
    if (it == end(waiting_)) {
      e.is_free_ = true;
      return;
    }
    auto& w = **it;
    waiting_.erase(it);
    w.entry_ = &e;
    w.cv_.notify_one();
  }

  mutable std::mutex mutex_;
  mutable std::vector<entry> entries_;
  mutable std::deque<waiter*> waiting_;
};

}  // namespace motis
