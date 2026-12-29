#include "motis/rt_update.h"

#include <filesystem>
#include <variant>

#include "boost/asio/co_spawn.hpp"
#include "boost/asio/detached.hpp"
#include "boost/asio/experimental/parallel_group.hpp"
#include "boost/asio/io_context.hpp"
#include "boost/asio/this_coro.hpp"
#include "boost/asio/use_awaitable.hpp"
#include "boost/beast/core/buffers_to_string.hpp"

#include "fmt/chrono.h"

#include "utl/helpers/algorithm.h"
#include "utl/read_file.h"
#include "utl/timer.h"
#include "utl/verify.h"
#include "utl/visit.h"

#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/rt/rt_transfer_rules.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/raptor.h"
#endif

#include "motis/config.h"
#include "motis/data.h"
#include "motis/elevators/update_elevators.h"
#include "motis/http_cache.h"
#include "motis/http_req.h"
#include "motis/railviz.h"
#include "motis/repeat.h"
#include "motis/rt/auser.h"
#include "motis/rt/rt_metrics.h"
#include "motis/tag_lookup.h"

namespace n = nigiri;
namespace asio = boost::asio;
namespace fs = std::filesystem;
using asio::awaitable;

namespace motis {

asio::awaitable<ptr<elevators>> update_elevators(config const& c,
                                                 data const& d,
                                                 n::rt_timetable& new_rtt,
                                                 http_cache* cache) {
  utl::verify(c.has_elevators() && c.timetable_,
              "elevator update requires settings for timetable + elevators");
  auto feed_bodies = std::vector<std::string>{};
  for (auto const& [name, feed] : c.get_elevators()->feeds_) {
    if (!feed.url_.has_value()) {
      feed_bodies.emplace_back(read_inline_or_file(*feed.init_));
    } else {
      auto const& url = *feed.url_;
      try {
        auto res = co_await cached_http_GET(
            cache, fmt::format("elevators|{}", url), boost::urls::url{url},
            feed.headers_.value_or(headers_t{}),
            std::chrono::seconds{feed.http_timeout_},
            std::chrono::seconds{feed.max_stale_age_});
        if (res.status_ == http_cache::status::kStale) {
          n::log(n::log_lvl::error, "motis.rt",
                 "elevator fetch failed, using cached version: feed={}, "
                 "url={}, error={}",
                 name, url, res.download_error_);
        }
        feed_bodies.emplace_back(std::move(res.decoded_body_));
      } catch (std::exception const& e) {
        n::log(n::log_lvl::error, "motis.rt",
               "elevator fetch failed, ignoring feed: feed={}, url={}, "
               "error={}",
               name, url, e.what());
      }
    }
  }
  co_return update_elevators(c, d, feed_bodies, new_rtt);
}

std::string get_cache_key(auto&& ep) {
  return fmt::format("{}|{}", ep.tag_, ep.ep_.url_);
}

void count_and_log_fetch(auto const& ep,
                         std::string_view const protocol,
                         http_cache::result const& res) {
  switch (res.status_) {
    case http_cache::status::kDownloaded: break;
    case http_cache::status::kNotModified:
      ep.metrics_.updates_not_modified_.Increment();
      break;
    case http_cache::status::kStale:
      ep.metrics_.updates_error_.Increment();
      ep.metrics_.updates_stale_.Increment();
      n::log(n::log_lvl::error, "motis.rt",
             "{} FETCH ERROR: tag={}, url={}, error={} - using cached version "
             "(confirmed {:%FT%TZ})",
             protocol, ep.tag_, ep.ep_.url_, res.download_error_,
             std::chrono::floor<std::chrono::seconds>(res.confirmed_at_));
      break;
  }
}

// Stale data counts as error (see count_and_log_fetch).
void count_applied_update(auto const& ep, http_cache::result const& res) {
  if (res.status_ != http_cache::status::kStale) {
    ep.metrics_.updates_successful_.Increment();
    ep.metrics_.last_update_timestamp_.SetToCurrentTime();
  }
}

std::string get_dump_path(auto&& ep) {
  auto const normalize = [](std::string const& x) {
    auto ret = std::string{};
    ret.resize(x.size());
    for (auto [to, from] : utl::zip(ret, x)) {
      auto const c = from;
      if (('0' <= c && c <= '9') ||  //
          ('a' <= c && c <= 'z') ||  //
          ('A' <= c && c <= 'Z')) {
        to = c;
      } else {
        to = '_';
      }
    }
    return ret;
  };
  return fmt::format("dump_rt/{}-{}", ep.tag_, normalize(ep.ep_.url_));
}

struct gtfs_rt_endpoint {
  config::timetable::dataset::rt ep_;
  n::source_idx_t src_;
  std::string tag_;
  gtfsrt_metrics metrics_;
};

struct auser_endpoint {
  config::timetable::dataset::rt ep_;
  n::source_idx_t src_;
  std::string tag_;
  vdvaus_metrics metrics_;
};

using endpoints_t = std::vector<std::variant<gtfs_rt_endpoint, auser_endpoint>>;

using stats_t = std::variant<n::rt::statistics, n::rt::vdv_aus::statistics>;

bool finalize_rtt([[maybe_unused]] config const& c,
                  n::timetable const& tt,
                  n::rt_timetable& rtt) {
  n::rt::resolve_conflicts(tt, rtt);
  rtt.update_lbs(tt);
#if defined(NIGIRI_CUDA)
  auto& uploads = rtt.gpu_rtt_.ptrs_;
  uploads.clear();
  try {
    auto const n_gpus = static_cast<int>(c.get_gpus().size());
    for (auto device = 0; device != n_gpus; ++device) {
      uploads.emplace_back(n::routing::gpu::make_gpu_rtt(tt, rtt, device));
    }
    return true;
  } catch (std::exception const& e) {
    n::log(n::log_lvl::error, "motis.rt", "GPU rt timetable upload failed: {}",
           e.what());
    uploads.clear();
  }
#endif
  return false;
}

endpoints_t make_endpoints(config const& c, data& d) {
  auto endpoints = endpoints_t{};
  auto const metric_families = rt_metric_families{d.metrics_->registry_};
  for (auto const& [tag, dataset] : c.timetable_->datasets_) {
    if (dataset.rt_.has_value()) {
      auto const src = d.tags_->get_src(tag);
      for (auto const& ep : *dataset.rt_) {
        switch (ep.protocol_) {
          case config::timetable::dataset::rt::protocol::gtfsrt:
            endpoints.push_back(gtfs_rt_endpoint{
                ep, src, tag, gtfsrt_metrics{tag, metric_families}});
            break;
          case config::timetable::dataset::rt::protocol::siri_json:
          case config::timetable::dataset::rt::protocol::siri: [[fallthrough]];
          case config::timetable::dataset::rt::protocol::auser:
            endpoints.push_back(auser_endpoint{
                ep, src, tag, vdvaus_metrics{tag, metric_families}});
            break;
        }
      }
    }
  }
  return endpoints;
}

// Applies the dumped rt bodies (dump_rt/) of all endpoints synchronously.
void apply_canned(data& d, endpoints_t const& endpoints, n::rt_timetable& rtt) {
  fmt::println("WARNING: READING CANNED RT");

  auto const stats = utl::to_vec(endpoints, [&](auto&& ep) -> stats_t {
    try {
      return utl::visit(
          ep,
          [&](gtfs_rt_endpoint const& g) -> stats_t {
            auto const path = get_dump_path(g);
            auto const body = utl::read_file(path.c_str());
            if (body.has_value()) {
              return n::rt::gtfsrt_update_buf(*d.tt_, rtt, g.src_, g.tag_,
                                              *body);
            } else {
              return n::rt::statistics{.parser_error_ = true};
            }
          },
          [&](auser_endpoint const& a) -> stats_t {
            auto const path = get_dump_path(a);
            auto& auser = d.auser_->at(a.ep_.url_);
            auto const body = utl::read_file(path.c_str());
            if (body.has_value()) {
              return auser.consume_update(*body, rtt);
            } else {
              return n::rt::vdv_aus::statistics{.error_ = true};
            }
          });
    } catch (std::exception const& e) {
      std::cout << "EXCEPTION: " << e.what() << "\n";
      return n::rt::statistics{.parser_error_ = true};
    }
  });

  for (auto const [s, ep] : utl::zip(stats, endpoints)) {
    utl::visit(
        ep,
        [&](gtfs_rt_endpoint const& g) {
          n::log(n::log_lvl::info, "motis.rt",
                 "GTFS-RT update stats for tag={}, url={}: {}", g.tag_,
                 g.ep_.url_, fmt::streamed(std::get<n::rt::statistics>(s)));
        },
        [&](auser_endpoint const& a) {
          n::log(n::log_lvl::info, "motis.rt",
                 "VDV AUS update stats for tag={}, url={}:\n{}", a.tag_,
                 a.ep_.url_,
                 fmt::streamed(std::get<n::rt::vdv_aus::statistics>(s)));
        });
  }
}

awaitable<void> update_rt(config const& c,
                          data& d,
                          bool const dump_rt,
                          endpoints_t const& endpoints,
                          http_cache* cache) {
  auto executor = co_await asio::this_coro::executor;
  // Create new real-time timetable.
  auto const today = std::chrono::time_point_cast<date::days>(
      std::chrono::system_clock::now());
  auto rtt = std::make_unique<n::rt_timetable>(
      c.timetable_->incremental_rt_update_
          ? n::rt_timetable{*d.rt_->rtt_}
          : n::rt::create_rt_timetable(*d.tt_, today));

  // Schedule updates for each real-time endpoint.
  auto const timeout = std::chrono::seconds{c.timetable_->http_timeout_};
  auto const max_stale_age =
      std::chrono::seconds{c.timetable_->rt_max_stale_age_};

  if (c.timetable_->canned_rt_) {
    apply_canned(d, endpoints, *rtt);
  } else if (!endpoints.empty()) {
    auto awaitables = utl::to_vec(
        endpoints,
        [&](std::variant<gtfs_rt_endpoint, auser_endpoint> const& x) {
          return boost::asio::co_spawn(
              executor,
              [&]() -> awaitable<std::variant<n::rt::statistics,
                                              n::rt::vdv_aus::statistics>> {
                auto ret = std::variant<n::rt::statistics,
                                        n::rt::vdv_aus::statistics>{};
                co_await std::visit(
                    utl::overloaded{
                        [&](gtfs_rt_endpoint const& g) -> awaitable<void> {
                          g.metrics_.updates_requested_.Increment();
                          try {
                            auto const res = co_await cached_http_GET(
                                cache, get_cache_key(g),
                                boost::urls::url{g.ep_.url_},
                                g.ep_.headers_.value_or(headers_t{}), timeout,
                                max_stale_age);
                            count_and_log_fetch(g, "RT", res);
                            auto const& body = res.decoded_body_;
                            if (dump_rt) {
                              std::ofstream{get_dump_path(g)}.write(
                                  body.c_str(), static_cast<long>(body.size()));
                            }
                            ret = n::rt::gtfsrt_update_buf(*d.tt_, *rtt, g.src_,
                                                           g.tag_, body);
                            count_applied_update(g, res);
                          } catch (std::exception const& e) {
                            g.metrics_.updates_error_.Increment();
                            n::log(n::log_lvl::error, "motis.rt",
                                   "RT FETCH ERROR: tag={}, error={}", g.tag_,
                                   e.what());
                            ret = n::rt::statistics{.parser_error_ = true,
                                                    .no_header_ = true};
                          }
                        },
                        [&](auser_endpoint const& a) -> awaitable<void> {
                          a.metrics_.updates_requested_.Increment();
                          auto& auser = d.auser_->at(a.ep_.url_);
                          try {
                            auto const fetch_url =
                                boost::urls::url{auser.fetch_url(a.ep_.url_)};
                            fmt::println("[auser] fetch url: {}",
                                         fetch_url.c_str());
                            auto const is_incremental_vdv_aus =
                                auser.upd_.get_format() ==
                                n::rt::vdv_aus::updater::xml_format::kVdv;
                            auto res = co_await cached_http_GET(
                                is_incremental_vdv_aus ? nullptr : cache,
                                get_cache_key(a), fetch_url,
                                a.ep_.headers_.value_or(headers_t{}), timeout,
                                max_stale_age);
                            count_and_log_fetch(a, "VDV AUS", res);
                            auto& body = res.decoded_body_;
                            if (dump_rt) {
                              std::ofstream{get_dump_path(a)}.write(
                                  body.c_str(), static_cast<long>(body.size()));
                            }
                            ret = auser.consume_update(body, *rtt, true);
                            count_applied_update(a, res);
                          } catch (std::exception const& e) {
                            a.metrics_.updates_error_.Increment();
                            n::log(
                                n::log_lvl::error, "motis.rt",
                                "VDV AUS FETCH ERROR: tag={}, url={}, error={}",
                                a.tag_, a.ep_.url_, e.what());
                            ret =
                                nigiri::rt::vdv_aus::statistics{.error_ = true};
                          }
                        }},
                    x);
                co_return ret;
              },
              asio::deferred);
        });

    // Wait for all updates to finish
    auto [_, exceptions, stats] =
        co_await asio::experimental::make_parallel_group(awaitables)
            .async_wait(asio::experimental::wait_for_all(),
                        asio::use_awaitable);

    //  Print statistics.
    for (auto const [ep, ex, s] : utl::zip(endpoints, exceptions, stats)) {
      utl::visit(
          ep,
          [&](gtfs_rt_endpoint const& g) {
            try {
              if (ex) {
                std::rethrow_exception(ex);
              }

              g.metrics_.update(std::get<n::rt::statistics>(s));

              n::log(n::log_lvl::info, "motis.rt",
                     "GTFS-RT update stats for tag={}, url={}: {}", g.tag_,
                     g.ep_.url_, fmt::streamed(std::get<n::rt::statistics>(s)));
            } catch (std::exception const& e) {
              g.metrics_.updates_error_.Increment();
              n::log(n::log_lvl::error, "motis.rt",
                     "GTFS-RT update failed: tag={}, url={}, error={}", g.tag_,
                     g.ep_.url_, e.what());
            }
          },
          [&](auser_endpoint const& a) {
            try {
              if (ex) {
                std::rethrow_exception(ex);
              }

              a.metrics_.update(std::get<n::rt::vdv_aus::statistics>(s));

              n::log(n::log_lvl::info, "motis.rt",
                     "VDV AUS update stats for tag={}, url={}:\n{}", a.tag_,
                     a.ep_.url_,
                     fmt::streamed(std::get<n::rt::vdv_aus::statistics>(s)));
            } catch (std::exception const& e) {
              a.metrics_.updates_error_.Increment();
              n::log(n::log_lvl::error, "motis.rt",
                     "VDV AUS update failed: tag={}, url={}, error={}", a.tag_,
                     a.ep_.url_, e.what());
            }
          });
    }
  }

  auto elevators = std::unique_ptr<motis::elevators>{};
  if (c.has_elevators() && utl::any_of(c.get_elevators()->feeds_, [](auto&& f) {
        return f.second.url_.has_value();
      })) {
    try {
      elevators = co_await update_elevators(c, d, *rtt, cache);
    } catch (std::exception const& e) {
      n::log(n::log_lvl::error, "motis.rt",
             "elevator update failed, keeping previous elevators: {}",
             e.what());
      elevators = std::move(d.rt_->e_);
    }
  } else {
    elevators = std::move(d.rt_->e_);
  }
  d.metrics_->gpu_rt_timetable_.Set(finalize_rtt(c, *d.tt_, *rtt) ? 1.0 : 0.0);

  // Update real-time timetable shared pointer.
  auto railviz_rt = std::make_unique<railviz_rt_index>(*d.tt_, *rtt);
  auto new_rt = std::make_shared<rt>(std::move(rtt), std::move(elevators),
                                     std::move(railviz_rt));
  std::atomic_store(&d.rt_, std::move(new_rt));

  d.metrics_->last_update_rt_.SetToCurrentTime();
}

void apply_canned_rt_update(config const& c,
                            data& d,
                            date::sys_days const day) {
  auto const endpoints = make_endpoints(c, d);
  auto rtt = std::make_unique<n::rt_timetable>(
      n::rt::create_rt_timetable(*d.tt_, day));
  apply_canned(d, endpoints, *rtt);
  d.metrics_->gpu_rt_timetable_.Set(finalize_rtt(c, *d.tt_, *rtt) ? 1.0 : 0.0);

  auto railviz_rt = std::make_unique<railviz_rt_index>(*d.tt_, *rtt);
  auto new_rt = std::make_shared<rt>(std::move(rtt), std::move(d.rt_->e_),
                                     std::move(railviz_rt));
  std::atomic_store(&d.rt_, std::move(new_rt));
}

void run_rt_update(boost::asio::io_context& ioc, config const& c, data& d) {
  boost::asio::co_spawn(
      ioc,
      [&c, &d]() -> awaitable<void> {
        auto const dump_rt = fs::is_directory("dump_rt");
        if (dump_rt) {
          fmt::println("WARNING: DUMPING TO dump_rt\n");
        }

        auto executor = co_await asio::this_coro::executor;

        auto const endpoints = make_endpoints(c, d);
        auto cache = http_cache{};

        co_await repeat(
            std::chrono::seconds{c.timetable_->update_interval_}, "rt update",
            [&] { return update_rt(c, d, dump_rt, endpoints, &cache); });
      },
      boost::asio::detached);
}

}  // namespace motis
