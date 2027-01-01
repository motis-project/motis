#pragma once

#include <utility>
#include <vector>

#include "cista/containers/rtree.h"

#include "geo/box.h"
#include "geo/latlng.h"

namespace motis {

template <typename T, typename Fn>
concept RtreePosHandler = requires(geo::latlng const& pos, T const x, Fn&& f) {
  { std::forward<Fn>(f)(pos, x) };
};

template <typename T>
struct point_rtree {
  void add(geo::latlng const& pos, T const t) {
    auto const corner = pos.lnglat_float();
    rtree_.insert(corner, corner, t);
  }

  void remove(geo::latlng const& pos, T const t) {
    auto const corner = pos.lnglat_float();
    rtree_.delete_element(corner, corner, t);
  }

  std::vector<T> in_radius(geo::latlng const& x, double distance) const {
    auto ret = std::vector<T>{};
    in_radius(x, distance, [&](auto&& item) { ret.emplace_back(item); });
    return ret;
  }

  template <typename Fn>
  void in_radius(geo::latlng const& x, double distance, Fn&& fn) const {
    find(geo::box{x, distance}, [&](geo::latlng const& pos, T const item) {
      if (geo::distance(x, pos) < distance) {
        fn(item);
      }
    });
  }

  template <typename Fn>
  void find(geo::box const& b, Fn&& fn) const {
    rtree_.search(b.min_.lnglat_float(), b.max_.lnglat_float(),
                  [&](auto const& pos, auto const& /* max */, T const item) {
                    if constexpr (RtreePosHandler<T, Fn>) {
                      fn(geo::latlng{pos[1], pos[0]}, item);
                    } else {
                      fn(item);
                    }
                    return true;
                  });
  }

  cista::raw::rtree<T> rtree_;
};

}  // namespace motis
