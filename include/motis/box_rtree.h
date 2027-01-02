#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "cista/containers/rtree.h"

#include "geo/box.h"
#include "geo/latlng.h"

namespace motis {

template <typename T, typename Fn>
concept BoxRtreePosHandler = requires(geo::box const& b, T const x, Fn&& f) {
  { std::forward<Fn>(f)(b, x) };
};

template <typename T>
struct box_rtree {
  void add(geo::box const& b, T const t) {
    rtree_.insert(b.min_.lnglat_float(), b.max_.lnglat_float(), t);
  }

  void remove(geo::box const& b, T const t) {
    rtree_.delete_element(b.min_.lnglat_float(), b.max_.lnglat_float(), t);
  }

  std::vector<T> in_radius(geo::latlng const& x, double distance) const {
    auto ret = std::vector<T>{};
    in_radius(x, distance, [&](auto&& item) { ret.emplace_back(item); });
    return ret;
  }

  template <typename Fn>
  void in_radius(geo::latlng const& x, double distance, Fn&& fn) const {
    auto const rad_sq = distance * distance;
    auto const approx_distance_lng_degrees =
        geo::approx_distance_lng_degrees(x);
    find(geo::box{x, distance}, [&](geo::box const& box, T const item) {
      auto const closest =
          geo::latlng{std::clamp(x.lat(), box.min_.lat(), box.max_.lat()),
                      std::clamp(x.lng(), box.min_.lng(), box.max_.lng())};
      if (geo::approx_squared_distance(x, closest,
                                       approx_distance_lng_degrees) < rad_sq) {
        fn(item);
      }
    });
  }

  template <typename Fn>
  void find(geo::box const& b, Fn&& fn) const {
    rtree_.search(
        b.min_.lnglat_float(), b.max_.lnglat_float(),
        [&](auto const& min_corner, auto const& max_corner, T const item) {
          if constexpr (BoxRtreePosHandler<T, Fn>) {
            fn(geo::box{geo::latlng{min_corner[1], min_corner[0]},
                        geo::latlng{max_corner[1], max_corner[0]}},
               item);
          } else {
            fn(item);
          }
          return true;
        });
  }

  template <typename Fn>
  void find(geo::latlng const& pos, Fn&& fn) const {
    return find(geo::box{pos, pos}, std::forward<Fn>(fn));
  }

  cista::raw::rtree<T> rtree_;
};

}  // namespace motis
