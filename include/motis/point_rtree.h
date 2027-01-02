#pragma once

#include <utility>
#include <vector>

#include "cista/containers/rtree.h"

#include "geo/box.h"
#include "geo/latlng.h"
#include "geo/rtree.h"

namespace motis {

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
    return geo::in_radius(rtree_, x, distance);
  }

  template <typename Fn>
  void in_radius(geo::latlng const& x, double distance, Fn&& fn) const {
    geo::in_radius(rtree_, x, distance, std::forward<Fn>(fn));
  }

  template <typename Fn>
  void find(geo::box const& b, Fn&& fn) const {
    geo::in_box(rtree_, b, std::forward<Fn>(fn));
  }

  cista::raw::rtree<T> rtree_;
};

}  // namespace motis
