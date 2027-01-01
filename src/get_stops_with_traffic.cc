#include "motis/get_stops_with_traffic.h"

#include "geo/rtree.h"

#include "osr/location.h"

#include "nigiri/location_routes.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"

namespace n = nigiri;

namespace motis {

std::vector<n::location_idx_t> get_stops_with_traffic(
    n::timetable const& tt,
    n::rt_timetable const* rtt,
    osr::location const& pos,
    double const distance,
    n::location_idx_t const not_equal_to) {
  auto ret = std::vector<n::location_idx_t>{};
  auto const& rtree = tt.locations_.rtree_;
  geo::in_radius(rtree, pos.pos_, distance, [&](n::location_idx_t const l) {
    if (!n::any_route_at(tt, l) &&
        (rtt == nullptr || rtt->location_rt_transports_[l].empty())) {
      return;
    }
    if (l == not_equal_to) {
      return;
    }
    ret.emplace_back(l);
  });
  return ret;
}

}  // namespace motis
