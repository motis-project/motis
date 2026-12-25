#include <filesystem>
#include <string>
#include <system_error>

#include "gtest/gtest.h"

#include "utl/helpers/algorithm.h"
#include "utl/init_from.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/data.h"
#include "motis/endpoints/routing.h"
#include "motis/flex/flex.h"
#include "motis/import.h"

using namespace motis;
namespace fs = std::filesystem;

// The bus arrives at SOUTH, a street south-west of DA Hbf. The flex trip picks
// up in "south" (the streets around SOUTH) and drops off in "north" (streets
// ~480 m north-east of SOUTH as the crow flies).
constexpr auto kFlexEgressGtfs = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,platform_code
SOUTH,DA South,49.87137,8.62835,0,,
FFM,FFM Hbf,50.10701,8.66341,1,,
FFM_10,FFM Hbf,50.10593,8.66118,0,FFM,10

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
BUS,DB,Bus,,,3
FLEX,DB,Flex,,,715

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
BUS,S,BUS,,
FLEX,S,FLEX_SOUTH_NORTH,,

# booking_rules.txt
booking_rule_id,booking_type,prior_notice_duration_min,prior_notice_duration_max
BR,1,0,86400

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,location_group_id,location_id,stop_sequence,start_pickup_drop_off_window,end_pickup_drop_off_window,pickup_booking_rule_id,drop_off_booking_rule_id,pickup_type,drop_off_type
BUS,10:00:00,10:00:00,FFM_10,,,0,,,,,0,0
BUS,11:00:00,11:00:00,SOUTH,,,1,,,,,0,0
FLEX_SOUTH_NORTH,,,,,south,0,00:00:00,24:00:00,BR,BR,2,1
FLEX_SOUTH_NORTH,,,,,north,1,00:00:00,24:00:00,BR,BR,1,2

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
S,1,1,1,1,1,1,1,20190501,20190501

# locations.geojson
{"type":"FeatureCollection","features":[{"id":"south","type":"Feature","geometry":{"type":"Polygon","coordinates":[[[8.6276,49.8709],[8.6290,49.8709],[8.6290,49.8718],[8.6276,49.8718],[8.6276,49.8709]]]},"properties":{"stop_name":"South Zone"}},{"id":"north","type":"Feature","geometry":{"type":"Polygon","coordinates":[[[8.6310,49.8746],[8.6324,49.8746],[8.6324,49.8756],[8.6310,49.8756],[8.6310,49.8746]]]},"properties":{"stop_name":"North Zone"}}]}
)";

// Last mile from SOUTH to the north zone with FLEX only, at most 15 min. The
// search for it runs backwards from the destination. Walking all the way takes
// 25 min, and the backwards ride (pickup in north, drop-off in south) starts
// with that same walk. Only the forward ride (pickup in south, drop-off in
// north, 8 min from SOUTH to the destination) fits.
TEST(motis, flex_egress_rides_in_travel_direction) {
  auto ec = std::error_code{};
  auto const path = fs::path{"test/data/flex_egress"};
  fs::remove_all(path, ec);
  auto const cfg = config{
      .osm_ = {"test/resources/test_case.osm.pbf"},
      .timetable_ =
          config::timetable{
              .first_day_ = "2019-05-01",
              .num_days_ = 2,
              .datasets_ = {{"test", {.path_ = std::string{kFlexEgressGtfs}}}},
          },
      .street_routing_ = true,
      .osr_footpath_ = true,
  };
  import(cfg, path);
  auto d = data{path, cfg};
  auto const routing = utl::init_from<ep::routing>(d).value();

  auto const res = routing(
      "/api/v6/plan"
      "?fromPlace=50.10593,8.66118"
      "&toPlace=49.87513,8.63172"
      "&time=2019-05-01T07:30Z"
      "&postTransitModes=FLEX"
      "&maxPostTransitTime=900");

  // An itinerary exists, its last mile contains the flex ride from south
  // (boarding) to north (alighting).
  ASSERT_FALSE(res.itineraries_.empty());
  auto const& legs = res.itineraries_.front().legs_;
  auto const flex = utl::find_if(
      legs, [](api::Leg const& l) { return l.mode_ == api::ModeEnum::FLEX; });
  ASSERT_NE(end(legs), flex);
  EXPECT_EQ("south", flex->from_.flexId_.value_or(""));
  EXPECT_EQ("north", flex->to_.flexId_.value_or(""));

  // ---- may_reach ----
  // Direct flex search from SOUTH: the only ride boards in south (stop 0) and
  // drops off in north (stop 1). The destination is in reach if it is within
  // `margin` of the start (walk only) or of the north zone (walk after the
  // drop-off). The south zone is boarding only, so it does not count.
  auto const south = geo::latlng{49.87137, 8.62835};
  auto const id = flex::mode_payload{nigiri::flex_transport_idx_t{0U}, 0U,
                                     osr::direction::kForward};
  auto const reach = [&](geo::latlng const& to, double const margin) {
    return flex::may_reach(*d.tt_, id, south, to, margin);
  };
  EXPECT_TRUE(reach({49.87513, 8.63172}, 50.0));  // inside north
  EXPECT_FALSE(reach({49.8762, 8.6317}, 50.0));  // 67 m north of north
  EXPECT_TRUE(reach({49.8762, 8.6317}, 100.0));
  EXPECT_TRUE(reach({49.87150, 8.62835}, 50.0));  // 14 m from the start
  EXPECT_FALSE(reach({49.8709, 8.6276}, 50.0));  // south corner, 75 m away
  EXPECT_FALSE(reach({50.10593, 8.66118}, 50.0));  // FFM Hbf, 26 km away
}
