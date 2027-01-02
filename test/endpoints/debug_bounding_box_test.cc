#include "gtest/gtest.h"

#include <filesystem>
#include <stdexcept>

#include "glaze/json/value.hpp"

#include "utl/init_from.h"

#include "motis/config.h"
#include "motis/data.h"
#include "motis/endpoints/elevators.h"
#include "motis/endpoints/graph.h"
#include "motis/endpoints/matches.h"
#include "motis/endpoints/platforms.h"
#include "motis/import.h"

namespace json = glz::json;
using namespace motis;

// Two stops of one trip at Darmstadt Hbf, inside of the OSM extract.
constexpr auto const kGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
DA,DA Hbf,49.87260,8.63085,0,
DA_4,DA Hbf,49.87336,8.62926,0,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R1,DB,R1,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R1,S1,T1,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,DA,0,0,0
T1,10:30:00,10:30:00,DA_4,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S1,20190501,1
)";

// One elevator at the station.
constexpr auto const kElevators = R"([
  {
    "equipmentnumber": 1,
    "type": "ELEVATOR",
    "state": "ACTIVE",
    "description": "platform 4",
    "geocoordX": 8.62926,
    "geocoordY": 49.87336
  }
])";

// The debug endpoints of the map take a bounding box as [lng, lat, lng, lat].
TEST(motis, debug_endpoints_bounding_box) {
  auto const path = std::filesystem::path{"test/data/debug_bounding_box"};
  auto ec = std::error_code{};
  std::filesystem::remove_all(path, ec);
  auto const c =
      config{.osm_ = {"test/resources/test_case.osm.pbf"},
             .timetable_ =
                 config::timetable{.first_day_ = "2019-05-01",
                                   .num_days_ = 2,
                                   .datasets_ = {{"test", {.path_ = kGTFS}}}},
             .elevators_ =
                 config::elevators{.feeds_ = {{"test", {.init_ = kElevators}}}},
             .street_routing_ = true,
             .osr_footpath_ = true};
  import(c, path);
  auto d = data{path, c};

  auto const matches = utl::init_from<ep::matches>(d).value();
  auto const elevators = utl::init_from<ep::elevators>(d).value();
  auto const platforms = utl::init_from<ep::platforms>(d).value();
  auto const graph = utl::init_from<ep::graph>(d).value();

  auto const n_features = [](json::value const& x) {
    return x.at("features").as_array().size();
  };

  // Complete box around the station: stops, streets and the elevator are
  // found.
  auto const box = json::array{8.628, 49.872, 8.632, 49.874};
  EXPECT_LE(2U, n_features(matches(box)));
  EXPECT_LT(0U, n_features(graph(json::object{{"waypoints", box}})));
  EXPECT_NO_THROW(platforms(json::object{{"waypoints", box}}));
  EXPECT_EQ(1U, n_features(elevators(box)));

  // Whole numbers are coordinates, too. Nothing is found at 8/49.
  auto const whole = json::array{8, 49, 8, 49};
  EXPECT_EQ(0U, n_features(matches(whole)));
  EXPECT_EQ(0U, n_features(elevators(whole)));
  EXPECT_EQ(0U, n_features(graph(json::object{{"waypoints", whole}})));

  // Too few coordinates: an error, no access behind the end of the array.
  for (auto const& incomplete :
       {json::array{}, json::array{8.628}, json::array{8.628, 49.872},
        json::array{8, 49}, json::array{8.628, 49.872, 8.632}}) {
    auto const q = json::object{{"waypoints", incomplete}};
    EXPECT_THROW(matches(incomplete), std::exception);
    EXPECT_THROW(elevators(incomplete), std::exception);
    EXPECT_THROW(platforms(q), std::exception);
    EXPECT_THROW(graph(q), std::exception);
  }
}
