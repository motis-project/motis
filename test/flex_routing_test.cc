#include "gtest/gtest.h"

#include <filesystem>

#include "utl/helpers/algorithm.h"
#include "utl/init_from.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/data.h"
#include "motis/endpoints/routing.h"
#include "motis/import.h"

using namespace std::string_view_literals;
using namespace motis;

// E is on a separately mapped sidewalk, 6 m from the road the vehicle uses.
// C (E 20:50 -> A 21:00 on 05-05 and 05-10) and L (E 05-05 21:30 -> A 05-10
// 20:00) are only reachable with flex (zone A, E) at both ends.
constexpr auto const kFlexSidewalkGtfs = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
FA,Flex Agency,https://example.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
A,Flex A,50.1062497,8.6582223
E,Flex E,50.1079161,8.6605383

# location_groups.txt
location_group_id,location_group_name
LG,Flex Zone

# location_group_stops.txt
location_group_id,stop_id
LG,A
LG,E

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
S1,1,1,1,1,1,1,1,20190501,20190516

# calendar_dates.txt
service_id,date,exception_type
C,20190505,1
C,20190510,1
L,20190505,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
FR,FA,Rufbus,,715
C,FA,C,,2
L,FA,L,,2

# trips.txt
route_id,service_id,trip_id
FR,S1,FT
C,C,C
L,L,L

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,location_group_id,location_id,stop_sequence,start_pickup_drop_off_window,end_pickup_drop_off_window,pickup_type,drop_off_type
FT,,,,LG,,1,06:00:00,22:00:00,2,2
FT,,,,LG,,2,06:00:00,22:00:00,2,2
C,20:50:00,20:50:00,E,,,1,,,0,0
C,21:00:00,21:00:00,A,,,2,,,0,0
L,21:30:00,21:30:00,E,,,1,,,0,0
L,140:00:00,140:00:00,A,,,2,,,0,0
)"sv;

TEST(motis, flex_routing) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_flex_sidewalk", ec);

  auto const c = config{
      .osm_ = {"test/resources/test_case.osm.pbf"},
      .timetable_ =
          config::timetable{
              .first_day_ = "2019-05-01",
              .num_days_ = 16,
              .datasets_ = {{"flex",
                             {.path_ = std::string{kFlexSidewalkGtfs}}}}},
      .street_routing_ = true};
  import(c, "test/data_flex_sidewalk");
  auto d = data{"test/data_flex_sidewalk", c};

  auto const routing = utl::init_from<ep::routing>(d).value();
  auto const res = routing(
      "?fromPlace=50.1062497,8.6582223"
      "&toPlace=50.1079161,8.6605383"
      "&time=2019-05-01T08:00Z"
      "&timetableView=false"
      "&transitModes="
      "&directModes=FLEX");

  ASSERT_EQ(1U, res.direct_.size());
  auto const& legs = res.direct_.front().legs_;
  auto const flex = utl::find_if(
      legs, [](auto const& l) { return l.mode_ == api::ModeEnum::FLEX; });
  ASSERT_NE(end(legs), flex);
  EXPECT_EQ("Flex A", flex->from_.name_);
  EXPECT_EQ("Flex E", flex->to_.name_);

  // A search step only reaches journeys within kMaxTravelTime of its start and
  // the search ends at the first step without one: C moves it next to L. L
  // needs flex on query day + 9 (forward from 05-01) and query day - 10
  // (arriveBy from 05-15): flex days cover kMaxLookAhead + kMaxTravelTime.
  auto const uses_l = [&](char const* params) {
    return utl::any_of(routing(params).itineraries_,
                       [](api::Itinerary const& i) {
                         return utl::any_of(i.legs_, [](api::Leg const& l) {
                           return l.routeShortName_ == "L";
                         });
                       });
  };
  EXPECT_TRUE(
      uses_l("?fromPlace=50.1062497,8.6582223&toPlace=50.1079161,8.6605383"
             "&preTransitModes=FLEX&postTransitModes=FLEX&maxDirectTime=0"
             "&time=2019-05-01T00:00Z"));
  EXPECT_TRUE(
      uses_l("?fromPlace=50.1062497,8.6582223&toPlace=50.1079161,8.6605383"
             "&preTransitModes=FLEX&postTransitModes=FLEX&maxDirectTime=0"
             "&time=2019-05-15T18:00Z&arriveBy=true"));
}
