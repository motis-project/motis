#include "gtest/gtest.h"

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

#include "fmt/format.h"

#include "utl/init_from.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/data.h"
#include "motis/endpoints/adr/reverse_geocode.h"
#include "motis/endpoints/refresh_itinerary.h"
#include "motis/endpoints/routing.h"
#include "motis/import.h"

using namespace std::string_view_literals;
using namespace motis;

namespace {

constexpr auto const kGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,platform_code
DA,DA Hbf,49.87260,8.63085,1,,
DA_10,DA Hbf,49.87336,8.62926,0,DA,10
FFM,FFM Hbf,50.10701,8.66341,1,,
FFM_10,FFM Hbf,50.10593,8.66118,0,FFM,10

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
ICE,DB,ICE,,,101

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
ICE,S1,ICE,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
ICE,00:35:00,00:35:00,DA_10,0,0,1
ICE,00:45:00,00:45:00,FFM_10,1,1,0

# calendar_dates.txt
service_id,date,exception_type
S1,20190501,1

# frequencies.txt
trip_id,start_time,end_time,headway_secs
ICE,00:35:00,24:35:00,3600
)"sv;

constexpr auto kFromLat = 49.87526849014631;
constexpr auto kFromLon = 8.62771903392948;
constexpr auto kFrom = "49.87526849014631,8.62771903392948"sv;
constexpr auto kDirectTo = "49.87253873915287,8.629724234688751"sv;

}  // namespace

TEST(motis, reverse_geocode_locations) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_reverse_geocode_locations", ec);

  auto const c =
      config{.osm_ = {"test/resources/test_case.osm.pbf"},
             .timetable_ =
                 config::timetable{
                     .first_day_ = "2019-05-01",
                     .num_days_ = 2,
                     .extend_missing_footpaths_ = false,
                     .datasets_ = {{"test", {.path_ = std::string{kGTFS}}}}},
             .street_routing_ = true,
             .osr_footpath_ = true,
             .geocoding_ = true,
             .reverse_geocoding_ = true};
  import(c, "test/data_reverse_geocode_locations");
  auto d = data{"test/data_reverse_geocode_locations", c};

  auto const routing = utl::init_from<ep::routing>(d).value();
  auto const reverse_geocode = utl::init_from<ep::reverse_geocode>(d).value();

  auto const expected =
      reverse_geocode(fmt::format("?place={}&numResults=1", kFrom));
  ASSERT_EQ(1U, expected.size());
  ASSERT_FALSE(expected.front().name_.empty());

  auto const expect_geocoded_start = [&](api::Place const& p) {
    EXPECT_EQ(api::VertexTypeEnum::NORMAL, p.vertexType_);
    EXPECT_EQ(expected.front().name_, p.name_);
    EXPECT_EQ(expected.front().id_, p.stopId_);

    EXPECT_DOUBLE_EQ(kFromLat, p.lat_);
    EXPECT_DOUBLE_EQ(kFromLon, p.lon_);
  };

  auto const expect_ffm = [](api::Place const& p) {
    EXPECT_EQ(api::VertexTypeEnum::TRANSIT, p.vertexType_);
    EXPECT_EQ("FFM Hbf", p.name_);
    EXPECT_EQ("test_FFM_10", p.stopId_);
  };

  // Without reverseGeocodeLocations
  {
    auto const res =
        routing(fmt::format("?fromPlace={}&toPlace=test_FFM_10"
                            "&time=2019-05-01T01:30Z",
                            kFrom));
    EXPECT_EQ("START", res.from_.name_);
    EXPECT_FALSE(res.from_.stopId_.has_value());
    ASSERT_FALSE(res.itineraries_.empty());
    for (auto const& it : res.itineraries_) {
      EXPECT_EQ("START", it.legs_.front().from_.name_);
      EXPECT_FALSE(it.legs_.front().from_.stopId_.has_value());
    }
  }

  // With reverseGeocodeLocations, itineraries
  for (auto const arrive_by : {false, true}) {
    auto const res =
        routing(fmt::format("?fromPlace={}&toPlace=test_FFM_10"
                            "&time=2019-05-01T01:30Z"
                            "&arriveBy={}"
                            "&reverseGeocodeLocations=true",
                            kFrom, arrive_by));
    SCOPED_TRACE(arrive_by ? "arriveBy" : "departure");
    expect_geocoded_start(res.from_);
    expect_ffm(res.to_);
    ASSERT_FALSE(res.itineraries_.empty());
    for (auto const& it : res.itineraries_) {
      ASSERT_GE(it.legs_.size(), 2U);
      expect_geocoded_start(it.legs_.front().from_);
      expect_ffm(it.legs_.back().to_);
    }
  }

  // With reverseGeocodeLocations, direct itineraries
  {
    auto const res =
        routing(fmt::format("?fromPlace={}&toPlace={}&time=2019-05-01T01:30Z"
                            "&directModes=WALK&reverseGeocodeLocations=true",
                            kFrom, kDirectTo));
    expect_geocoded_start(res.from_);
    EXPECT_NE("END", res.to_.name_);
    EXPECT_TRUE(res.to_.stopId_.has_value());
    ASSERT_FALSE(res.direct_.empty());
    for (auto const& it : res.direct_) {
      expect_geocoded_start(it.legs_.front().from_);
      EXPECT_EQ(res.to_.name_, it.legs_.back().to_.name_);
      EXPECT_EQ(res.to_.stopId_, it.legs_.back().to_.stopId_);
    }
  }

  // refresh itinerary
  {
    auto const res =
        routing(fmt::format("?fromPlace={}&toPlace=test_FFM_10"
                            "&time=2019-05-01T01:30Z",
                            kFrom));
    ASSERT_FALSE(res.itineraries_.empty());
    auto const& original = res.itineraries_.front();

    auto const refresh = utl::init_from<ep::refresh_itinerary>(d).value();
    auto query = api::refreshItinerary_params{};
    query.itineraryId_ = original.id_;

    auto const refreshed = refresh(query.to_url("?"));
    EXPECT_EQ("START", refreshed.legs_.front().from_.name_);

    query.reverseGeocodeLocations_ = true;
    auto const geocoded = refresh(query.to_url("?"));
    ASSERT_EQ(original.legs_.size(), geocoded.legs_.size());
    expect_geocoded_start(geocoded.legs_.front().from_);
    expect_ffm(geocoded.legs_.back().to_);
  }
}
