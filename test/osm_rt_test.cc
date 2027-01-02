#include "gtest/gtest.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "boost/asio/io_context.hpp"

#include "fmt/format.h"

#include "geo/polyline.h"

#include "utl/init_from.h"

#include "osr/osm_rt.h"
#include "osr/routing/blocked.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/data.h"
#include "motis/endpoints/routing.h"
#include "motis/import.h"
#include "motis/osm_rt/osm_rt.h"

using namespace std::chrono_literals;
using namespace std::string_view_literals;
using namespace motis;
namespace fs = std::filesystem;

constexpr auto const kS = geo::latlng{50.0, 8.0};
constexpr auto const kD = geo::latlng{50.003, 8.0};
constexpr auto const kX = geo::latlng{50.0015, 8.006};
constexpr auto const kDirect = 334.0;
constexpr auto const kSide = 461.0;
constexpr auto const kDetour = 2 * kSide;
constexpr auto const kTolerance = 3.0;
constexpr auto const kToLondon = -8.0;
constexpr auto const kToNoTimezone = 12.0;

constexpr auto const kGtfs = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
A,A,49.90000,8.00000,0,
B,B,49.90000,8.00100,0,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R,DB,R,,,106

# trips.txt
route_id,service_id,trip_id,trip_headsign
R,S1,T,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
T,09:30:00,09:30:00,A,0
T,09:40:00,09:40:00,B,1

# calendar_dates.txt
service_id,date,exception_type
S1,20190501,1
)";

struct road_closure {
  std::string key_, value_;
  geo::polyline geometry_;
};

constexpr auto const kClosedRoadMessage =
    "\012\014\010\001\020\001\030\200\303\243\346\005 <\022\031\010\001\022\001"
    "\001\032\001\002B\010\200\224\353\334\003\340\324\003J\005\200\320\245L"
    "\000\032\025\012\000\012\015motor_vehicle\012\002no"sv;
constexpr auto const kNoClosuresMessage =
    "\012\014\010\001\020\001\030\274\303\243\346\005 <\032\002\012\000"sv;

void set_osm_rt(data& d, std::vector<road_closure> const& closures) {
  auto feed = osr::osm_rt_feed{};
  for (auto const& c : closures) {
    auto const key = osr::osm_rt_string_idx_t{feed.strings_.size()};
    feed.strings_.emplace_back(c.key_);
    feed.strings_.emplace_back(c.value_);
    feed.tags_.emplace_back(
        std::array{osr::osm_rt_feed::tag{.key_ = key, .value_ = key + 1U}});
    feed.geometry_.emplace_back(c.geometry_);
  }
  auto roads = std::make_shared<osr::blocked_roads>(*d.w_);
  osr::block_roads(*d.w_, *d.l_, feed, *roads);
  roads->finish(*d.w_);
  d.osm_rt_ = std::move(roads);
}

geo::latlng shift(geo::latlng const& pos, double const lng) {
  return {pos.lat_, pos.lng_ + lng};
}

double get_direct_distance(data& d,
                           geo::latlng const& from,
                           geo::latlng const& to,
                           std::string_view const time,
                           std::string_view const mode = "CAR",
                           bool const arrive_by = false) {
  auto const routing = utl::init_from<ep::routing>(d).value();
  auto const res = routing(boost::urls::url{fmt::format(
      "?fromPlace={},{}&toPlace={},{}&time={}&directModes={}&arriveBy={}",
      from.lat_, from.lng_, to.lat_, to.lng_, time, mode, arrive_by)});
  return res.direct_.empty() || res.direct_.front().legs_.size() != 1U
             ? -1.0
             : res.direct_.front().legs_.front().distance_.value_or(-1.0);
}

config get_osm_rt_test_config() {
  return {.osm_ = {"test/resources/osm_rt.osm.pbf"},
          .timetable_ =
              config::timetable{
                  .first_day_ = "2019-05-01",
                  .num_days_ = 2,
                  .datasets_ = {{"test", {.path_ = std::string{kGtfs}}}}},
          .street_routing_ = true};
}

TEST(motis, osm_rt_road_closures) {
  auto ec = std::error_code{};
  auto const path = fs::path{"test/data/osm_rt_road_closures"};
  fs::remove_all(path, ec);
  auto const c = get_osm_rt_test_config();
  import(c, path);
  auto d = data{path, c};

  constexpr auto const k0930 = "2019-05-01T07:30:00Z";

  EXPECT_NEAR(kDirect, get_direct_distance(d, kS, kD, k0930), kTolerance);
  set_osm_rt(d, {});
  EXPECT_NEAR(kDirect, get_direct_distance(d, kS, kD, k0930), kTolerance);

  set_osm_rt(d, {{"motor_vehicle", "no", {kS, kD}}});
  EXPECT_NEAR(kDetour, get_direct_distance(d, kS, kD, k0930), kTolerance);
  EXPECT_NEAR(kDetour, get_direct_distance(d, kS, kD, k0930, "CAR", true),
              kTolerance);
  EXPECT_NEAR(kDirect, get_direct_distance(d, kS, kD, k0930, "WALK"),
              kTolerance);

  set_osm_rt(d, {{"motor_vehicle", "no", {kD, kS}}});
  EXPECT_NEAR(kDetour, get_direct_distance(d, kS, kD, k0930), kTolerance);

  set_osm_rt(d, {{"motor_vehicle", "no", {kS, kD, kX}}});
  EXPECT_NEAR(kSide, get_direct_distance(d, kS, kX, k0930), kTolerance);
  EXPECT_NEAR(121.0, get_direct_distance(d, kS, kD, k0930), kTolerance);
}

TEST(motis, osm_rt_timezones) {
  auto ec = std::error_code{};
  auto const path = fs::path{"test/data/osm_rt_timezones"};
  fs::remove_all(path, ec);
  auto const c = get_osm_rt_test_config();
  import(c, path);
  auto d = data{path, c};

  auto const close = [&](std::string const& key, std::string const& val) {
    auto closures = std::vector<road_closure>{};
    for (auto const lng : {0.0, kToLondon, kToNoTimezone}) {
      closures.push_back({key, val, {shift(kS, lng), shift(kD, lng)}});
    }
    set_osm_rt(d, closures);
  };
  auto const check = [&](std::string_view const time, double const berlin,
                         double const london, double const no_timezone) {
    for (auto const arrive_by : {false, true}) {
      auto const get = [&](double const lng) {
        return get_direct_distance(d, shift(kS, lng), shift(kD, lng), time,
                                   "CAR", arrive_by);
      };
      EXPECT_NEAR(berlin, get(0.0), kTolerance) << time << arrive_by;
      EXPECT_NEAR(london, get(kToLondon), kTolerance) << time << arrive_by;
      EXPECT_NEAR(no_timezone, get(kToNoTimezone), kTolerance)
          << time << arrive_by;
    }
  };

  close("motor_vehicle:conditional", "no @ (08:00-10:00)");
  check("2019-05-01T05:30:00Z", kDirect, kDirect, kDirect);
  check("2019-05-01T06:30:00Z", kDetour, kDirect, kDirect);
  check("2019-05-01T07:30:00Z", kDetour, kDetour, kDirect);
  check("2019-05-01T08:30:00Z", kDirect, kDetour, kDirect);
  check("2019-05-01T09:30:00Z", kDirect, kDirect, kDirect);

  close("motor_vehicle", "no");
  check("2019-05-01T07:30:00Z", kDetour, kDetour, kDetour);
}

TEST(motis, osm_rt_update) {
  auto ec = std::error_code{};
  auto const path = fs::path{"test/data/osm_rt_update"};
  auto const feed_path = path / "feed.pbf";
  fs::remove_all(path, ec);

  auto c = get_osm_rt_test_config();
  auto sr = config::street_routing{};
  sr.osm_rt_ = {{"test", {.url_ = feed_path.generic_string()}}};
  sr.osm_rt_update_interval_ = 1U;
  c.street_routing_ = sr;
  ASSERT_TRUE(c.has_osm_rt_feeds());
  import(c, path);
  auto d = data{path, c};

  auto const write_feed = [&](std::string_view const content) {
    std::ofstream{feed_path, std::ios::binary} << content;
  };
  auto const get = [&]() {
    return get_direct_distance(d, kS, kD, "2019-05-01T07:30:00Z");
  };

  write_feed(kClosedRoadMessage);
  auto ioc = boost::asio::io_context{};
  run_osm_rt_update(ioc, c, d);
  EXPECT_EQ(nullptr, d.osm_rt_);
  ioc.poll();
  ASSERT_NE(nullptr, d.osm_rt_);
  EXPECT_NEAR(kDetour, get(), kTolerance);

  auto const first = d.osm_rt_;
  write_feed("not a feed message");
  ioc.run_for(1500ms);
  EXPECT_NE(first, d.osm_rt_);
  EXPECT_NEAR(kDetour, get(), kTolerance);

  write_feed(kNoClosuresMessage);
  ioc.run_for(1500ms);
  EXPECT_NEAR(kDirect, get(), kTolerance);
}
