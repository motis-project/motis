#include "gtest/gtest.h"

#include <chrono>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

// utl/set_thread_name.h (via ctx) needs windows.h to be included first
#ifdef _WIN32
#include "windows.h"
#endif

#include "net/bad_request_exception.h"

#include "utl/init_from.h"
#include "utl/raii.h"

#include "ctx/cancel.h"
#include "ctx/ctx.h"

#include "nigiri/common/parse_time.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/ctx_data.h"
#include "motis/data.h"
#include "motis/endpoints/map/stops.h"
#include "motis/endpoints/one_to_many_post.h"
#include "motis/endpoints/routing.h"
#include "motis/import.h"
#include "motis/timetable/transfer_time_settings.h"

using namespace motis;
namespace n = nigiri;

namespace {

// Two bus stops, no OSM.
constexpr auto const kGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
AG,Agency,https://example.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
A,A,55.0,13.0
B,B,55.1,13.0

# calendar_dates.txt
service_id,date,exception_type
S1,20190501,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
R,AG,R,,3

# trips.txt
route_id,service_id,trip_id
R,S1,T

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
T,10:00:00,10:00:00,A,1
T,10:30:00,10:30:00,B,2
)";

data timetable_only() {
  static auto const path = std::filesystem::path{"test/data_timetable_only"};
  static auto const c = []() {
    auto const x = config{.timetable_ = config::timetable{
                              .first_day_ = "2019-05-01",
                              .num_days_ = 2,
                              .datasets_ = {{"test", {.path_ = kGTFS}}}}};
    auto ec = std::error_code{};
    std::filesystem::remove_all(path, ec);
    import(x, path);
    return x;
  }();
  return data{path, c};
}

}  // namespace

// Without OSM there is no street routing to start and end with.
TEST(motis, one_to_many_intermodal_without_osm) {
  auto d = timetable_only();
  auto const ep = utl::init_from<ep::one_to_many_intermodal_post>(d);
  ASSERT_TRUE(ep.has_value());
  EXPECT_THROW((*ep)(api::OneToManyIntermodalParams{
                   .one_ = "test_A",
                   .many_ = {"test_B"},
                   .time_ = std::chrono::time_point_cast<std::chrono::seconds>(
                       n::parse_time("2019-05-01T10:00:00+02:00", "%FT%T%Ez")),
                   .maxTravelTime_ = 120}),
               net::bad_request_exception);
}

// The modes filter the stops, grouped or not.
TEST(motis, map_stops_filter_modes) {
  auto d = timetable_only();
  auto const stops = utl::init_from<ep::stops>(d).value();
  constexpr auto const kBox =
      "/api/v1/map/stops?min=54.9%2C12.9&max=55.2%2C13.1";
  EXPECT_EQ(2U, stops(kBox).size());
  EXPECT_EQ(2U, stops(fmt::format("{}&modes=BUS", kBox)).size());
  EXPECT_TRUE(stops(fmt::format("{}&modes=SUBWAY", kBox)).empty());
}

// Negative transfer times are rejected, and so are values that don't fit into
// nigiri's 16-bit durations: at most 7200 minutes (the maximum travel time of
// five days) and at most factor 100.
TEST(motis, plan_rejects_invalid_transfer_time_settings) {
  auto d = timetable_only();
  auto const routing = utl::init_from<ep::routing>(d).value();
  constexpr auto const kPlan =
      "?fromPlace=test_A&toPlace=test_B&time=2019-05-01T08:00Z";
  EXPECT_THROW(routing(fmt::format("{}&additionalTransferTime=-1", kPlan)),
               net::bad_request_exception);
  EXPECT_THROW(routing(fmt::format("{}&minTransferTime=-1", kPlan)),
               net::bad_request_exception);
  EXPECT_THROW(routing(fmt::format("{}&additionalTransferTime=7201", kPlan)),
               net::bad_request_exception);
  EXPECT_THROW(routing(fmt::format("{}&minTransferTime=7201", kPlan)),
               net::bad_request_exception);
  EXPECT_THROW(routing(fmt::format("{}&transferTimeFactor=101", kPlan)),
               net::bad_request_exception);
  EXPECT_NO_THROW(
      routing(fmt::format("{}&additionalTransferTime=7200&minTransferTime=7200"
                          "&transferTimeFactor=100",
                          kPlan)));
  EXPECT_NO_THROW(routing(kPlan));
}

// A request deadline or a closed connection aborts the search.
TEST(motis, plan_cancelled) {
  auto d = timetable_only();
  auto const routing = utl::init_from<ep::routing>(d).value();
  constexpr auto const kPlan =
      "?fromPlace=test_A&toPlace=test_B&time=2019-05-01T08:00Z";

  auto results = std::map<std::string, std::string>{};
  auto sched = ctx::scheduler<ctx_data>{};
  auto const plan = [&](std::string const& name, std::string const& url,
                        std::function<bool()> is_closed) {
    sched.post_void_io(
        ctx_data{},
        [&, name, url, is_closed]() {
          ctx::cancel_when(is_closed);
          try {
            routing(url);
            results[name] = "ok";
          } catch (ctx::cancelled_exception const& e) {
            results[name] = e.what();
          }
        },
        CTX_LOCATION);
  };
  plan("timeout", fmt::format("{}&timeout=0", kPlan), nullptr);
  plan("closed", kPlan, []() { return true; });
  plan("default", kPlan, nullptr);
  sched.run(1);

  EXPECT_EQ(
      (std::map<std::string, std::string>{
          {"closed", "cancelled"}, {"default", "ok"}, {"timeout", "timeout"}}),
      results);
}

// PONG must not catch a cancellation and fall back to RAPTOR.
TEST(motis, plan_pong_passes_cancellation_through) {
  auto d = timetable_only();
  auto const routing = utl::init_from<ep::routing>(d).value();
  constexpr auto const kPlan =
      "?fromPlace=test_A&toPlace=test_B&time=2019-05-01T08:00Z";

  auto out = std::stringstream{};
  auto const cout_buf = std::cout.rdbuf(out.rdbuf());
  auto const restore_cout =
      utl::make_finally([&]() { std::cout.rdbuf(cout_buf); });

  auto results = std::map<std::string, std::string>{};
  auto sched = ctx::scheduler<ctx_data>{};
  auto const plan = [&](std::string const& name, std::string const& url,
                        std::function<bool()> is_closed) {
    sched.post_void_io(
        ctx_data{},
        [&, name, url, is_closed]() {
          ctx::cancel_when(is_closed);
          try {
            routing(url);
            results[name] = "ok";
          } catch (ctx::cancelled_exception const& e) {
            results[name] = e.what();
          }
        },
        CTX_LOCATION);
  };
  plan("timeout", fmt::format("{}&timeout=0", kPlan), nullptr);
  plan("closed_once", kPlan, [closed = std::make_shared<bool>(true)]() {
    return std::exchange(*closed, false);
  });
  sched.run(1);

  EXPECT_EQ((std::map<std::string, std::string>{{"closed_once", "cancelled"},
                                                {"timeout", "timeout"}}),
            results);
  EXPECT_FALSE(out.str().contains("SEARCH EXCEPTION")) << out.str();
}

TEST(motis, transfer_time_factor_below_one_ignored_without_osm) {
  auto d = timetable_only();
  auto const effective_factor = [&](double const factor) {
    auto query = api::OneToManyIntermodalParams{};
    query.transferTimeFactor_ = factor;
    return get_transfer_time_settings(*d.tt_, query).factor_;
  };
  EXPECT_EQ(1.0F, effective_factor(0.5));
  EXPECT_EQ(2.0F, effective_factor(2.0));

  auto const routing = utl::init_from<ep::routing>(d).value();
  EXPECT_EQ(1U, routing("?fromPlace=test_A&toPlace=test_B"
                        "&time=2019-05-01T08:00Z&searchWindow=3600"
                        "&transferTimeFactor=0.5")
                    .itineraries_.size());
}
