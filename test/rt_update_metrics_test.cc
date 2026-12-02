#include "gtest/gtest.h"

#include <chrono>
#include <filesystem>
#include <memory>
#include <vector>

#ifdef NO_DATA
#undef NO_DATA
#endif
#include "gtfsrt/gtfs-realtime.pb.h"

#include "boost/asio/co_spawn.hpp"
#include "boost/asio/detached.hpp"
#include "boost/asio/io_context.hpp"
#include "boost/asio/steady_timer.hpp"
#include "boost/asio/this_coro.hpp"
#include "boost/asio/use_awaitable.hpp"

#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/rt/vdv_aus.h"

#include "motis/config.h"
#include "motis/data.h"
#include "motis/import.h"
#include "motis/metrics_registry.h"
#include "motis/rt/rt_metrics.h"
#include "motis/rt_update.h"

#include "./http_test_server.h"

namespace http = boost::beast::http;
using namespace motis;
using motis::test::http_test_server;
using namespace std::chrono_literals;

namespace {

constexpr auto const kGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
A,Agency,https://example.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
S1,Stop 1,49.87,8.63
S2,Stop 2,49.88,8.64

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
R,A,R,Route,3

# trips.txt
route_id,service_id,trip_id
R,S,T

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
T,10:00:00,10:00:00,S1,1
T,10:10:00,10:10:00,S2,2

# calendar_dates.txt
service_id,date,exception_type
S,20260630,1
)";

std::string empty_feed() {
  auto msg = transit_realtime::FeedMessage{};
  msg.mutable_header()->set_gtfs_realtime_version("2.0");
  msg.mutable_header()->set_timestamp(1782813600U);
  return msg.SerializeAsString();
}

}  // namespace

TEST(motis, rt_update_fetch_metrics) {
  auto ioc = boost::asio::io_context{};
  auto n_requests = 0U;
  auto server = http_test_server{
      ioc, [&](auto const& req) {
        auto const etag = std::pair{http::field::etag, std::string{"\"v1\""}};
        switch (++n_requests) {
          case 1:
            return http_test_server::make_response(req, http::status::ok,
                                                   empty_feed(), {etag});
          case 2:
            return http_test_server::make_response(
                req, http::status::not_modified, "", {etag});
          default:
            return http_test_server::make_response(
                req, http::status::internal_server_error);
        }
      }};

  auto const path = std::filesystem::path{"test/data_rt_update_metrics"};
  auto ec = std::error_code{};
  std::filesystem::remove_all(path, ec);
  auto const c =
      config{.timetable_ =
                 config::timetable{
                     .first_day_ = "2026-06-30",
                     .num_days_ = 2,
                     .update_interval_ = 1,
                     .datasets_ = {{"test",
                                    {.path_ = kGTFS,
                                     .rt_ = {{{.url_ = server.url("rt")}}}}}}},
             .street_routing_ = false};
  import(c, path);
  auto d = data{path, c};

  auto const families = rt_metric_families{d.metrics_->registry_};
  auto const m = gtfsrt_metrics{"test", families};

  struct snapshot {
    double requested_, successful_, error_, not_modified_, stale_, last_update_;
  };
  auto after_cycle = std::vector<snapshot>{};

  run_rt_update(ioc, c, d);
  boost::asio::co_spawn(
      ioc,
      [&]() -> boost::asio::awaitable<void> {
        auto timer = boost::asio::steady_timer{
            co_await boost::asio::this_coro::executor};
        auto last_rt = std::atomic_load(&d.rt_);
        while (after_cycle.size() < 3U) {
          timer.expires_after(10ms);
          co_await timer.async_wait(boost::asio::use_awaitable);
          auto rt = std::atomic_load(&d.rt_);
          if (rt == last_rt) {
            continue;
          }
          last_rt = std::move(rt);
          after_cycle.push_back(
              {m.updates_requested_.Value(), m.updates_successful_.Value(),
               m.updates_error_.Value(), m.updates_not_modified_.Value(),
               m.updates_stale_.Value(), m.last_update_timestamp_.Value()});
        }
        ioc.stop();
      },
      boost::asio::detached);
  ioc.run_for(20s);
  server.stop();

  ASSERT_EQ(3U, after_cycle.size());

  // 200
  EXPECT_EQ(1.0, after_cycle[0].requested_);
  EXPECT_EQ(1.0, after_cycle[0].successful_);
  EXPECT_EQ(0.0, after_cycle[0].error_);
  EXPECT_GT(after_cycle[0].last_update_, 0.0);

  // 304
  EXPECT_EQ(2.0, after_cycle[1].requested_);
  EXPECT_EQ(2.0, after_cycle[1].successful_);
  EXPECT_EQ(0.0, after_cycle[1].error_);
  EXPECT_EQ(1.0, after_cycle[1].not_modified_);
  EXPECT_GE(after_cycle[1].last_update_, after_cycle[0].last_update_);

  // 500 -> stale
  EXPECT_EQ(3.0, after_cycle[2].requested_);
  EXPECT_EQ(2.0, after_cycle[2].successful_);
  EXPECT_EQ(1.0, after_cycle[2].error_);
  EXPECT_EQ(1.0, after_cycle[2].stale_);
  EXPECT_EQ(after_cycle[1].last_update_, after_cycle[2].last_update_);
}
