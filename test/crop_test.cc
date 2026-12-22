#include <set>

#include "gtest/gtest.h"

#include "cista/io.h"
#include "cista/serialization.h"

#include "net/too_many_exception.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/load.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

#include "motis/crop.h"
#include "motis/endpoints/extract.h"

namespace motis {
namespace {

namespace n = nigiri;
namespace nr = nigiri::routing;
using namespace date;
using namespace std::chrono_literals;

auto const kBox = crop_box{43.09, -80.01, 43.31, -79.99};
auto const kQueryTime = n::unixtime_t{sys_days{2019_y / May / 2} + 7h};

n::timetable load_crop_fixture() {
  auto const feed = n::loader::mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
agency,Test Transit,https://example.com,Etc/UTC
# stops.txt
stop_id,stop_name,stop_lat,stop_lon
A,A,43.00,-80.00
B,B,43.10,-80.00
C,C,43.20,-80.00
D,D,43.30,-80.00
E,E,43.40,-80.00
X,X,44.00,-80.00
Y,Y,44.10,-80.00
# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
line,agency,1,Line,3
other,agency,2,Other,3
# trips.txt
route_id,service_id,trip_id
line,all,forward
line,all,backward
line,all,overnight
other,all,outside
# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
all,1,1,1,1,1,1,1,20190501,20190505
# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
forward,08:00:00,08:00:00,A,10
forward,08:10:00,08:10:00,B,20
forward,08:20:00,08:20:00,C,30
forward,08:30:00,08:30:00,D,40
forward,08:40:00,08:40:00,E,50
backward,08:00:00,08:00:00,E,10
backward,08:10:00,08:10:00,D,20
backward,08:20:00,08:20:00,C,30
backward,08:30:00,08:30:00,B,40
backward,08:40:00,08:40:00,A,50
overnight,23:50:00,23:50:00,A,10
overnight,24:00:00,24:00:00,B,20
overnight,24:10:00,24:10:00,C,30
overnight,24:20:00,24:20:00,D,40
overnight,24:30:00,24:30:00,E,50
outside,08:00:00,08:00:00,X,1
outside,08:10:00,08:10:00,Y,2
)");
  return n::loader::load(feed, {2019_y / May / 1, 2019_y / May / 6});
}

auto find(n::timetable const& tt, std::string_view id) {
  return tt.find({.id_ = id, .src_ = n::source_idx_t{0U}});
}

auto search(n::timetable const& tt,
            std::string_view from,
            std::string_view to,
            n::unixtime_t time) {
  auto q = nr::query{};
  q.start_time_ = n::interval{time, time + 2h};
  q.start_.emplace_back(find(tt, from).value(), n::duration_t{0}, 0U);
  q.destination_.emplace_back(find(tt, to).value(), n::duration_t{0}, 0U);
  auto state = nr::search_state{};
  auto algo_state = nr::raptor_state{};
  auto const result = nr::raptor_search(tt, nullptr, state, algo_state,
                                        std::move(q), n::direction::kForward);
  using key = std::tuple<n::unixtime_t, n::unixtime_t, std::uint8_t>;
  auto times = std::set<key>{};
  for (auto const& j : *result.journeys_) {
    times.emplace(j.start_time_, j.dest_time_, j.transfers_);
  }
  return times;
}

TEST(crop, parse_boxes_and_window) {
  auto const box = parse_crop_box("43.09,-79.99", "43.31,-80.01");
  EXPECT_EQ(box.min_lat_, kBox.min_lat_);
  EXPECT_EQ(box.min_lon_, kBox.min_lon_);
  EXPECT_EQ(box.max_lat_, kBox.max_lat_);
  EXPECT_EQ(box.max_lon_, kBox.max_lon_);
  for (auto const invalid :
       {"43, -80,44,-79", "43,-80,44", "43,-80,nan,-79", "43,-80,44,181",
        "44,-80,43,-79", "43,-80,44,-80"}) {
    EXPECT_THROW(parse_crop_box(invalid), std::invalid_argument) << invalid;
  }
  EXPECT_EQ(
      parse_crop_window("2019-05-04T02:00:00+02:00", "2019-05-05T00:00:00")
          ->from_,
      n::unixtime_t{sys_days{2019_y / May / 4}});
  EXPECT_THROW(parse_crop_window("2019-05-04T00:00:00Z", std::nullopt),
               std::invalid_argument);
  EXPECT_THROW(
      parse_crop_window("2019-05-04T00:00:00Zjunk", "2019-05-05T00:00:00Z"),
      std::invalid_argument);

  auto const tt = load_crop_fixture();
  auto const endpoint = ep::extract{.tt_ = tt,
                                    .data_path_ = {},
                                    .max_boxes_ = 16U,
                                    .max_concurrent_ = 1U,
                                    .max_stop_times_ = 1'000U};
  for (auto const url :
       {"/api/v1/extract", "/api/v1/extract?min=43,-79",
        "/api/v1/extract?min=43,-80&max=44,-79",
        "/api/v1/extract?min=bad&max=44,-80",
        "/api/v1/extract?min=43,-79&max=44,-80&startTime=2019-05-04T00:00:00Z",
        "/api/v1/extract?min=43,-79&max=44,-80&buffer=1"}) {
    auto req = net::request{};
    req.target(url);
    EXPECT_THROW(endpoint(net::route_request{std::move(req)}, false),
                 net::bad_request_exception)
        << url;
  }
  auto req = net::request{};
  req.target(
      "/api/v1/extract?min=43.09,-79.99&min=43.99,-79.99"
      "&max=43.31,-80.01&max=44.11,-80.01&format=tt"
      "&startTime=2019-05-04T00:00:00Z&endTime=2019-05-05T00:00:00Z");
  auto const response = endpoint(net::route_request{std::move(req)}, false);
  auto const& raw = std::get<net::web_server::string_res_t>(response);
  EXPECT_EQ(raw.result(), boost::beast::http::status::ok);
  EXPECT_EQ(raw[boost::beast::http::field::content_type],
            "application/octet-stream");
  EXPECT_EQ(raw[boost::beast::http::field::content_disposition],
            "attachment; filename=\"tt.bin\"");
  auto bytes = cista::byte_buf{begin(raw.body()), end(raw.body())};
  auto const extracted =
      cista::deserialize<n::timetable, cista::kDefaultMode>(bytes);
  EXPECT_TRUE(find(*extracted, "B"));
  EXPECT_TRUE(find(*extracted, "X"));
}

TEST(crop, keeps_only_the_box) {
  auto const full = load_crop_fixture();
  auto const tt = crop(full, {{kBox}});
  for (auto const l : {"B", "C", "D"}) {
    EXPECT_TRUE(find(tt, l));
  }
  for (auto const l : {"A", "E", "X", "Y"}) {
    EXPECT_FALSE(find(tt, l));
  }
  EXPECT_EQ(tt.n_locations(), n::kNSpecialStations + 3);
  EXPECT_EQ(tt.n_routes(), full.n_routes() - 1);
  EXPECT_EQ(tt.n_trips(), full.n_trips() - 1);
  for (auto const t : tt.trip_id_to_idx_) {
    EXPECT_TRUE(tt.trip_stop_seq_numbers_[t].empty());
    ASSERT_FALSE(tt.trip_transport_ranges_[t].empty());
    for (auto const& range : tt.trip_transport_ranges_[t]) {
      EXPECT_EQ(range.second.from_, 0U);
      EXPECT_EQ(range.second.to_, 3U);
    }
  }
  auto const two = crop(full, {{kBox, {43.99, -80.01, 44.11, -79.99}}});
  EXPECT_EQ(two.n_routes(), full.n_routes());
  EXPECT_TRUE(find(two, "X"));
  EXPECT_TRUE(find(two, "Y"));
  auto const continuous = crop(
      full, {{{43.09, -80.01, 43.11, -79.99}, {43.29, -80.01, 43.31, -79.99}}});
  EXPECT_TRUE(find(continuous, "C"));
  EXPECT_EQ(continuous.n_routes(), tt.n_routes());
}

TEST(crop, buffer_keeps_more) {
  auto const tt = crop(load_crop_fixture(), {{kBox}, 12000.0});
  EXPECT_TRUE(find(tt, "A"));
  EXPECT_TRUE(find(tt, "E"));
  EXPECT_FALSE(find(tt, "X"));
  for (auto const t : tt.trip_id_to_idx_) {
    EXPECT_FALSE(tt.trip_stop_seq_numbers_[t].empty());
  }
}

TEST(crop, extract_limits) {
  auto const full = load_crop_fixture();
  auto stats = crop_stats{};
  crop(full, {{kBox}}, &stats);
  ASSERT_GT(stats.stop_times_, 0U);
  auto opts = crop_options{{kBox}};
  opts.max_stop_times_ = stats.stop_times_;
  EXPECT_NO_THROW(crop(full, opts));
  opts.max_stop_times_ = stats.stop_times_ - 1U;
  EXPECT_THROW(crop(full, opts), crop_budget_exceeded);

  auto const request = [](std::string_view url) {
    auto req = net::request{};
    req.target(url);
    return net::route_request{std::move(req)};
  };
  auto const box =
      std::string{"/api/v1/extract?min=43.09,-79.99&max=43.31,-80.01"};
  auto endpoint = ep::extract{.tt_ = full,
                              .data_path_ = {},
                              .max_boxes_ = 1U,
                              .max_concurrent_ = 1U,
                              .max_stop_times_ = stats.stop_times_};
  EXPECT_THROW(
      endpoint(request(box + "&min=43.99,-79.99&max=44.11,-80.01"), false),
      net::too_many_exception);

  endpoint.max_stop_times_ = stats.stop_times_ - 1U;
  EXPECT_THROW(endpoint(request(box), false), net::too_many_exception);
  EXPECT_EQ(*endpoint.active_, 0U);

  endpoint.max_stop_times_ = stats.stop_times_;
  *endpoint.active_ = 1U;
  auto const busy = endpoint(request(box), false);
  auto const& rejected = std::get<net::web_server::string_res_t>(busy);
  EXPECT_EQ(rejected.result(), boost::beast::http::status::too_many_requests);
  EXPECT_EQ(rejected[boost::beast::http::field::retry_after], "5");
  EXPECT_EQ(*endpoint.active_, 1U);

  *endpoint.active_ = 0U;
  auto const ok = endpoint(request(box + "&format=tt"), false);
  EXPECT_EQ(std::get<net::web_server::string_res_t>(ok).result(),
            boost::beast::http::status::ok);
  EXPECT_EQ(*endpoint.active_, 0U);
}

TEST(crop, routing_matches_full_timetable) {
  auto const full = load_crop_fixture();
  auto const tt = crop(full, {{kBox}});
  for (auto const from : {"B", "C", "D"}) {
    for (auto const to : {"B", "C", "D"}) {
      if (std::string_view{from} == to) {
        continue;
      }
      auto const expected = search(full, from, to, kQueryTime);
      EXPECT_FALSE(expected.empty()) << from << " to " << to;
      EXPECT_EQ(expected, search(tt, from, to, kQueryTime))
          << from << " to " << to;
    }
  }
}

TEST(crop, time_window) {
  auto const full = load_crop_fixture();
  auto const tt =
      crop(full,
           {{kBox},
            0.0,
            parse_crop_window("2019-05-04T00:00:00Z", "2019-05-05T00:00:00Z")});
  EXPECT_TRUE(search(tt, "B", "D", kQueryTime - 24h).empty());
  EXPECT_TRUE(search(tt, "B", "D", kQueryTime).empty());
  auto const midnight = n::unixtime_t{sys_days{2019_y / May / 4}};
  auto const overnight = search(full, "B", "D", midnight);
  ASSERT_FALSE(overnight.empty());
  EXPECT_EQ(overnight, search(tt, "B", "D", midnight));
  EXPECT_FALSE(search(tt, "B", "D", midnight + 7h).empty());
}

TEST(crop, roundtrip_serialization) {
  auto tt = crop(load_crop_fixture(), {{kBox}});
  auto bytes = cista::serialize<cista::kDefaultMode>(tt);
  auto const read =
      cista::deserialize<n::timetable, cista::kDefaultMode>(bytes);
  ASSERT_NE(read, nullptr);
  auto const expected = search(tt, "D", "B", kQueryTime);
  ASSERT_FALSE(expected.empty());
  EXPECT_EQ(search(*read, "D", "B", kQueryTime), expected);
}

}  // namespace
}  // namespace motis
