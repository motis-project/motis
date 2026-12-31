#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "adr/typeahead.h"

#include "cista/io.h"
#include "cista/serialization.h"

#include "net/too_many_exception.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/load.h"
#include "nigiri/loader/rule_merge.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/rt/frun.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

#include "motis/adr_extend_tt.h"
#include "motis/crop.h"
#include "motis/crop_output.h"
#include "motis/endpoints/extract.h"
#include "motis/hashes.h"
#include "motis/serialize_extract.h"
#include "motis/tag_lookup.h"

namespace motis {
namespace {

namespace n = nigiri;
namespace nr = nigiri::routing;
using namespace date;
using namespace std::chrono_literals;

auto const kBox = crop_box{43.09, -80.01, 43.31, -79.99};
auto const kExtractQuery =
    std::string{"/api/v1/extract?min=43.09,-79.99&max=43.31,-80.01"};
auto const kQueryTime = n::unixtime_t{sys_days{2019_y / May / 2} + 7h};

n::timetable load_crop_fixture() {
  auto const feed = n::loader::mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
agency,Test Transit,https://example.com,Etc/UTC
far,Far Away Transit,https://far.example.com,Etc/UTC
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
other,far,2,Far Line,3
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
# fare_products.txt
fare_product_id,fare_product_name,amount,currency
single,Single ride,2.50,CAD
)");
  return n::loader::load(feed, {2019_y / May / 1, 2019_y / May / 6});
}

auto find(n::timetable const& tt, std::string_view id) {
  return tt.find({.id_ = id, .src_ = n::source_idx_t{0U}});
}

auto load_equal_quality_alternatives_fixture() {
  auto const feed = n::loader::mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
agency,Test Transit,https://example.com,Etc/UTC
# stops.txt
stop_id,stop_name,stop_lat,stop_lon
A,A,43.10,-80.00
B,B,43.20,-80.00
D,D,43.20,-80.01
Z,Z,43.30,-80.00
# routes.txt
route_id,agency_id,route_short_name,route_type
via-b,agency,1,3
via-d,agency,2,3
# trips.txt
route_id,service_id,trip_id
via-b,all,via-b
via-d,all,via-d
# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
all,1,1,1,1,1,1,1,20190501,20190505
# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
via-b,08:00:00,08:00:00,A,1
via-b,08:10:00,08:10:00,B,2
via-b,08:20:00,08:20:00,Z,3
via-d,08:00:00,08:00:00,A,1
via-d,08:10:00,08:10:00,D,2
via-d,08:20:00,08:20:00,Z,3
)");
  return n::loader::load(feed, {2019_y / May / 1, 2019_y / May / 6});
}

n::timetable load_transfer_fixture() {
  auto const feed = n::loader::mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
agency,Test Transit,https://example.com,Etc/UTC
# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
A,A,43.00,-80.00,0,
B,B,43.10,-80.00,0,
S,Station,43.20,-80.02,1,
C,Platform,43.20,-80.00,0,S
D,D,43.30,-80.00,0,
E,E,43.40,-80.00,0,
F,F,43.25,-80.00,0,
X,X,44.00,-80.00,0,
# routes.txt
route_id,agency_id,route_short_name,route_type
in,agency,1,3
out,agency,2,3
outside,agency,3,3
# trips.txt
route_id,service_id,trip_id
outside,all,leave
in,all,arrive
out,all,specific
out,all,regular
# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
all,1,1,1,1,1,1,1,20190501,20190505
# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
leave,08:40:00,08:40:00,C,1
leave,09:10:00,09:10:00,X,2
arrive,08:00:00,08:00:00,A,1
arrive,08:10:00,08:10:00,B,2
arrive,08:20:00,08:20:00,C,3
specific,08:35:00,08:35:00,C,1
specific,08:50:00,08:50:00,D,2
specific,09:00:00,09:00:00,E,3
regular,08:36:00,08:36:00,C,1
regular,08:51:00,08:51:00,F,2
regular,09:01:00,09:01:00,E,3
# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time,from_route_id,to_route_id,from_trip_id,to_trip_id
S,S,2,120,,,,
S,S,2,300,in,out,,
S,S,2,420,,,arrive,specific
S,S,2,540,,,arrive,leave
X,X,2,600,,,,
)");
  return n::loader::load(feed, {2019_y / May / 1, 2019_y / May / 6});
}

auto search_journeys(n::timetable const& tt,
                     std::string_view from,
                     std::string_view to,
                     n::unixtime_t time,
                     std::vector<std::string_view> via_stops = {}) {
  auto q = nr::query{};
  q.start_time_ = n::interval{time, time + 2h};
  q.start_.add({find(tt, from).value(), n::duration_t{0}, 0U});
  q.destination_.add({find(tt, to).value(), n::duration_t{0}, 0U});
  for (auto const via : via_stops) {
    q.via_stops_.emplace_back(find(tt, via).value(), n::duration_t{0});
  }
  auto state = nr::search_state{};
  auto algo_state = nr::raptor_state{};
  auto const result = nr::raptor_search(tt, nullptr, state, algo_state,
                                        std::move(q), n::direction::kForward);
  return *result.journeys_;
}

auto search(n::timetable const& tt,
            std::string_view from,
            std::string_view to,
            n::unixtime_t time) {
  using key = std::tuple<n::unixtime_t, n::unixtime_t, std::uint8_t>;
  auto times = std::set<key>{};
  for (auto const& j : search_journeys(tt, from, to, time)) {
    times.emplace(j.start_time_, j.dest_time_, j.transfers_);
  }
  return times;
}

auto leg_details(n::timetable const& tt, nr::journey const& j) {
  using leg =
      std::tuple<std::string_view, std::string_view, n::unixtime_t,
                 n::unixtime_t, std::size_t, std::string_view, n::duration_t>;
  auto legs = std::vector<leg>{};
  for (auto const& l : j.legs_) {
    auto trip = std::string_view{};
    auto duration = n::duration_t{0};
    if (auto const run = l.get_run(); run.has_value()) {
      auto const fr = n::rt::frun{tt, nullptr, run->r_};
      auto const idx =
          fr[run->stop_range_.from_].get_trip_idx(n::event_type::kDep);
      trip = tt.trip_id_strings_[idx].view();
    } else if (auto const* fp = std::get_if<n::footpath>(&l.uses_)) {
      duration = fp->duration();
    }
    legs.emplace_back(tt.locations_.ids_[l.from_].view(),
                      tt.locations_.ids_[l.to_].view(), l.dep_time_,
                      l.arr_time_, l.uses_.index(), trip, duration);
  }
  return legs;
}

auto make_request(std::string_view url) {
  auto req = net::request{};
  req.target(url);
  return net::route_request{std::move(req)};
}

ep::extract make_extract_endpoint(n::timetable const& tt,
                                  tag_lookup const& tags) {
  // Extracts must use the loaded tags without reading the data directory.
  return {.tt_ = tt,
          .tags_ = tags,
          .data_path_ = "/nonexistent/motis-data",
          .max_boxes_ = 16U,
          .max_concurrent_ = 1U,
          .max_retained_stop_times_ = 1'000U};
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
      parse_crop_window("2019-05-01T02:00:00+02:00", "2019-05-02T00:00:00")
          ->from_,
      n::unixtime_t{sys_days{2019_y / May / 1}});
  EXPECT_THROW(parse_crop_window("2019-05-01T00:00:00Z", std::nullopt),
               std::invalid_argument);
  EXPECT_THROW(
      parse_crop_window("2019-05-01T00:00:00Zjunk", "2019-05-02T00:00:00Z"),
      std::invalid_argument);
  for (auto const offset : {"+99:99", "+00:60", "+14:01", "+5", "+0530"}) {
    EXPECT_THROW(parse_crop_window(std::string{"2019-05-01T00:00:00"} + offset,
                                   "2019-05-02T00:00:00Z"),
                 std::invalid_argument)
        << offset;
  }
  auto const max_offset =
      parse_crop_window("2019-05-01T00:00:00-14:00", "2019-05-03T00:00:00Z");
  ASSERT_TRUE(max_offset);
  EXPECT_EQ(max_offset->from_, n::unixtime_t{sys_days{2019_y / May / 1} + 14h});
}

TEST(crop, extract_http_contract) {
  auto tt = load_crop_fixture();
  auto const importer_path = std::string_view{"/private/import/stop_times.txt"};
  auto const source = tt.register_source_file(importer_path);
  for (auto& dbg : tt.trip_debug_) {
    dbg = {source, 42U, 43U};
  }
  auto const tags = tag_lookup{};
  auto const endpoint = make_extract_endpoint(tt, tags);
  for (auto const url :
       {"/api/v1/extract", "/api/v1/extract?min=43,-79",
        "/api/v1/extract?min=43,-80&max=44,-79",
        "/api/v1/extract?min=bad&max=44,-80",
        "/api/v1/extract?min=43,-79&max=44,-80&startTime=2019-05-04T00:00:00Z",
        "/api/v1/extract?min=43,-79&max=44,-80&format=",
        "/api/v1/extract?min=43,-79&max=44,-80&format=json",
        "/api/v1/extract?min=43,-79&max=44,-80&buffer=1"}) {
    EXPECT_THROW(endpoint(make_request(url), false), net::bad_request_exception)
        << url;
  }
  auto const req = make_request(
      "/api/v1/extract?min=43.09,-79.99&min=43.99,-79.99"
      "&max=43.31,-80.01&max=44.11,-80.01&format=tt"
      "&startTime=2019-05-04T00:00:00Z&endTime=2019-05-05T00:00:00Z");
  auto const response = endpoint(req, false);
  auto const& raw = std::get<net::web_server::string_res_t>(response);
  EXPECT_EQ(raw.result(), boost::beast::http::status::ok);
  EXPECT_EQ(raw[boost::beast::http::field::content_type],
            "application/octet-stream");
  EXPECT_EQ(raw[boost::beast::http::field::content_disposition],
            "attachment; filename=\"tt.bin\"");
  EXPECT_EQ(raw.body().find(importer_path), std::string::npos);
  auto bytes = cista::byte_buf{begin(raw.body()), end(raw.body())};
  auto const extracted =
      cista::deserialize<n::timetable, cista::kDefaultMode>(bytes);
  ASSERT_NE(extracted, nullptr);
  EXPECT_EQ(extracted->source_file_names_.size(), 1U);
  ASSERT_FALSE(extracted->trip_debug_.empty());
  for (auto const& dbg : extracted->trip_debug_) {
    EXPECT_EQ(extracted->source_file_names_[dbg.source_file_idx_].view(),
              "<extract>");
    EXPECT_EQ(dbg.line_number_from_, 0U);
    EXPECT_EQ(dbg.line_number_to_, 0U);
  }
  EXPECT_TRUE(find(*extracted, "B"));
  EXPECT_TRUE(find(*extracted, "X"));
}

TEST(crop, extract_serialization_zeros_unused_storage) {
  struct record {
    std::uint8_t code_;
    std::uint32_t count_;
  };
  struct sample {
    cista::raw::vector<record> records_;
    cista::raw::hash_map<std::uint32_t, std::uint32_t> lookup_;
    cista::optional<std::uint32_t> limit_;
  };

  auto input = sample{};
  input.records_.push_back({3U, 17U});
  auto const padding = [](auto bytes) {
    return bytes.subspan(sizeof(record::code_),
                         offsetof(record, count_) - sizeof(record::code_));
  };
  std::ranges::fill(padding(std::as_writable_bytes(std::span{input.records_})),
                    std::byte{0xA5});
  for (auto i = 0U; i != 12U; ++i) {
    input.lookup_[i] = i + 1U;
  }
  input.lookup_.erase(6U);
  input.limit_ = 135U;

  auto bytes = serialize_extract(input);
  auto const& output = *cista::deserialize<sample, cista::kDefaultMode>(bytes);
  ASSERT_EQ(output.records_.size(), 1U);
  EXPECT_EQ(output.records_[0].code_, 3U);
  EXPECT_EQ(output.records_[0].count_, 17U);
  EXPECT_TRUE(
      std::ranges::all_of(padding(std::as_bytes(std::span{output.records_})),
                          [](auto byte) { return byte == std::byte{0}; }));
  EXPECT_EQ(output.limit_.value(), 135U);
  EXPECT_EQ(output.lookup_.size(), 11U);
  auto const found = output.lookup_.find(7U);
  ASSERT_NE(found, output.lookup_.end());
  EXPECT_EQ(found->second, 8U);
  EXPECT_EQ(output.lookup_.find(6U), output.lookup_.end());

  auto const& map = output.lookup_;
  using map_type = std::decay_t<decltype(map)>;
  ASSERT_GT(map.capacity_, map.size_);
  for (auto i = 0U; i != map.capacity_; ++i) {
    if (!map_type::is_full(map.ctrl_[i])) {
      auto const* slot = reinterpret_cast<std::byte const*>(map.entries_ + i);
      EXPECT_TRUE(
          std::ranges::all_of(std::span{slot, sizeof(*map.entries_)},
                              [](auto byte) { return byte == std::byte{0}; }));
    }
  }
}

TEST(crop, extract_serialization_preserves_spatial_index) {
  using tree_type = decltype(n::timetable::locations::rtree_);
  auto tree = tree_type{};
  auto const expected = std::set<n::location_idx_t>{
      n::location_idx_t{68U}, n::location_idx_t{69U}, n::location_idx_t{70U}};
  for (auto i = 0U; i != 100U; ++i) {
    auto const point = tree_type::coord_t{static_cast<float>(i), 0.0F};
    tree.insert(point, point, n::location_idx_t{i});
  }
  auto bytes = serialize_extract(tree);
  auto const& output =
      *cista::deserialize<tree_type, cista::kDefaultMode>(bytes);
  auto actual = std::set<n::location_idx_t>{};
  output.search({68.0F, 0.0F}, {70.0F, 0.0F},
                [&](auto const&, auto const&, auto idx) {
                  actual.insert(idx);
                  return true;
                });
  EXPECT_EQ(actual, expected);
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

TEST(crop, drops_unreferenced_feed_metadata) {
  auto const text_of = [](n::timetable const& tt) {
    auto text = std::set<std::string, std::less<>>{};
    for (auto t = n::translation_idx_t{0U}; t != tt.translations_.size(); ++t) {
      for (auto const s : tt.translations_[t]) {
        text.emplace(s.view());
      }
    }
    for (auto const s : tt.strings_) {
      text.emplace(s.view());
    }
    for (auto const& ids : tt.route_ids_) {
      for (auto const s : ids.ids_) {
        text.emplace(s.view());
      }
    }
    return text;
  };
  auto const src = n::source_idx_t{0U};
  auto const outside = {"Far Away Transit", "https://far.example.com",
                        "Far Line", "far", "other"};
  auto const full = load_crop_fixture();
  auto const full_text = text_of(full);
  for (auto const s : outside) {
    ASSERT_TRUE(full_text.contains(s)) << s;
  }

  auto const tt = crop(full, {{kBox}});
  auto const text = text_of(tt);
  for (auto const s : outside) {
    EXPECT_FALSE(text.contains(s)) << s;
  }
  EXPECT_EQ(tt.get_provider_idx("far", src), n::provider_idx_t::invalid());
  auto const& products = tt.fares_.at(src).fare_products_;
  ASSERT_EQ(products.size(), 1U);
  ASSERT_EQ(products.front().size(), 1U);
  EXPECT_EQ(tt.strings_.get(products.front().front().price_.currency_), "CAD");
  EXPECT_EQ(tt.route_ids_[src].ids_.size(), 1U);
  ASSERT_FALSE(tt.trip_id_to_idx_.empty());
  for (auto const t : tt.trip_id_to_idx_) {
    auto const& ids = tt.route_ids_[src];
    auto const r = tt.trip_route_id_[t];
    auto const p = tt.providers_[ids.route_id_provider_[r]];
    EXPECT_EQ(ids.ids_.get(r), "line");
    EXPECT_EQ(tt.get_default_translation(ids.route_id_long_names_[r]), "Line");
    EXPECT_EQ(tt.get_default_translation(p.name_), "Test Transit");
    EXPECT_EQ(tt.get_provider_idx("agency", src), ids.route_id_provider_[r]);
  }
  for (auto l = n::location_idx_t{n::kNSpecialStations}; l != tt.n_locations();
       ++l) {
    EXPECT_EQ(tt.get_default_translation(tt.locations_.names_[l]),
              tt.locations_.ids_[l].view());
  }

  auto const both = crop(full, {{kBox, {43.99, -80.01, 44.11, -79.99}}});
  auto const both_text = text_of(both);
  for (auto const s : outside) {
    EXPECT_TRUE(both_text.contains(s)) << s;
  }
  EXPECT_NE(both.get_provider_idx("far", src), n::provider_idx_t::invalid());

  auto tags = tag_lookup{};
  tags.add(src, "kept");
  tags.add(n::source_idx_t{1U}, "dropped");
  auto const cropped = crop_tags(tags, tt);
  EXPECT_EQ(cropped.get_src("kept"), src);
  EXPECT_EQ(cropped.get_src("dropped"), n::source_idx_t::invalid());
  EXPECT_EQ(cropped.get_tag(n::source_idx_t{1U}), "");
}

TEST(crop, extract_limits) {
  auto const full = load_crop_fixture();
  auto stats = crop_stats{};
  crop(full, {{kBox}}, &stats);
  ASSERT_GT(stats.stop_times_, 0U);
  auto opts = crop_options{{kBox}};
  opts.max_retained_stop_times_ = stats.stop_times_;
  EXPECT_NO_THROW(crop(full, opts));
  opts.max_retained_stop_times_ = stats.stop_times_ - 1U;
  EXPECT_THROW(crop(full, opts), crop_budget_exceeded);

  auto const tags = tag_lookup{};
  auto endpoint = make_extract_endpoint(full, tags);
  endpoint.max_boxes_ = 1U;
  EXPECT_THROW(endpoint(make_request(kExtractQuery +
                                     "&min=43.99,-79.99&max=44.11,-80.01"),
                        false),
               net::too_many_exception);

  endpoint.max_retained_stop_times_ = stats.stop_times_ - 1U;
  EXPECT_THROW(endpoint(make_request(kExtractQuery), false),
               net::too_many_exception);
  EXPECT_EQ(*endpoint.active_extracts_, 0U);

  endpoint.max_retained_stop_times_ = stats.stop_times_;
  *endpoint.active_extracts_ = 1U;
  auto const busy = endpoint(make_request(kExtractQuery), false);
  auto const& rejected = std::get<net::web_server::string_res_t>(busy);
  EXPECT_EQ(rejected.result(), boost::beast::http::status::too_many_requests);
  EXPECT_EQ(rejected[boost::beast::http::field::retry_after], "5");
  EXPECT_EQ(*endpoint.active_extracts_, 1U);

  *endpoint.active_extracts_ = 0U;
  auto const ok = endpoint(make_request(kExtractQuery + "&format=tt"), false);
  EXPECT_EQ(std::get<net::web_server::string_res_t>(ok).result(),
            boost::beast::http::status::ok);
  EXPECT_EQ(*endpoint.active_extracts_, 0U);
}

TEST(crop, extract_zip_contents) {
  auto const full = load_crop_fixture();
  auto tags = tag_lookup{};
  tags.add(n::source_idx_t{0U}, "kept");
  tags.add(n::source_idx_t{1U}, "dropped");
  auto const endpoint = make_extract_endpoint(full, tags);
  auto const tt = endpoint(make_request(kExtractQuery + "&format=tt"), false);
  auto const& raw = std::get<net::web_server::string_res_t>(tt);
  ASSERT_EQ(raw.result(), boost::beast::http::status::ok);
  auto const zip = endpoint(make_request(kExtractQuery + "&format=zip"), false);
  auto const& zipped = std::get<net::web_server::string_res_t>(zip);
  ASSERT_EQ(zipped.result(), boost::beast::http::status::ok);
  EXPECT_EQ(zipped[boost::beast::http::field::content_type], "application/zip");
  EXPECT_EQ(zipped[boost::beast::http::field::content_disposition],
            "attachment; filename=\"motis-extract.zip\"");
  EXPECT_EQ(zipped.body().find("/nonexistent"), std::string::npos);

  auto const archive = n::loader::zip_dir{
      cista::byte_buf{begin(zipped.body()), end(zipped.body())}};
  auto const files =
      std::vector<std::filesystem::path>{"adr/location_extra_place.bin",
                                         "adr/t_ext.bin",
                                         "meta/adr.json",
                                         "meta/adr_extend.json",
                                         "meta/tt.json",
                                         "tags.bin",
                                         "tt.bin"};
  ASSERT_EQ(archive.list_files("."), files);
  EXPECT_EQ(archive.get_file("tt.bin").data(), raw.body());
  EXPECT_EQ(archive.get_file("meta/tt.json").data(),
            to_str(meta_t{n_version()}));
  EXPECT_EQ(archive.get_file("meta/adr.json").data(),
            to_str(meta_t{adr_version()}));
  EXPECT_EQ(archive.get_file("meta/adr_extend.json").data(),
            to_str(meta_t{adr_version(), adr_ext_version()}));

  auto const read_binary = [&](char const* name) {
    auto const file = archive.get_file(name);
    return cista::byte_buf{begin(file.data()), end(file.data())};
  };
  auto const cropped = crop(full, {{kBox}});
  auto index = adr::typeahead{};
  auto const mapping = adr_extend_tt(cropped, nullptr, index);
  EXPECT_EQ(read_binary("tags.bin"),
            serialize_extract(crop_tags(tags, cropped)));
  EXPECT_EQ(read_binary("adr/t_ext.bin"), serialize_extract(index));
  EXPECT_EQ(read_binary("adr/location_extra_place.bin"),
            serialize_extract(mapping));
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

TEST(crop, equal_quality_alternatives_survive_roundtrip) {
  auto const full = load_equal_quality_alternatives_fixture();
  auto const tt = crop(full, {{kBox}});
  auto bytes = serialize_extract(tt);
  auto const extracted =
      cista::deserialize<n::timetable, cista::kDefaultMode>(bytes);
  ASSERT_NE(extracted, nullptr);

  EXPECT_EQ(search(full, "A", "Z", kQueryTime),
            search(*extracted, "A", "Z", kQueryTime));

  auto const via_b = search_journeys(full, "A", "Z", kQueryTime, {"B"});
  auto const via_d = search_journeys(full, "A", "Z", kQueryTime, {"D"});
  ASSERT_EQ(1U, via_b.size());
  ASSERT_EQ(1U, via_d.size());
  auto const& journey_via_b = *begin(via_b);
  auto const& journey_via_d = *begin(via_d);
  EXPECT_EQ(journey_via_b.start_time_, journey_via_d.start_time_);
  EXPECT_EQ(journey_via_b.dest_time_, journey_via_d.dest_time_);
  EXPECT_EQ(journey_via_b.transfers_, journey_via_d.transfers_);
  EXPECT_NE(leg_details(full, *begin(via_b)), leg_details(full, *begin(via_d)));
  for (auto const& [via, expected] :
       {std::pair{"B", &via_b}, std::pair{"D", &via_d}}) {
    SCOPED_TRACE(via);
    auto const actual =
        search_journeys(*extracted, "A", "Z", kQueryTime, {via});
    ASSERT_EQ(1U, actual.size());
    EXPECT_EQ(leg_details(full, *begin(*expected)),
              leg_details(*extracted, *begin(actual)));
  }
}

TEST(crop, qualified_transfer_legs_match_after_roundtrip) {
  auto const full = load_transfer_fixture();
  auto stats = crop_stats{};
  auto const tt = crop(full, {{kBox}}, &stats);
  auto bytes = serialize_extract(tt);
  auto const extracted =
      cista::deserialize<n::timetable, cista::kDefaultMode>(bytes);
  ASSERT_NE(extracted, nullptr);
  ASSERT_TRUE(find(*extracted, "S"));
  EXPECT_FALSE(find(*extracted, "A"));
  EXPECT_FALSE(find(*extracted, "E"));
  EXPECT_FALSE(find(*extracted, "X"));
  EXPECT_EQ(2U, stats.transfer_rules_dropped_);
  for (auto const& [to, duration] :
       {std::pair{"D", 7min}, std::pair{"F", 5min}}) {
    SCOPED_TRACE(to);
    auto const expected = search_journeys(full, "B", to, kQueryTime);
    auto const actual = search_journeys(*extracted, "B", to, kQueryTime);
    ASSERT_EQ(1U, expected.size());
    ASSERT_EQ(1U, actual.size());
    auto const& journey = *begin(expected);
    ASSERT_EQ(3U, journey.legs_.size());
    auto const* transfer = std::get_if<n::footpath>(&journey.legs_[1].uses_);
    ASSERT_NE(nullptr, transfer);
    EXPECT_EQ(duration, transfer->duration());
    EXPECT_EQ(leg_details(full, journey),
              leg_details(*extracted, *begin(actual)));
  }
}

TEST(crop, keeps_transfer_rule_bound_to_a_surviving_duplicate) {
  auto full = load_transfer_fixture();
  auto const before = search_journeys(full, "B", "D", kQueryTime);
  ASSERT_EQ(1U, before.size());
  auto const survivor = begin(before)->legs_.back().get_run();
  ASSERT_TRUE(survivor.has_value());
  auto const& rules = full.transfer_rules_.rules_;
  auto const rule =
      std::ranges::find(rules, 9min, &n::transfer_rule::duration_);
  ASSERT_NE(end(rules), rule);
  auto const idx =
      n::transfer_rule_idx_t{static_cast<unsigned>(rule - begin(rules))};
  auto copied = n::loader::copied_rules_t{};
  copied[survivor->r_.t_.t_idx_].emplace_back(
      n::transfer_rule_side_idx{idx, n::event_type::kDep},
      survivor->stop_range_.from_);
  n::loader::write_merged_rules(full, {}, copied);

  auto const expected = search_journeys(full, "B", "D", kQueryTime);
  ASSERT_EQ(1U, expected.size());
  auto const& journey = *begin(expected);
  ASSERT_EQ(3U, journey.legs_.size());
  auto const* transfer = std::get_if<n::footpath>(&journey.legs_[1].uses_);
  ASSERT_NE(nullptr, transfer);
  EXPECT_EQ(9min, transfer->duration());

  auto stats = crop_stats{};
  auto const tt = crop(full, {{kBox}}, &stats);
  EXPECT_EQ(1U, stats.transfer_rules_dropped_);
  auto const actual = search_journeys(tt, "B", "D", kQueryTime);
  ASSERT_EQ(1U, actual.size());
  EXPECT_EQ(leg_details(full, journey), leg_details(tt, *begin(actual)));
}

TEST(crop, time_window) {
  auto const full = load_crop_fixture();
  auto const tt =
      crop(full,
           {{kBox},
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
  auto bytes = serialize_extract(tt);
  auto const read =
      cista::deserialize<n::timetable, cista::kDefaultMode>(bytes);
  ASSERT_NE(read, nullptr);
  auto const expected = search(tt, "D", "B", kQueryTime);
  ASSERT_FALSE(expected.empty());
  EXPECT_EQ(search(*read, "D", "B", kQueryTime), expected);
}

}  // namespace
}  // namespace motis
