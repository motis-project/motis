#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "boost/json.hpp"

#include "boost/asio/co_spawn.hpp"
#include "boost/asio/detached.hpp"
#include "boost/asio/io_context.hpp"

#include "fmt/format.h"

#include "utl/helpers/algorithm.h"

#include "osr/routing/additional_edge.h"
#include "osr/types.h"
#include "osr/ways.h"

#include "motis/config.h"
#include "motis/data.h"
#include "motis/gbfs/data.h"
#include "motis/gbfs/update.h"
#include "motis/http_cache.h"
#include "motis/import.h"
#include "motis/metrics_registry.h"

#include "./http_test_server.h"

namespace fs = std::filesystem;
namespace json = boost::json;
using namespace motis;
using namespace motis::gbfs;
using namespace std::string_view_literals;

namespace {

constexpr auto const kBikeType = "bike"sv;
constexpr auto const kScooterType = "scooter"sv;
constexpr auto const kStation1 = "station-1"sv;

fs::path make_temp_dir(std::string_view const name) {
  auto dir = fs::temp_directory_path() / "motis-gbfs-tests" / name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

void write_file(fs::path const& path, std::string_view const content) {
  fs::create_directories(path.parent_path());
  auto out = std::ofstream{path};
  out << content;
}

void write_discovery(fs::path const& dir,
                     std::string_view vehicle_feed = "free_bike_status",
                     bool const include_geofencing = true,
                     bool const include_vehicle_types = true) {
  auto feeds = json::array{
      {{"name", "system_information"}, {"url", "system_information"}},
      {{"name", "station_information"}, {"url", "station_information"}},
      {{"name", "station_status"}, {"url", "station_status"}},
  };
  if (include_vehicle_types) {
    feeds.push_back({{"name", "vehicle_types"}, {"url", "vehicle_types"}});
  }
  if (!vehicle_feed.empty()) {
    feeds.push_back({{"name", vehicle_feed}, {"url", vehicle_feed}});
  }
  if (include_geofencing) {
    feeds.push_back(
        {{"name", "geofencing_zones"}, {"url", "geofencing_zones"}});
  }

  write_file(dir / "gbfs.json", json::serialize(json::value{
                                    {"last_updated", 1},
                                    {"ttl", 0},
                                    {"version", "2.3"},
                                    {"data", {{"feeds", std::move(feeds)}}},
                                }));
}

void write_system_information(fs::path const& dir,
                              std::string_view const name = "Test Bikes",
                              std::string_view const color = "#112233") {
  write_file(dir / "system_information.json",
             json::serialize(json::value{
                 {"last_updated", 10},
                 {"ttl", 0},
                 {"version", "2.3"},
                 {"data",
                  {{"system_id", "test-system"},
                   {"name", name},
                   {"brand_assets", {{"color", color}}}}},
             }));
}

void write_vehicle_types(
    fs::path const& dir,
    bool const include_scooter = false,
    std::string_view const bike_return_constraint = "hybrid",
    std::string_view const type_id = kBikeType,
    std::string_view const form_factor = "bicycle") {
  auto types = json::array{};
  types.push_back({{"vehicle_type_id", type_id},
                   {"form_factor", form_factor},
                   {"propulsion_type", "human"},
                   {"return_constraint", bike_return_constraint}});
  if (include_scooter) {
    types.push_back({{"vehicle_type_id", "scooter"},
                     {"form_factor", "scooter_standing"},
                     {"propulsion_type", "electric"},
                     {"return_constraint", "free_floating"}});
  }

  write_file(dir / "vehicle_types.json",
             json::serialize(json::value{
                 {"last_updated", 20},
                 {"ttl", 0},
                 {"version", "3.0"},
                 {"data", {{"vehicle_types", std::move(types)}}},
             }));
}

void write_station_information(fs::path const& dir,
                               double const station_1_lat = 49.871651,
                               double const station_1_lon = 8.631084) {
  write_file(dir / "station_information.json",
             json::serialize(json::value{
                 {"last_updated", 30},
                 {"ttl", 0},
                 {"version", "2.3"},
                 {"data",
                  {{"stations", json::array{{{"station_id", "station-1"},
                                             {"name", "Main Station"},
                                             {"lat", station_1_lat},
                                             {"lon", station_1_lon}}}}}},
             }));
}

void write_station_information_with_area(fs::path const& dir,
                                         double const lat = 49.871651,
                                         double const lon = 8.631084) {
  auto const ring = json::array{{8.626, 49.870},
                                {8.634, 49.870},
                                {8.634, 49.877},
                                {8.626, 49.877},
                                {8.626, 49.870}};
  write_file(
      dir / "station_information.json",
      json::serialize(json::value{
          {"last_updated", 30},
          {"ttl", 0},
          {"version", "2.3"},
          {"data",
           {{"stations",
             json::array{{{"station_id", "station-1"},
                          {"name", "Main Station"},
                          {"lat", lat},
                          {"lon", lon},
                          {"station_area",
                           {{"type", "MultiPolygon"},
                            {"coordinates",
                             json::array(1U, json::array(1U, ring))}}}}}}}},
      }));
}

void write_station_status(fs::path const& dir,
                          unsigned const bike_count = 3U,
                          bool const include_bad_station = false,
                          std::string_view const type_id = kBikeType,
                          unsigned const last_updated = 40U,
                          unsigned const ttl = 0U) {
  auto stations = json::array{};
  stations.push_back({{"station_id", "station-1"},
                      {"num_bikes_available", bike_count},
                      {"vehicle_types_available",
                       {{{"vehicle_type_id", type_id}, {"count", bike_count}}}},
                      {"vehicle_docks_available",
                       {{{"vehicle_type_ids", {type_id}}, {"count", 2U}}}},
                      {"is_renting", true},
                      {"is_returning", true}});
  if (include_bad_station) {
    stations.push_back(
        {{"station_id", "missing-station"}, {"num_bikes_available", 9U}});
  }

  write_file(dir / "station_status.json",
             json::serialize(json::value{
                 {"last_updated", last_updated},
                 {"ttl", ttl},
                 {"version", "2.3"},
                 {"data", {{"stations", std::move(stations)}}},
             }));
}

void write_free_bike_status(fs::path const& dir,
                            std::string_view const vehicle_id = "vehicle-1",
                            double const lat = 49.875309,
                            double const lon = 8.627667,
                            bool const reserved = false,
                            bool const disabled = false,
                            std::string_view const type_id = kBikeType) {
  write_file(dir / "free_bike_status.json",
             json::serialize(json::value{
                 {"last_updated", 50},
                 {"ttl", 0},
                 {"version", "2.3"},
                 {"data",
                  {{"bikes", json::array{{{"bike_id", vehicle_id},
                                          {"lat", lat},
                                          {"lon", lon},
                                          {"is_reserved", reserved},
                                          {"is_disabled", disabled},
                                          {"vehicle_type_id", type_id}}}}}},
             }));
}

void write_vehicle_status_at_station(fs::path const& dir,
                                     std::string_view const station_id,
                                     std::string_view const type_id) {
  write_file(dir / "vehicle_status.json",
             json::serialize(json::value{
                 {"last_updated", 50},
                 {"ttl", 0},
                 {"version", "3.0"},
                 {"data",
                  {{"vehicles", json::array{{{"vehicle_id", "docked-vehicle"},
                                             {"station_id", station_id},
                                             {"is_reserved", false},
                                             {"is_disabled", false},
                                             {"vehicle_type_id", type_id}}}}}},
             }));
}

void write_empty_geofencing(fs::path const& dir) {
  write_file(
      dir / "geofencing_zones.json",
      json::serialize(json::value{
          {"last_updated", 60},
          {"ttl", 0},
          {"version", "2.3"},
          {"data",
           {{"geofencing_zones",
             {{"type", "FeatureCollection"}, {"features", json::array{}}}}}},
      }));
}

void write_geofencing_no_start_zone(fs::path const& dir) {
  write_file(dir / "geofencing_zones.json", R"({
    "last_updated": 60,
    "ttl": 0,
    "version": "3.0",
    "data": {
      "geofencing_zones": {
        "type": "FeatureCollection",
        "features": [
          {
            "type": "Feature",
            "properties": {
              "name": "No Start",
              "rules": [
                {
                  "vehicle_type_ids": ["bike"],
                  "ride_allowed": true,
                  "ride_start_allowed": false
                }
              ]
            },
            "geometry": {
              "type": "MultiPolygon",
              "coordinates": [[[
                [8.62, 49.87],
                [8.64, 49.87],
                [8.64, 49.88],
                [8.62, 49.88],
                [8.62, 49.87]
              ]]]
            }
          }
        ]
      },
      "global_rules": [
        {"vehicle_type_ids": ["bike"], "ride_allowed": true}
      ]
    }
  })");
}

void write_geofencing_no_through_zone(fs::path const& dir) {
  write_file(dir / "geofencing_zones.json", R"({
    "last_updated": 60,
    "ttl": 0,
    "version": "3.0",
    "data": {
      "geofencing_zones": {
        "type": "FeatureCollection",
        "features": [
          {
            "type": "Feature",
            "properties": {
              "name": "No Through",
              "rules": [
                {
                  "vehicle_type_ids": ["bike"],
                  "ride_allowed": true,
                  "ride_through_allowed": false
                }
              ]
            },
            "geometry": {
              "type": "MultiPolygon",
              "coordinates": [[[
                [8.62, 49.87],
                [8.64, 49.87],
                [8.64, 49.88],
                [8.62, 49.88],
                [8.62, 49.87]
              ]]]
            }
          }
        ]
      },
      "global_rules": [
        {"vehicle_type_ids": ["bike"], "ride_allowed": true}
      ]
    }
  })");
}

void write_geofencing_global_no_through(fs::path const& dir) {
  write_file(dir / "geofencing_zones.json", R"({
    "last_updated": 60,
    "ttl": 0,
    "version": "3.0",
    "data": {
      "geofencing_zones": {
        "type": "FeatureCollection",
        "features": []
      },
      "global_rules": [
        {
          "vehicle_type_ids": ["bike"],
          "ride_allowed": true,
          "ride_through_allowed": false
        }
      ]
    }
  })");
}

void write_geofencing_global_no_return(fs::path const& dir) {
  write_file(dir / "geofencing_zones.json", R"({
    "last_updated": 60,
    "ttl": 0,
    "version": "3.0",
    "data": {
      "geofencing_zones": {
        "type": "FeatureCollection",
        "features": []
      },
      "global_rules": [
        {
          "vehicle_type_ids": ["bike"],
          "ride_allowed": false,
          "ride_through_allowed": true
        }
      ]
    }
  })");
}

void write_geofencing_unknown_type_ref(fs::path const& dir) {
  write_file(dir / "geofencing_zones.json", R"({
    "last_updated": 60,
    "ttl": 0,
    "version": "3.0",
    "data": {
      "geofencing_zones": {
        "type": "FeatureCollection",
        "features": [
          {
            "type": "Feature",
            "properties": {
              "name": "Unknown Type Zone",
              "rules": [
                {
                  "vehicle_type_ids": ["unknown-type"],
                  "ride_allowed": false
                }
              ]
            },
            "geometry": {
              "type": "MultiPolygon",
              "coordinates": [[[
                [8.62, 49.87],
                [8.64, 49.87],
                [8.64, 49.88],
                [8.62, 49.88],
                [8.62, 49.87]
              ]]]
            }
          }
        ]
      }
    }
  })");
}

void write_default_feed(fs::path const& dir) {
  write_discovery(dir);
  write_system_information(dir);
  write_vehicle_types(dir);
  write_station_information(dir);
  write_station_status(dir);
  write_free_bike_status(dir);
  write_empty_geofencing(dir);
}

void write_manifest(fs::path const& dir,
                    std::vector<std::string_view> const& provider_ids) {
  auto datasets = json::array{};
  for (auto const provider_id : provider_ids) {
    datasets.push_back(
        {{"system_id", provider_id},
         {"versions", {{{"version", "2.3"}, {"url", provider_id}}}}});
  }

  auto const manifest = json::serialize(json::value{
      {"last_updated", 1},
      {"ttl", 0},
      {"version", "3.0"},
      {"data", {{"datasets", std::move(datasets)}}},
  });
  write_file(dir / "gbfs.json", manifest);
  write_file(dir / "manifest.json", manifest);
}

data& street_data() {
  static auto d = []() {
    auto const path = fs::path{"test/data_gbfs_update_osm"};
    auto ec = std::error_code{};
    fs::remove_all(path, ec);
    auto const c = config{.osm_ = {"test/resources/test_case.osm.pbf"},
                          .street_routing_ = true};
    import(c, path);
    return std::make_unique<data>(path, c);
  }();
  return *d;
}

config make_gbfs_config(fs::path const& dir, std::string const& id = "test") {
  auto c = config{};
  c.gbfs_ = config::gbfs{
      .feeds_ = {{id,
                  config::gbfs::feed{
                      .url_ = dir.string(),
                      .ttl_ =
                          config::gbfs::ttl{.overwrite_ =
                                                std::map<std::string, unsigned>{
                                                    {"gbfs", 0U},
                                                    {"manifest", 0U},
                                                    {"system_information", 0U},
                                                    {"vehicle_types", 0U},
                                                    {"station_information", 0U},
                                                    {"station_status", 0U},
                                                    {"vehicle_status", 0U},
                                                    {"free_bike_status", 0U},
                                                    {"geofencing_zones",
                                                     0U}}}}}},
      .cache_size_ = 20U};
  return c;
}

config make_gbfs_config_without_ttl_overwrite(fs::path const& dir,
                                              std::string const& id = "test") {
  auto c = config{};
  c.gbfs_ =
      config::gbfs{.feeds_ = {{id, config::gbfs::feed{.url_ = dir.string()}}},
                   .cache_size_ = 20U};
  return c;
}

void run_update(config const& c,
                std::shared_ptr<gbfs_data>& gbfs,
                metrics_registry& metrics) {
  auto& d = street_data();
  auto ioc = boost::asio::io_context{};
  boost::asio::co_spawn(
      ioc,
      [&]() -> boost::asio::awaitable<void> {
        co_await update(c, *d.w_, *d.l_, gbfs, &metrics);
      },
      boost::asio::detached);
  ioc.run();
}

void run_update(config const& c, std::shared_ptr<gbfs_data>& gbfs) {
  auto metrics = metrics_registry{};
  run_update(c, gbfs, metrics);
}

bool has_feed_timestamp(metrics_registry const& m, std::string const& id) {
  return m.gbfs_feed_timestamp_seconds_.Has({{"provider_id", id}});
}

bool has_last_update(metrics_registry const& m, std::string const& id) {
  return m.gbfs_last_update_timestamp_seconds_.Has({{"provider_id", id}});
}

prometheus::Gauge& last_update(metrics_registry& m, std::string const& id) {
  return m.gbfs_last_update_timestamp_seconds_.Add({{"provider_id", id}});
}

bool has_last_attempted(metrics_registry const& m, std::string const& id) {
  return m.gbfs_last_attempted_update_timestamp_seconds_.Has(
      {{"provider_id", id}});
}

bool has_last_successful(metrics_registry const& m, std::string const& id) {
  return m.gbfs_last_successful_update_timestamp_seconds_.Has(
      {{"provider_id", id}});
}

prometheus::Gauge& last_attempted(metrics_registry& m, std::string const& id) {
  return m.gbfs_last_attempted_update_timestamp_seconds_.Add(
      {{"provider_id", id}});
}

prometheus::Gauge& last_successful(metrics_registry& m, std::string const& id) {
  return m.gbfs_last_successful_update_timestamp_seconds_.Add(
      {{"provider_id", id}});
}

void reset_update_timestamps(metrics_registry& m, std::string const& id) {
  last_update(m, id).Set(0.0);
  last_attempted(m, id).Set(0.0);
  last_successful(m, id).Set(0.0);
}

bool has_vehicle_count(metrics_registry const& m, std::string const& id) {
  return m.gbfs_vehicle_count_.Has({{"provider_id", id},
                                    {"provider_group_id", "Test Bikes"},
                                    {"form_factor", "BICYCLE"}});
}

provider_routing_data const& routing_data_for(gbfs_data& gbfs,
                                              gbfs_provider const& p) {
  auto& d = street_data();
  return *gbfs.get_products_routing_data(
                  *d.w_, *d.l_,
                  gbfs_products_ref{p.idx_, gbfs_products_idx_t{0}})
              ->provider_routing_data_;
}

std::size_t additional_node_count(gbfs_data& gbfs, gbfs_provider const& p) {
  auto const& prd = routing_data_for(gbfs, p);
  if (prd.products_.empty()) {
    return 0U;
  }
  return prd.products_.front().additional_nodes_.size();
}

bool rtree_contains(gbfs_data const& gbfs,
                    geo::latlng const& pos,
                    gbfs_provider_idx_t const idx,
                    double const radius = 5.0) {
  auto found = false;
  auto const check = [&](gbfs_products_ref_idx_t const r) {
    found = found || from_ref_idx(r).provider_ == idx;
  };
  gbfs.car_products_rtree_.in_radius(pos, radius, check);
  gbfs.bike_products_rtree_.in_radius(pos, radius, check);
  return found;
}

std::size_t count_additional_vehicle_nodes(provider_routing_data const& prd) {
  if (prd.products_.empty()) {
    return 0U;
  }
  auto const& nodes = prd.products_.front().additional_nodes_;
  return static_cast<std::size_t>(
      std::count_if(begin(nodes), end(nodes), [](additional_node const& n) {
        return std::holds_alternative<additional_node::vehicle>(n.data_);
      }));
}

bool has_base_return_node(gbfs_data& gbfs, gbfs_provider const& p) {
  auto const prod_rd = gbfs.get_products_routing_data(
      *street_data().w_, *street_data().l_,
      gbfs_products_ref{p.idx_, gbfs_products_idx_t{0}});
  for (auto i = 0U; i != street_data().w_->n_nodes(); ++i) {
    if (prod_rd->end_allowed_.test(osr::node_idx_t{i})) {
      return true;
    }
  }
  return false;
}

}  // namespace

TEST(motis, gbfs_update_initial_file_feed_creates_provider_state) {
  auto const dir = make_temp_dir("initial");
  write_default_feed(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  ASSERT_NE(nullptr, gbfs);
  ASSERT_EQ(1U, gbfs->providers_.size());
  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));

  EXPECT_EQ("test", p.id_);
  EXPECT_EQ("test-system", p.sys_info_.id_);
  EXPECT_EQ("Test Bikes", p.sys_info_.name_);
  ASSERT_TRUE(p.color_.has_value());
  EXPECT_EQ("#112233", *p.color_);
  ASSERT_EQ(1U, p.stations_.size());
  EXPECT_EQ(
      3U,
      p.stations_.at(std::string{kStation1}).status_.num_vehicles_available_);
  ASSERT_EQ(1U, p.vehicle_status_.size());
  EXPECT_EQ("vehicle-1", p.vehicle_status_.front().id_);
  ASSERT_EQ(1U, p.products_.size());
  EXPECT_TRUE(p.has_vehicles_to_rent_);
  EXPECT_TRUE(gbfs->cache_.contains(p.idx_));
  EXPECT_GT(additional_node_count(*gbfs, p), 0U);
}

TEST(motis, gbfs_update_reuses_provider_and_applies_status_update) {
  auto const dir = make_temp_dir("status-update");
  write_default_feed(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir);
  run_update(c, gbfs);
  auto const first_provider_idx =
      gbfs->providers_.at(gbfs->provider_by_id_.at("test"))->idx_;
  auto const first_vehicle_type_count =
      gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
          ->vehicle_types_.size();

  write_station_status(dir, 7U);
  run_update(c, gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  EXPECT_TRUE(first_provider_idx == p.idx_);
  EXPECT_EQ(first_vehicle_type_count, p.vehicle_types_.size());
  EXPECT_EQ(
      7U,
      p.stations_.at(std::string{kStation1}).status_.num_vehicles_available_);
  EXPECT_TRUE(p.has_vehicles_to_rent_);
}

TEST(motis, gbfs_update_updates_free_floating_vehicles_on_second_run) {
  auto const dir = make_temp_dir("vehicle-update");
  write_default_feed(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir);
  run_update(c, gbfs);
  ASSERT_EQ("vehicle-1", gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
                             ->vehicle_status_.front()
                             .id_);

  write_free_bike_status(dir, "vehicle-2", 49.8755, 8.6280);
  run_update(c, gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(1U, p.vehicle_status_.size());
  EXPECT_EQ("vehicle-2", p.vehicle_status_.front().id_);
  EXPECT_DOUBLE_EQ(49.8755, p.vehicle_status_.front().pos_.lat_);
  EXPECT_DOUBLE_EQ(8.6280, p.vehicle_status_.front().pos_.lng_);
  EXPECT_TRUE(p.has_vehicles_to_rent_);
}

TEST(motis, gbfs_update_ignores_timestamp_only_changes_for_routing_cache) {
  auto const dir = make_temp_dir("timestamp-hash");
  write_default_feed(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir);
  run_update(c, gbfs);
  auto const provider_idx =
      gbfs->providers_.at(gbfs->provider_by_id_.at("test"))->idx_;
  auto const first_cached = gbfs->cache_.get(provider_idx);
  ASSERT_NE(nullptr, first_cached);

  write_station_status(dir, 3U, false, kBikeType, 41U);
  run_update(c, gbfs);
  auto const second_cached = gbfs->cache_.get(provider_idx);
  ASSERT_NE(nullptr, second_cached);
  EXPECT_EQ(first_cached.get(), second_cached.get());

  write_station_status(dir, 8U, false, kBikeType, 42U);
  run_update(c, gbfs);
  auto const third_cached = gbfs->cache_.get(provider_idx);
  ASSERT_NE(nullptr, third_cached);
  EXPECT_NE(first_cached.get(), third_cached.get());
  EXPECT_EQ(8U, gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
                    ->stations_.at(std::string{kStation1})
                    .status_.num_vehicles_available_);
}

TEST(motis, gbfs_update_ttl_controls_refresh_behavior) {
  {
    auto const dir = make_temp_dir("ttl-3600");
    write_default_feed(dir);
    write_station_status(dir, 3U, false, kBikeType, 40U, 3600U);

    auto gbfs = std::shared_ptr<gbfs_data>{};
    auto const c = make_gbfs_config_without_ttl_overwrite(dir);
    run_update(c, gbfs);
    write_station_status(dir, 9U, false, kBikeType, 41U, 3600U);
    run_update(c, gbfs);

    EXPECT_EQ(3U, gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
                      ->stations_.at(std::string{kStation1})
                      .status_.num_vehicles_available_);
  }

  {
    auto const dir = make_temp_dir("ttl-0");
    write_default_feed(dir);
    write_station_status(dir, 3U, false, kBikeType, 40U, 0U);

    auto gbfs = std::shared_ptr<gbfs_data>{};
    auto const c = make_gbfs_config_without_ttl_overwrite(dir);
    run_update(c, gbfs);
    write_station_status(dir, 9U, false, kBikeType, 41U, 0U);
    run_update(c, gbfs);

    EXPECT_EQ(9U, gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
                      ->stations_.at(std::string{kStation1})
                      .status_.num_vehicles_available_);
  }
}

TEST(motis, gbfs_update_station_move_updates_provider_rtree) {
  auto const dir = make_temp_dir("station-rtree");
  write_discovery(dir, "");
  write_system_information(dir);
  write_vehicle_types(dir);
  write_station_information(dir);
  write_station_status(dir);
  write_empty_geofencing(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir);
  run_update(c, gbfs);

  auto const idx = gbfs->providers_.at(gbfs->provider_by_id_.at("test"))->idx_;
  auto const old_pos = geo::latlng{49.871651, 8.631084};
  auto const new_pos = geo::latlng{49.875309, 8.627667};
  EXPECT_TRUE(rtree_contains(*gbfs, old_pos, idx));
  EXPECT_FALSE(rtree_contains(*gbfs, new_pos, idx));

  write_station_information(dir, new_pos.lat_, new_pos.lng_);
  run_update(c, gbfs);

  EXPECT_FALSE(rtree_contains(*gbfs, old_pos, idx));
  EXPECT_TRUE(rtree_contains(*gbfs, new_pos, idx));
}

TEST(motis, gbfs_update_retains_previous_provider_on_malformed_refresh) {
  auto const dir = make_temp_dir("bad-refresh");
  write_default_feed(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir);
  run_update(c, gbfs);
  ASSERT_EQ(1U, gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
                    ->vehicle_status_.size());

  write_file(dir / "station_information.json", R"({"data": {"stations": )");
  run_update(c, gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(1U, p.stations_.size());
  EXPECT_TRUE(p.stations_.contains(std::string{kStation1}));
  ASSERT_EQ(1U, p.vehicle_status_.size());
  EXPECT_EQ("vehicle-1", p.vehicle_status_.front().id_);
}

TEST(motis, gbfs_update_discovery_removes_stale_vehicle_feed_data) {
  auto const dir = make_temp_dir("discovery-removes-vehicles");
  write_default_feed(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir);
  run_update(c, gbfs);
  ASSERT_EQ(1U, gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
                    ->vehicle_status_.size());

  write_discovery(dir, "");
  run_update(c, gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  EXPECT_TRUE(p.vehicle_status_.empty());
  EXPECT_EQ(0U, count_additional_vehicle_nodes(routing_data_for(*gbfs, p)));
}

TEST(motis, gbfs_update_recomputes_dependents_when_vehicle_types_change) {
  auto const dir = make_temp_dir("vehicle-types-update");
  write_default_feed(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir);
  run_update(c, gbfs);
  EXPECT_EQ(1U, gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
                    ->vehicle_types_.size());

  write_vehicle_types(dir, true);
  write_station_status(dir, 4U, false, kScooterType);
  write_free_bike_status(dir, "scooter-1", 49.875309, 8.627667, false, false,
                         kScooterType);
  run_update(c, gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(2U, p.vehicle_types_.size());
  ASSERT_EQ(2U, p.products_.size());
  ASSERT_EQ(1U, p.vehicle_status_.size());
  auto const scooter_idx = p.vehicle_status_.front().vehicle_type_idx_;
  ASSERT_NE(vehicle_type_idx_t::invalid(), scooter_idx);
  EXPECT_EQ("scooter", p.vehicle_types_.at(scooter_idx).id_);
}

TEST(motis, gbfs_update_handles_inconsistent_references) {
  auto const dir = make_temp_dir("inconsistent");
  write_discovery(dir, "vehicle_status");
  write_system_information(dir);
  write_vehicle_types(dir);
  write_station_information(dir);
  write_station_status(dir, 5U, true, "missing-type");
  write_vehicle_status_at_station(dir, "missing-station", kBikeType);
  write_empty_geofencing(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(1U, p.stations_.size());
  EXPECT_EQ(
      5U,
      p.stations_.at(std::string{kStation1}).status_.num_vehicles_available_);
  EXPECT_TRUE(p.vehicle_status_.empty());
  EXPECT_GE(p.skipped_station_status_, 1U);
  EXPECT_GE(p.skipped_vehicle_status_, 1U);
}

TEST(motis, gbfs_update_uses_station_coordinates_for_docked_vehicle_status) {
  auto const dir = make_temp_dir("docked-vehicle");
  write_discovery(dir, "vehicle_status");
  write_system_information(dir);
  write_vehicle_types(dir);
  write_station_information(dir);
  write_station_status(dir, 1U);
  write_vehicle_status_at_station(dir, kStation1, kBikeType);
  write_empty_geofencing(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(1U, p.vehicle_status_.size());
  EXPECT_DOUBLE_EQ(p.stations_.at(std::string{kStation1}).info_.pos_.lat_,
                   p.vehicle_status_.front().pos_.lat_);
  EXPECT_DOUBLE_EQ(p.stations_.at(std::string{kStation1}).info_.pos_.lng_,
                   p.vehicle_status_.front().pos_.lng_);
}

TEST(motis, gbfs_update_geofence_can_suppress_free_floating_start_node) {
  auto const dir = make_temp_dir("geofence-no-start");
  write_default_feed(dir);
  write_geofencing_no_start_zone(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(1U, p.vehicle_status_.size());
  EXPECT_EQ(0U, count_additional_vehicle_nodes(routing_data_for(*gbfs, p)));
}

TEST(motis, gbfs_update_no_through_zone_suppresses_free_floating_vehicle) {
  auto const dir = make_temp_dir("geofence-no-through");
  write_default_feed(dir);
  write_geofencing_no_through_zone(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(1U, p.vehicle_status_.size());
  EXPECT_EQ(0U, count_additional_vehicle_nodes(routing_data_for(*gbfs, p)));
  EXPECT_FALSE(rtree_contains(*gbfs, p.vehicle_status_.front().pos_, p.idx_));
}

TEST(motis, gbfs_update_global_no_through_suppresses_free_floating_vehicle) {
  auto const dir = make_temp_dir("global-geofence-no-through");
  write_default_feed(dir);
  write_station_status(dir, 0U);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir);
  run_update(c, gbfs);

  auto const vehicle_pos =
      gbfs->providers_.at(gbfs->provider_by_id_.at("test"))
          ->vehicle_status_.front()
          .pos_;
  auto const provider_idx =
      gbfs->providers_.at(gbfs->provider_by_id_.at("test"))->idx_;
  ASSERT_TRUE(rtree_contains(*gbfs, vehicle_pos, provider_idx));

  write_geofencing_global_no_through(dir);
  run_update(c, gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(1U, p.vehicle_status_.size());
  EXPECT_EQ(0U, count_additional_vehicle_nodes(routing_data_for(*gbfs, p)));
  EXPECT_FALSE(p.products_.front().has_vehicles_to_rent_);
  EXPECT_FALSE(p.has_vehicles_to_rent_);
  EXPECT_FALSE(rtree_contains(*gbfs, vehicle_pos, p.idx_));
}

TEST(motis, gbfs_update_global_geofencing_rules) {
  auto const dir = make_temp_dir("global-geofence");
  write_default_feed(dir);
  write_geofencing_global_no_return(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  auto const prod_rd = gbfs->get_products_routing_data(
      *street_data().w_, *street_data().l_,
      gbfs_products_ref{p.idx_, gbfs_products_idx_t{0}});
  auto const n = osr::node_idx_t{0U};
  EXPECT_FALSE(prod_rd->end_allowed_.test(n));
  EXPECT_TRUE(prod_rd->through_allowed_.test(n));
}

std::vector<osr::additional_edge> station_edges(
    geo::latlng const& pos,
    std::string_view const type_id,
    std::string_view const form_factor) {
  auto const dir = make_temp_dir("station-matching");
  write_discovery(dir, "");
  write_system_information(dir);
  write_vehicle_types(dir, false, "any_station", type_id, form_factor);
  write_station_information(dir, pos.lat_, pos.lng_);
  write_station_status(dir, 3U, false, type_id);
  write_empty_geofencing(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  auto const& w = *street_data().w_;
  auto const prod_rd = gbfs->get_products_routing_data(
      w, *street_data().l_, gbfs_products_ref{p.idx_, gbfs_products_idx_t{0}});
  auto const it =
      prod_rd->compressed_.additional_edges_.find(osr::node_idx_t{w.n_nodes()});
  if (it == end(prod_rd->compressed_.additional_edges_)) {
    return {};
  }
  return {begin(it->second), end(it->second)};
}

bool has_way(osr::additional_edge const& e,
             bool (osr::way_properties::*accessible)() const) {
  auto const& r = *street_data().w_->r_;
  return utl::any_of(r.node_ways_[e.to_], [&](osr::way_idx_t const way) {
    return (r.way_properties_[way].*accessible)();
  });
}

void expect_extra_vehicle_node(std::vector<osr::additional_edge> const& edges,
                               bool (osr::way_properties::*accessible)() const,
                               osr::distance_t const max_dist) {
  ASSERT_FALSE(edges.empty());
  auto const closest =
      *std::ranges::min_element(edges, {}, &osr::additional_edge::distance_);
  EXPECT_FALSE(has_way(closest, accessible));
  EXPECT_TRUE(utl::any_of(edges, [&](osr::additional_edge const& e) {
    return has_way(e, accessible) && e.distance_ <= max_dist;
  }));
}

TEST(motis, gbfs_update_station_next_to_sidewalk_gets_bike_node) {
  expect_extra_vehicle_node(
      station_edges({50.1128788, 8.6797332}, kBikeType, "bicycle"),
      &osr::way_properties::is_bike_accessible, 50U);
}

TEST(motis, gbfs_update_car_station_gets_car_node) {
  expect_extra_vehicle_node(
      station_edges({49.8726662, 8.6314312}, "car", "car"),
      &osr::way_properties::is_car_accessible, 100U);
}

TEST(motis, gbfs_update_station_area_marks_base_nodes_return_allowed) {
  auto const dir = make_temp_dir("station-area");
  write_discovery(dir, "");
  write_system_information(dir);
  write_vehicle_types(dir, false, "any_station");
  write_station_information_with_area(dir);
  write_station_status(dir, 3U);
  write_empty_geofencing(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  EXPECT_TRUE(has_base_return_node(*gbfs, p));
}

TEST(motis, gbfs_update_station_area_without_matched_station_position) {
  auto const dir = make_temp_dir("station-area-unmatched");
  write_discovery(dir, "");
  write_system_information(dir);
  write_vehicle_types(dir, false, "any_station");
  write_station_information_with_area(dir, 0.0, 0.0);
  write_station_status(dir, 3U);
  write_empty_geofencing(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  EXPECT_EQ(0U, additional_node_count(*gbfs, p));
  EXPECT_TRUE(has_base_return_node(*gbfs, p));
}

TEST(motis, gbfs_update_supports_local_gbfs_manifest_provider_dirs) {
  auto const dir = make_temp_dir("manifest");
  auto const provider_dir = dir / "provider-a";
  write_default_feed(provider_dir);
  write_file(dir / "manifest.json", R"({
    "last_updated": 1,
    "ttl": 0,
    "version": "3.0",
    "data": {
      "datasets": [
        {
          "system_id": "provider-a",
          "versions": [
            {"version": "2.3", "url": "https://example.com/gbfs.json"}
          ]
        }
      ]
    }
  })");

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir, "agg"), gbfs);

  ASSERT_EQ(1U, gbfs->aggregated_feeds_->size());
  ASSERT_EQ(1U, gbfs->providers_.size());
  ASSERT_TRUE(gbfs->provider_by_id_.contains("agg:provider-a"));
  auto const& p =
      *gbfs->providers_.at(gbfs->provider_by_id_.at("agg:provider-a"));
  EXPECT_EQ("agg:provider-a", p.id_);
  ASSERT_EQ(1U, p.stations_.size());
  EXPECT_EQ("Test Bikes", p.sys_info_.name_);
}

TEST(motis, gbfs_update_local_manifest_update_adds_and_removes_providers) {
  auto const dir = make_temp_dir("manifest-update");
  write_default_feed(dir / "provider-a");
  write_default_feed(dir / "provider-b");
  write_system_information(dir / "provider-b", "Provider B", "#445566");
  write_manifest(dir, {"provider-a"});

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir, "agg");
  run_update(c, gbfs);

  auto const provider_a_idx = gbfs->provider_by_id_.at("agg:provider-a");
  ASSERT_NE(nullptr, gbfs->providers_.at(provider_a_idx));
  EXPECT_EQ(
      "agg:provider-a",
      gbfs->providers_.at(gbfs->provider_by_id_.at("agg:provider-a"))->id_);

  write_manifest(dir, {"provider-b"});
  run_update(c, gbfs);

  ASSERT_TRUE(gbfs->provider_by_id_.contains("agg:provider-a"));
  ASSERT_TRUE(gbfs->provider_by_id_.contains("agg:provider-b"));
  EXPECT_EQ(nullptr, gbfs->providers_.at(provider_a_idx));
  auto const provider_b_idx = gbfs->provider_by_id_.at("agg:provider-b");
  ASSERT_NE(nullptr, gbfs->providers_.at(provider_b_idx));
  EXPECT_FALSE(provider_a_idx == provider_b_idx);
  EXPECT_EQ("Provider B",
            gbfs->providers_.at(gbfs->provider_by_id_.at("agg:provider-b"))
                ->sys_info_.name_);
}

TEST(motis, gbfs_update_supports_lamassu_systems_manifest) {
  auto const dir = make_temp_dir("lamassu");
  write_default_feed(dir / "system-a");

  // Lamassu 2.3 aggregation format using a top-level "systems" array, mixed
  // with invalid entries that must be skipped
  auto const manifest = json::serialize(json::value{
      {"last_updated", 1},
      {"ttl", 0},
      {"version", "2.3"},
      {"systems",
       json::array{json::value{{"id", "system-a"}, {"url", "system-a"}},
                   json::value{{"id", ""}, {"url", "bad"}}, "not-an-object"}},
  });
  write_file(dir / "gbfs.json", manifest);
  write_file(dir / "manifest.json", manifest);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir, "agg"), gbfs);

  ASSERT_EQ(1U, gbfs->aggregated_feeds_->size());
  ASSERT_EQ(1U, gbfs->providers_.size());
  ASSERT_TRUE(gbfs->provider_by_id_.contains("agg:system-a"));
  auto const& p =
      *gbfs->providers_.at(gbfs->provider_by_id_.at("agg:system-a"));
  EXPECT_EQ("agg:system-a", p.id_);
  ASSERT_EQ(1U, p.stations_.size());
  EXPECT_EQ("Test Bikes", p.sys_info_.name_);
}

TEST(motis, gbfs_update_geofencing_unknown_type_ref) {
  auto const dir = make_temp_dir("unknown-type-geofence");
  write_default_feed(dir);
  write_geofencing_unknown_type_ref(dir);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  EXPECT_TRUE(p.has_vehicles_to_rent_);
  EXPECT_FALSE(p.products_.empty());
}

TEST(motis, gbfs_update_handles_v1_feed_without_vehicle_types) {
  // GBFS 1.x style feed: no vehicle_types feed, count-only station status and
  // untyped free-floating bikes
  auto const dir = make_temp_dir("v1-feed");
  write_discovery(dir, "free_bike_status", /*include_geofencing=*/false,
                  /*include_vehicle_types=*/false);
  write_system_information(dir);
  write_station_information(dir);
  write_file(dir / "station_status.json", json::serialize(json::value{
                                              {"last_updated", 40},
                                              {"ttl", 0},
                                              {"version", "1.0"},
                                              {"data",
                                               {{"stations",
                                                 {{{"station_id", "station-1"},
                                                   {"num_bikes_available", 3},
                                                   {"is_renting", true},
                                                   {"is_returning", true}}}}}},
                                          }));
  // untyped bike (no vehicle_type_id) -> synthesized default bicycle type
  write_free_bike_status(dir, "bike-1", 49.875309, 8.627667, false, false, "");

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_gbfs_config(dir), gbfs);

  ASSERT_EQ(1U, gbfs->providers_.size());
  auto const& p = *gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
  ASSERT_EQ(1U, p.stations_.size());
  EXPECT_EQ(
      3U,
      p.stations_.at(std::string{kStation1}).status_.num_vehicles_available_);
  ASSERT_EQ(1U, p.vehicle_status_.size());
  EXPECT_EQ("bike-1", p.vehicle_status_.front().id_);
  EXPECT_FALSE(p.products_.empty());
  EXPECT_TRUE(p.has_vehicles_to_rent_);
  EXPECT_GT(additional_node_count(*gbfs, p), 0U);
}

TEST(motis, gbfs_update_metrics_for_aggregated_feed) {
  auto const dir = make_temp_dir("manifest-metrics");
  auto const c = make_gbfs_config(dir, "agg");
  auto metrics = metrics_registry{};
  auto gbfs = std::shared_ptr<gbfs_data>{};

  // initialization fails: update attempted, but never successful
  run_update(c, gbfs, metrics);
  EXPECT_FALSE(has_feed_timestamp(metrics, "agg"));
  ASSERT_TRUE(has_last_update(metrics, "agg"));
  EXPECT_EQ(0.0, last_update(metrics, "agg").Value());
  EXPECT_GT(last_attempted(metrics, "agg").Value(), 0.0);
  EXPECT_FALSE(has_last_successful(metrics, "agg"));

  write_default_feed(dir / "provider-a");
  write_default_feed(dir / "provider-b");
  write_manifest(dir, {"provider-a", "provider-b"});
  run_update(c, gbfs, metrics);

  EXPECT_FALSE(has_feed_timestamp(metrics, "agg"));
  EXPECT_GT(last_update(metrics, "agg").Value(), 0.0);
  EXPECT_GT(last_successful(metrics, "agg").Value(), 0.0);
  EXPECT_EQ(last_attempted(metrics, "agg").Value(),
            last_successful(metrics, "agg").Value());
  for (auto const id : {"agg:provider-a", "agg:provider-b"}) {
    EXPECT_TRUE(has_feed_timestamp(metrics, id));
    EXPECT_TRUE(has_last_update(metrics, id));
    EXPECT_TRUE(has_last_attempted(metrics, id));
    EXPECT_TRUE(has_last_successful(metrics, id));
    EXPECT_TRUE(has_vehicle_count(metrics, id));
  }

  // provider removed from manifest: its metrics are removed
  write_manifest(dir, {"provider-a"});
  run_update(c, gbfs, metrics);

  EXPECT_TRUE(has_feed_timestamp(metrics, "agg:provider-a"));
  EXPECT_FALSE(has_feed_timestamp(metrics, "agg:provider-b"));
  EXPECT_FALSE(has_last_update(metrics, "agg:provider-b"));
  EXPECT_FALSE(has_last_attempted(metrics, "agg:provider-b"));
  EXPECT_FALSE(has_last_successful(metrics, "agg:provider-b"));
  EXPECT_FALSE(has_vehicle_count(metrics, "agg:provider-b"));

  // manifest can't be loaded: keep previous provider feeds
  write_file(dir / "manifest.json", "{");
  reset_update_timestamps(metrics, "agg");
  run_update(c, gbfs, metrics);

  auto const idx = gbfs->provider_by_id_.at("agg:provider-a");
  EXPECT_NE(nullptr, gbfs->providers_.at(idx));
  EXPECT_TRUE(has_feed_timestamp(metrics, "agg:provider-a"));
  EXPECT_TRUE(has_vehicle_count(metrics, "agg:provider-a"));
  EXPECT_FALSE(has_feed_timestamp(metrics, "agg"));
  EXPECT_EQ(0.0, last_update(metrics, "agg").Value());
  EXPECT_GT(last_attempted(metrics, "agg").Value(), 0.0);
  EXPECT_EQ(0.0, last_successful(metrics, "agg").Value());

  // valid json, but not a manifest: keep previous provider feeds
  write_file(dir / "manifest.json", R"({"error": "rate limited"})");
  last_attempted(metrics, "agg").Set(0.0);
  run_update(c, gbfs, metrics);

  EXPECT_NE(nullptr,
            gbfs->providers_.at(gbfs->provider_by_id_.at("agg:provider-a")));
  EXPECT_TRUE(has_feed_timestamp(metrics, "agg:provider-a"));
  EXPECT_EQ(0.0, last_update(metrics, "agg").Value());
  EXPECT_GT(last_attempted(metrics, "agg").Value(), 0.0);
  EXPECT_EQ(0.0, last_successful(metrics, "agg").Value());
}

TEST(motis, gbfs_update_metrics_of_aggregated_feed_with_valid_manifest) {
  auto const dir = make_temp_dir("manifest-valid");
  write_default_feed(dir / "provider-a");
  write_manifest(dir, {"provider-a"});
  auto c = make_gbfs_config(dir, "agg");
  c.gbfs_->feeds_.at("agg").ttl_->overwrite_->at("manifest") = 3600U;
  auto metrics = metrics_registry{};
  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(c, gbfs, metrics);

  EXPECT_GT(last_successful(metrics, "agg").Value(), 0.0);

  // manifest is not fetched again while valid
  write_file(dir / "manifest.json", "{");
  reset_update_timestamps(metrics, "agg");
  run_update(c, gbfs, metrics);

  EXPECT_GT(last_update(metrics, "agg").Value(), 0.0);
  EXPECT_EQ(0.0, last_attempted(metrics, "agg").Value());
  EXPECT_EQ(0.0, last_successful(metrics, "agg").Value());
  EXPECT_GT(last_successful(metrics, "agg:provider-a").Value(), 0.0);
  EXPECT_FALSE(metrics.gbfs_fetch_errors_total_.Has(
      {{"provider_id", "agg"}, {"file", "manifest"}}));
  auto const idx = gbfs->provider_by_id_.at("agg:provider-a");
  EXPECT_NE(nullptr, gbfs->providers_.at(idx));
}

TEST(motis, gbfs_update_aggregated_feed_without_providers) {
  auto const dir = make_temp_dir("manifest-empty");
  auto const c = make_gbfs_config(dir, "agg");
  auto metrics = metrics_registry{};
  auto gbfs = std::shared_ptr<gbfs_data>{};

  write_manifest(dir, {});
  run_update(c, gbfs, metrics);
  ASSERT_NE(nullptr, gbfs);

  write_default_feed(dir / "provider-a");
  write_manifest(dir, {"provider-a"});
  run_update(c, gbfs, metrics);
  auto const idx = gbfs->provider_by_id_.at("agg:provider-a");
  ASSERT_NE(nullptr, gbfs->providers_.at(idx));

  auto const prev = gbfs;
  write_manifest(dir, {});
  run_update(c, gbfs, metrics);
  ASSERT_NE(prev, gbfs);
  EXPECT_EQ(nullptr, gbfs->providers_.at(idx));
  EXPECT_FALSE(has_feed_timestamp(metrics, "agg:provider-a"));
}

TEST(motis, gbfs_update_metrics_for_standalone_feed) {
  auto const dir = make_temp_dir("standalone-metrics");
  write_default_feed(dir);
  auto const c = make_gbfs_config(dir);
  auto metrics = metrics_registry{};
  auto gbfs = std::shared_ptr<gbfs_data>{};

  run_update(c, gbfs, metrics);
  EXPECT_GT(last_successful(metrics, "test").Value(), 0.0);
  EXPECT_EQ(last_attempted(metrics, "test").Value(),
            last_successful(metrics, "test").Value());

  // one file can't be loaded
  write_file(dir / "station_status.json", "{");
  reset_update_timestamps(metrics, "test");
  run_update(c, gbfs, metrics);
  EXPECT_GT(last_update(metrics, "test").Value(), 0.0);
  EXPECT_GT(last_attempted(metrics, "test").Value(), 0.0);
  EXPECT_EQ(0.0, last_successful(metrics, "test").Value());

  // discovery can't be loaded
  write_station_status(dir);
  write_file(dir / "gbfs.json", "{");
  reset_update_timestamps(metrics, "test");
  run_update(c, gbfs, metrics);
  EXPECT_EQ(0.0, last_update(metrics, "test").Value());
  EXPECT_GT(last_attempted(metrics, "test").Value(), 0.0);
  EXPECT_EQ(0.0, last_successful(metrics, "test").Value());

  write_discovery(dir);
  run_update(c, gbfs, metrics);
  EXPECT_GT(last_successful(metrics, "test").Value(), 0.0);
}

TEST(motis, gbfs_update_metrics_while_files_are_valid) {
  auto const dir = make_temp_dir("standalone-metrics-ttl");
  write_default_feed(dir);
  auto c = make_gbfs_config(dir);
  for (auto& [_, ttl] : *c.gbfs_->feeds_.at("test").ttl_->overwrite_) {
    ttl = 3600U;
  }
  auto metrics = metrics_registry{};
  auto gbfs = std::shared_ptr<gbfs_data>{};

  run_update(c, gbfs, metrics);
  EXPECT_GT(last_successful(metrics, "test").Value(), 0.0);

  reset_update_timestamps(metrics, "test");
  run_update(c, gbfs, metrics);
  EXPECT_GT(last_update(metrics, "test").Value(), 0.0);
  EXPECT_EQ(0.0, last_attempted(metrics, "test").Value());
  EXPECT_EQ(0.0, last_successful(metrics, "test").Value());
}

TEST(motis, gbfs_update_aggregated_feed_becomes_standalone) {
  auto const dir = make_temp_dir("switch-to-standalone");
  write_default_feed(dir / "provider-a");
  write_manifest(dir, {"provider-a"});

  auto metrics = metrics_registry{};
  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir, "feed");
  run_update(c, gbfs, metrics);
  auto const child_idx = gbfs->provider_by_id_.at("feed:provider-a");

  write_default_feed(dir);
  fs::copy_file(dir / "gbfs.json", dir / "manifest.json",
                fs::copy_options::overwrite_existing);
  run_update(c, gbfs, metrics);

  EXPECT_TRUE(gbfs->aggregated_feeds_->empty());
  EXPECT_EQ(1U, gbfs->standalone_feeds_->size());
  EXPECT_EQ(nullptr, gbfs->providers_.at(child_idx));
  auto const& p = gbfs->providers_.at(gbfs->provider_by_id_.at("feed"));
  ASSERT_NE(nullptr, p);
  EXPECT_EQ(1U, p->stations_.size());
  EXPECT_TRUE(has_feed_timestamp(metrics, "feed"));
  EXPECT_FALSE(has_feed_timestamp(metrics, "feed:provider-a"));
}

TEST(motis, gbfs_update_standalone_feed_becomes_aggregated) {
  auto const dir = make_temp_dir("switch-to-aggregated");
  write_default_feed(dir);

  auto metrics = metrics_registry{};
  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir, "feed");
  run_update(c, gbfs, metrics);
  auto const idx = gbfs->provider_by_id_.at("feed");

  write_default_feed(dir / "provider-a");
  write_manifest(dir, {"provider-a"});
  run_update(c, gbfs, metrics);

  EXPECT_TRUE(gbfs->standalone_feeds_->empty());
  EXPECT_EQ(1U, gbfs->aggregated_feeds_->size());
  EXPECT_EQ(nullptr, gbfs->providers_.at(idx));
  auto const& p =
      gbfs->providers_.at(gbfs->provider_by_id_.at("feed:provider-a"));
  ASSERT_NE(nullptr, p);
  EXPECT_EQ(1U, p->stations_.size());
  EXPECT_TRUE(has_last_successful(metrics, "feed"));
  EXPECT_FALSE(has_feed_timestamp(metrics, "feed"));
  EXPECT_TRUE(has_feed_timestamp(metrics, "feed:provider-a"));
}

TEST(motis, gbfs_update_removed_provider_is_removed_from_rtree_and_cache) {
  auto const dir = make_temp_dir("manifest-cleanup");
  write_default_feed(dir / "provider-a");
  write_default_feed(dir / "provider-b");
  write_manifest(dir, {"provider-a", "provider-b"});

  auto gbfs = std::shared_ptr<gbfs_data>{};
  auto const c = make_gbfs_config(dir, "agg");
  run_update(c, gbfs);
  auto const& p =
      *gbfs->providers_.at(gbfs->provider_by_id_.at("agg:provider-b"));
  auto const idx = p.idx_;
  auto const station_pos = p.stations_.begin()->second.info_.pos_;
  auto const vehicle_pos = p.vehicle_status_.front().pos_;
  ASSERT_TRUE(rtree_contains(*gbfs, station_pos, idx));
  ASSERT_TRUE(rtree_contains(*gbfs, vehicle_pos, idx));
  ASSERT_TRUE(gbfs->cache_.contains(idx));

  write_manifest(dir, {"provider-a"});
  run_update(c, gbfs);

  EXPECT_EQ(nullptr, gbfs->providers_.at(idx));
  EXPECT_FALSE(rtree_contains(*gbfs, station_pos, idx));
  EXPECT_FALSE(rtree_contains(*gbfs, vehicle_pos, idx));
  EXPECT_FALSE(gbfs->cache_.contains(idx));
}

// Discovery URLs are rewritten to absolute URLs.
struct gbfs_http_server {
  gbfs_http_server(boost::asio::io_context& ioc, fs::path dir)
      : dir_{std::move(dir)},
        srv_{ioc, [this](auto const& req) { return handle(req); }} {}

  motis::test::http_test_server::response_t handle(
      motis::test::http_test_server::request_t const& req) {
    namespace http = boost::beast::http;
    using motis::test::http_test_server;
    if (fail_) {
      return http_test_server::make_response(
          req, http::status::internal_server_error, "down");
    }
    if (req.target() == "/token") {
      token_requests_.push_back(req);
      if (token_fail_) {
        return http_test_server::make_response(
            req, http::status::internal_server_error,
            R"({"error":"server_error"})");
      }
      return http_test_server::make_response(
          req, http::status::ok,
          json::serialize(json::value{{"access_token", token_},
                                      {"token_type", "Bearer"},
                                      {"expires_in", 3600}}));
    }
    if (!token_.empty() &&
        req[http::field::authorization] != fmt::format("Bearer {}", token_)) {
      return http_test_server::make_response(req, http::status::unauthorized);
    }
    auto const name = std::string{req.target().substr(1)};
    auto content = std::string{};
    {
      auto in = std::ifstream{dir_ / fmt::format("{}.json", name)};
      if (!in) {
        return http_test_server::make_response(req, http::status::not_found);
      }
      content.assign(std::istreambuf_iterator<char>{in}, {});
    }
    if (name == "gbfs") {
      auto j = json::parse(content);
      for (auto& feed : j.at("data").at("feeds").as_array()) {
        auto& url = feed.as_object()["url"];
        url = srv_.url(url.as_string());
      }
      content = json::serialize(j);
    }
    auto const etag = fmt::format("\"{}\"", std::hash<std::string>{}(content));
    if (req[http::field::if_none_match] == etag) {
      ++n_not_modified_;
      return http_test_server::make_response(req, http::status::not_modified,
                                             "", {{http::field::etag, etag}});
    }
    return http_test_server::make_response(req, http::status::ok, content,
                                           {{http::field::etag, etag}});
  }

  std::size_t n_file_requests() const {
    return srv_.requests_.size() - token_requests_.size();
  }

  fs::path dir_;
  motis::test::http_test_server srv_;
  bool fail_{false};
  unsigned n_not_modified_{0U};
  std::string token_{};  // if set, file requests require this bearer token
  bool token_fail_{false};
  std::vector<motis::test::http_test_server::request_t> token_requests_;
};

void run_http_update(boost::asio::io_context& ioc,
                     config const& c,
                     std::shared_ptr<gbfs_data>& gbfs,
                     metrics_registry& metrics,
                     http_cache* cache) {
  auto& d = street_data();
  boost::asio::co_spawn(
      ioc,
      [&]() -> boost::asio::awaitable<void> {
        co_await update(c, *d.w_, *d.l_, gbfs, &metrics, cache);
        ioc.stop();
      },
      boost::asio::detached);
  ioc.run();
  ioc.restart();
}

TEST(motis, gbfs_update_http_conditional_requests_and_stale_cache) {
  auto const dir = make_temp_dir("http-cache-feed");
  write_default_feed(dir);

  auto ioc = boost::asio::io_context{};
  auto server = gbfs_http_server{ioc, dir};
  auto c = make_gbfs_config(dir);
  c.gbfs_->feeds_.at("test").url_ = server.srv_.url("gbfs");

  auto const check_provider = [](std::shared_ptr<gbfs_data> const& gbfs) {
    ASSERT_NE(nullptr, gbfs);
    ASSERT_TRUE(gbfs->provider_by_id_.contains("test"));
    auto const& p = gbfs->providers_.at(gbfs->provider_by_id_.at("test"));
    ASSERT_NE(nullptr, p);
    EXPECT_EQ("Test Bikes", p->sys_info_.name_);
    ASSERT_EQ(1U, p->stations_.size());
    EXPECT_EQ(3U, p->stations_.at(std::string{kStation1})
                      .status_.num_vehicles_available_);
    ASSERT_EQ(1U, p->vehicle_status_.size());
  };

  auto const count = [](prometheus::Family<prometheus::Counter>& family,
                        std::string const& file) {
    return family.Add({{"provider_id", "test"}, {"file", file}}).Value();
  };

  auto cache = http_cache{};

  {
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    run_http_update(ioc, c, gbfs, metrics, &cache);
    check_provider(gbfs);
    EXPECT_EQ(0U, server.n_not_modified_);
    EXPECT_EQ(1.0, count(metrics.gbfs_fetches_total_, "station_status"));
    EXPECT_EQ(
        0.0, count(metrics.gbfs_fetches_not_modified_total_, "station_status"));
    EXPECT_TRUE(utl::all_of(server.srv_.requests_, [](auto const& req) {
      return req[boost::beast::http::field::if_none_match].empty();
    }));

    // ttl=0: everything is refetched
    auto const n_requests = server.srv_.requests_.size();
    run_http_update(ioc, c, gbfs, metrics, &cache);
    check_provider(gbfs);
    EXPECT_EQ(n_requests, server.n_not_modified_);
    EXPECT_EQ(2.0, count(metrics.gbfs_fetches_total_, "station_status"));
    EXPECT_EQ(
        1.0, count(metrics.gbfs_fetches_not_modified_total_, "station_status"));
    EXPECT_EQ(0.0, count(metrics.gbfs_fetches_stale_total_, "station_status"));
  }

  // server down, no previous gbfs_data
  server.fail_ = true;
  {
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    run_http_update(ioc, c, gbfs, metrics, &cache);
    check_provider(gbfs);
    EXPECT_EQ(1.0, count(metrics.gbfs_fetches_total_, "station_status"));
    EXPECT_EQ(1.0, count(metrics.gbfs_fetches_stale_total_, "station_status"));
    EXPECT_EQ(1.0, count(metrics.gbfs_fetch_errors_total_, "station_status"));
    EXPECT_EQ(1.0, count(metrics.gbfs_fetches_stale_total_, "gbfs"));
    EXPECT_TRUE(has_last_attempted(metrics, "test"));
    EXPECT_FALSE(has_last_successful(metrics, "test"));
    EXPECT_EQ(0.0, last_update(metrics, "test").Value());
  }

  {
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    run_http_update(ioc, c, gbfs, metrics, nullptr);
    ASSERT_NE(nullptr, gbfs);
    EXPECT_FALSE(gbfs->provider_by_id_.contains("test"));
  }

  {
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    auto c_no_stale = c;
    c_no_stale.gbfs_->max_stale_age_ = 0U;
    run_http_update(ioc, c_no_stale, gbfs, metrics, &cache);
    ASSERT_NE(nullptr, gbfs);
    EXPECT_FALSE(gbfs->provider_by_id_.contains("test"));
    EXPECT_EQ(1.0, count(metrics.gbfs_fetches_total_, "gbfs"));
    EXPECT_EQ(0.0, count(metrics.gbfs_fetches_stale_total_, "gbfs"));
    EXPECT_EQ(1.0, count(metrics.gbfs_fetch_errors_total_, "gbfs"));
  }

  server.srv_.stop();
  ioc.run();
}

TEST(motis, gbfs_update_http_stale_data_keeps_ttl) {
  auto const dir = make_temp_dir("http-cache-stale-ttl");
  write_default_feed(dir);

  auto ioc = boost::asio::io_context{};
  auto server = gbfs_http_server{ioc, dir};
  auto c = make_gbfs_config(dir);
  auto& feed = c.gbfs_->feeds_.at("test");
  feed.url_ = server.srv_.url("gbfs");
  for (auto& [_, ttl] : *feed.ttl_->overwrite_) {
    ttl = 3600U;
  }

  auto cache = http_cache{};
  {
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    run_http_update(ioc, c, gbfs, metrics, &cache);
  }

  auto metrics = metrics_registry{};
  auto gbfs = std::shared_ptr<gbfs_data>{};
  server.fail_ = true;
  run_http_update(ioc, c, gbfs, metrics, &cache);
  ASSERT_TRUE(gbfs->provider_by_id_.contains("test"));
  EXPECT_FALSE(has_last_successful(metrics, "test"));

  // no additional load on a failing upstream: retried only after the ttl
  server.fail_ = false;
  auto const n_requests = server.srv_.requests_.size();
  run_http_update(ioc, c, gbfs, metrics, &cache);
  EXPECT_EQ(n_requests, server.srv_.requests_.size());
  ASSERT_TRUE(gbfs->provider_by_id_.contains("test"));

  server.srv_.stop();
  ioc.run();
}

config make_config_with_standalone_duplicate(fs::path const& agg_dir,
                                             fs::path const& standalone_dir) {
  auto c = make_gbfs_config(agg_dir, "agg");
  c.gbfs_->feeds_.emplace(
      "standalone", make_gbfs_config(standalone_dir).gbfs_->feeds_.at("test"));
  return c;
}

bool has_provider(gbfs_data const& gbfs, std::string const& id) {
  auto const it = gbfs.provider_by_id_.find(id);
  return it != end(gbfs.provider_by_id_) &&
         gbfs.providers_.at(it->second) != nullptr;
}

TEST(motis, gbfs_update_skips_manifest_entry_with_configured_upstream_url) {
  auto const dir = make_temp_dir("upstream-dedup-manifest");
  write_default_feed(dir / "provider-a");
  write_default_feed(dir / "provider-b");
  auto const standalone_url = (dir / "provider-b").string();
  auto const manifest = json::serialize(json::value{
      {"last_updated", 1},
      {"ttl", 0},
      {"version", "3.0"},
      {"data",
       {{"datasets",
         {{{"system_id", "provider-a"},
           {"versions", {{{"version", "2.3"}, {"url", "provider-a"}}}}},
          {{"system_id", "provider-b"},
           {"_upstream_url", standalone_url},
           {"versions", {{{"version", "2.3"}, {"url", "provider-b"}}}}}}}}},
  });
  write_file(dir / "gbfs.json", manifest);
  write_file(dir / "manifest.json", manifest);

  auto gbfs = std::shared_ptr<gbfs_data>{};
  run_update(make_config_with_standalone_duplicate(dir, standalone_url), gbfs);

  EXPECT_TRUE(has_provider(*gbfs, "agg:provider-a"));
  EXPECT_FALSE(has_provider(*gbfs, "agg:provider-b"));
  EXPECT_TRUE(has_provider(*gbfs, "standalone"));
}

TEST(motis, gbfs_normalize_url) {
  auto const same = [](std::string_view a, std::string_view b) {
    return normalize_gbfs_url(a) == normalize_gbfs_url(b);
  };

  EXPECT_TRUE(same("https://example.com/customer/gbfs/v2/gbfs.json",
                   "https://example.com/customer/gbfs/v3.0/"
                   "gbfs.json"));
  EXPECT_TRUE(same("https://example.com/api/public/gbfs/2/donkey_kiel/gbfs",
                   "https://example.com/api/public/gbfs/3.0/donkey_kiel/"
                   "gbfs.json"));
  EXPECT_TRUE(
      same("https://example.com/contracts/bruxelles/gbfs/gbfs.json",
           "https://example.com/contracts/bruxelles/gbfs/v3/gbfs.json"));
  EXPECT_TRUE(same("https://example.com/gbfs/gbfs.json",
                   "https://example.com/gbfs/2-2/gbfs.json"));
  EXPECT_TRUE(same("http://GBFS.example.com/gbfs/gbfs.json/",
                   "https://gbfs.example.com/gbfs/2.3/gbfs.json"));
  EXPECT_TRUE(same("/data/gbfs/provider/", "/data/gbfs/provider"));

  EXPECT_FALSE(same("https://example.com/maps/gbfs/v2/nextbike_wr/gbfs.json",
                    "https://example.com/maps/gbfs/v2/nextbike_bs/gbfs.json"));
  EXPECT_FALSE(same("https://example.com/bz/2.1/gbfs.json",
                    "https://example.com/me/2.1/gbfs.json"));
  EXPECT_FALSE(same("https://example.com/customer/gbfs/v2/en/gbfs.json",
                    "https://example.com/customer/gbfs/v2/fr/gbfs.json"));
  EXPECT_FALSE(same("https://example.com/feeds/1/gbfs.json",
                    "https://example.com/feeds/2/gbfs.json"));
  EXPECT_FALSE(same("https://example.com/gbfs.json?system=a",
                    "https://example.com/gbfs.json?system=b"));
}

config make_oauth_config(
    fs::path const& dir,
    gbfs_http_server const& server,
    config::gbfs::oauth_settings::auth_method const auth_method) {
  auto c = make_gbfs_config(dir);
  auto& feed = c.gbfs_->feeds_.at("test");
  feed.url_ = server.srv_.url("gbfs");
  feed.oauth_ =
      config::gbfs::oauth_settings{.token_url_ = server.srv_.url("token"),
                                   .client_id_ = "client",
                                   .client_secret_ = "s3cr3t",
                                   .auth_method_ = auth_method,
                                   .expires_in_ = std::nullopt};
  return c;
}

TEST(motis, gbfs_update_http_oauth) {
  namespace http = boost::beast::http;
  using auth_method = config::gbfs::oauth_settings::auth_method;

  for (auto const method :
       {auth_method::client_secret_basic, auth_method::client_secret_post}) {
    auto const dir =
        make_temp_dir(fmt::format("http-oauth-{}", static_cast<int>(method)));
    write_default_feed(dir);

    auto ioc = boost::asio::io_context{};
    auto server = gbfs_http_server{ioc, dir};
    server.token_ = "t0k3n";
    auto const c = make_oauth_config(dir, server, method);

    auto cache = http_cache{};
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    run_http_update(ioc, c, gbfs, metrics, &cache);
    ASSERT_NE(nullptr, gbfs);
    EXPECT_TRUE(has_provider(*gbfs, "test"));

    ASSERT_EQ(1U, server.token_requests_.size());
    auto const& token_req = server.token_requests_.front();
    EXPECT_EQ(http::verb::post, token_req.method());
    if (method == auth_method::client_secret_basic) {
      EXPECT_EQ("Basic Y2xpZW50OnMzY3IzdA==",
                token_req[http::field::authorization]);
      EXPECT_EQ("grant_type=client_credentials", token_req.body());
    } else {
      EXPECT_TRUE(token_req[http::field::authorization].empty());
      EXPECT_EQ(
          "grant_type=client_credentials&client_id=client&client_secret="
          "s3cr3t",
          token_req.body());
    }
    EXPECT_GT(server.n_file_requests(), 0U);
    EXPECT_TRUE(utl::all_of(server.srv_.requests_, [](auto const& req) {
      return req.target() == "/token" ||
             req[http::field::authorization] == "Bearer t0k3n";
    }));

    server.srv_.stop();
    ioc.run();
  }
}

TEST(motis, gbfs_update_http_oauth_token_error_uses_stale) {
  auto const dir = make_temp_dir("http-oauth-stale");
  write_default_feed(dir);

  auto ioc = boost::asio::io_context{};
  auto server = gbfs_http_server{ioc, dir};
  server.token_ = "t0k3n";
  auto const c = make_oauth_config(
      dir, server,
      config::gbfs::oauth_settings::auth_method::client_secret_basic);

  auto cache = http_cache{};
  {
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    run_http_update(ioc, c, gbfs, metrics, &cache);
    ASSERT_TRUE(has_provider(*gbfs, "test"));
  }

  // fresh feed state -> new token required, token endpoint fails
  server.token_fail_ = true;
  auto const n_file_requests = server.n_file_requests();
  {
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    run_http_update(ioc, c, gbfs, metrics, &cache);
    EXPECT_TRUE(has_provider(*gbfs, "test"));
    EXPECT_EQ(n_file_requests, server.n_file_requests());
    EXPECT_EQ(1.0, metrics.gbfs_fetches_stale_total_
                       .Add({{"provider_id", "test"}, {"file", "gbfs"}})
                       .Value());
  }
  {
    auto metrics = metrics_registry{};
    auto gbfs = std::shared_ptr<gbfs_data>{};
    run_http_update(ioc, c, gbfs, metrics, nullptr);
    EXPECT_FALSE(has_provider(*gbfs, "test"));
  }

  server.srv_.stop();
  ioc.run();
}
