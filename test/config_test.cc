#include "gtest/gtest.h"

#include "motis/config.h"

using namespace motis;
using namespace std::string_literals;

TEST(motis, config) {
  auto const c = config{
      .osm_ = {"europe-latest.osm.pbf"},
      .tiles_ = {{.profile_ = "deps/tiles/profile/profile.lua"}},
      .timetable_ = {config::timetable{
          .first_day_ = "2024-10-02",
          .num_days_ = 2U,
          .datasets_ =
              {{"de",
                {.path_ = "delfi.gtfs.zip",
                 .clasz_bikes_allowed_ = {{{"LONGDISTANCE", false},
                                           {"REGIONAL", true}}},
                 .clasz_reservation_not_required_ = {{{"LONGDISTANCE", true},
                                                      {"COACH", false}}},
                 .rt_ =
                     {{{.url_ =
                            R"(https://stc.traines.eu/mirror/german-delfi-gtfs-rt/latest.gtfs-rt.pbf)",
                        .headers_ = {{{"Authorization", "test"}}}}}}}},
               {"nl",
                {.path_ = "nl.gtfs.zip",
                 .rt_ =
                     {{{.url_ = R"(https://gtfs.ovapi.nl/nl/trainUpdates.pb)"},
                       {.url_ =
                            R"(https://gtfs.ovapi.nl/nl/tripUpdates.pb)"}}}}}},
          .assistance_times_ = {"assistance.csv"}}},
      .street_routing_ = true,
      .limits_ = config::limits{},
      .osr_footpath_ = true,
      .geocoding_ = true};

  EXPECT_EQ(fmt::format(R"(
osm: europe-latest.osm.pbf
tiles:
  profile: deps/tiles/profile/profile.lua
  db_size: 274877906944
  flush_threshold: 100000
timetable:
  first_day: 2024-10-02
  num_days: 2
  railviz: true
  with_shapes: true
  adjust_footpaths: true
  merge_dupes_intra_src: false
  merge_dupes_inter_src: false
  link_stop_distance: 100
  update_interval: 60
  http_timeout: 30
  canned_rt: false
  incremental_rt_update: false
  rt_max_stale_age: 600
  extend_missing_footpaths: false
  max_footpath_length: 15
  default_transfer_time: 2
  max_matching_distance: 25.000000
  preprocess_max_matching_distance: 250.000000
  datasets:
    de:
      path: delfi.gtfs.zip
      extend_calendar: false
      default_bikes_allowed: false
      default_cars_allowed: false
      default_reservation_not_required: true
      clasz_bikes_allowed:
        LONGDISTANCE: false
        REGIONAL: true
      clasz_reservation_not_required:
        COACH: false
        LONGDISTANCE: true
      rt:
        - url: https://stc.traines.eu/mirror/german-delfi-gtfs-rt/latest.gtfs-rt.pbf
          headers:
            Authorization: test
          protocol: gtfsrt
    nl:
      path: nl.gtfs.zip
      extend_calendar: false
      default_bikes_allowed: false
      default_cars_allowed: false
      default_reservation_not_required: true
      clasz_reservation_not_required:
        AIR: false
        COACH: false
        NIGHT: false
        ODM: false
        RIDESHARING: false
      rt:
        - url: https://gtfs.ovapi.nl/nl/trainUpdates.pb
          protocol: gtfsrt
        - url: https://gtfs.ovapi.nl/nl/tripUpdates.pb
          protocol: gtfsrt
  assistance_times: assistance.csv
elevators: false
street_routing: true
limits:
  extract_max_boxes: 16
  extract_max_concurrent: 1
  extract_max_retained_stop_times: 50000000
  geocode_max_suggestions: 512
  gpu_timeout_ms: 2000
  gtfsrt_expose_max_trip_updates: 100
  levels_max_box_diagonal_meters: 20000
  map_max_results: 20000
  max_max_matching_distance: 250.000000
  onetoall_max_results: 65535
  onetoall_max_travel_minutes: 90
  onetomany_max_many: 128
  plan_max_leg_alternatives: 10
  plan_max_radius_meters: 200000
  plan_max_results: 256
  plan_max_search_window_minutes: 5760
  reverse_geocode_max_results: 512
  routing_max_timeout_seconds: 90
  stop_max_radius_meters: 10000
  stops_max_results: 8192
  stoptimes_max_results: 1024
  street_routing_max_direct_seconds: 21600
  street_routing_max_prepost_transit_seconds: 3600
osr_footpath: true
geocoding: true
reverse_geocoding: false
)",
                        std::thread::hardware_concurrency()),
            (std::stringstream{} << "\n"
                                 << c << "\n")
                .str());

  EXPECT_EQ(c, config::read(R"(
osm: europe-latest.osm.pbf
tiles:
  profile: deps/tiles/profile/profile.lua
timetable:
  first_day: 2024-10-02
  num_days: 2
  datasets:
    de:
      path: delfi.gtfs.zip
      clasz_bikes_allowed:
        LONGDISTANCE: false
        REGIONAL: true
      clasz_reservation_not_required:
        COACH: false
        LONGDISTANCE: true
      rt:
        - url: https://stc.traines.eu/mirror/german-delfi-gtfs-rt/latest.gtfs-rt.pbf
          headers:
            Authorization: test
    nl:
      path: nl.gtfs.zip
      default_bikes_allowed: false
      default_cars_allowed: false
      default_reservation_not_required: true
      extend_calendar: false
      rt:
        - url: https://gtfs.ovapi.nl/nl/trainUpdates.pb
        - url: https://gtfs.ovapi.nl/nl/tripUpdates.pb
  assistance_times: assistance.csv
elevators: false
street_routing: true
osr_footpath: true
geocoding: true
)"s));

  EXPECT_TRUE(c.use_street_routing());

  // Using street_routing struct
  {
    // Setting height_data_dir
    {
      auto const street_routing_config =
          config{.osm_ = {"europe-latest.osm.pbf"},
                 .street_routing_ =
                     config::street_routing{.elevation_data_dir_ = "srtm/"},
                 .limits_ = config::limits{}};
      EXPECT_EQ(street_routing_config, config::read(R"(
street_routing:
  elevation_data_dir: srtm/
osm: europe-latest.osm.pbf
)"s));
      EXPECT_TRUE(street_routing_config.use_street_routing());
    }

    // Using empty street_routing map
    {
      auto const street_routing_config =
          config{.osm_ = {"europe-latest.osm.pbf"},
                 .street_routing_ = config::street_routing{},
                 .limits_ = config::limits{}};
      EXPECT_EQ(street_routing_config, config::read(R"(
street_routing: {}
osm: europe-latest.osm.pbf
)"s));
      EXPECT_TRUE(street_routing_config.use_street_routing());
    }

    // No street_routing defined
    EXPECT_FALSE(config::read(R"(
osm: europe-latest.osm.pbf
)"s)
                     .use_street_routing());

    // street_routing disabled
    EXPECT_FALSE(config::read(R"(
osm: europe-latest.osm.pbf
street_routing: false
)"s)
                     .use_street_routing());

    // Will throw if street_routing is set but osm is not
    EXPECT_ANY_THROW(config::read(R"(
street_routing: {}
)"s));
  }
}

TEST(motis, config_gbfs_cache_size) {
  EXPECT_ANY_THROW(config::read(R"(
osm: europe-latest.osm.pbf
gbfs:
  cache_size: 0
)"s));
}

TEST(motis, config_gpu_limits) {
  auto const c = config::read(R"(
server:
  gpus:
    - states: 4
    - states: 1
      mc_states: 1
limits:
  gpu_mc_bag_pool_blocks: 3
  gpu_mc_breadcrumbs: 4
  gpu_rt_locations: 0
  gpu_rt_transports: 1000
  gpu_timeout_ms: 500
)"s);
  EXPECT_EQ((std::vector<config::server::gpu>{
                {.states_ = 4U}, {.states_ = 1U, .mc_states_ = 1U}}),
            c.get_gpus());
  EXPECT_EQ((config::limits{.gpu_mc_bag_pool_blocks_ = 3U,
                            .gpu_mc_breadcrumbs_ = 4U,
                            .gpu_rt_locations_ = 0U,
                            .gpu_rt_transports_ = 1000U,
                            .gpu_timeout_ms_ = 500U}),
            c.get_limits());

  EXPECT_ANY_THROW(config::read(R"(
limits:
  gpu_timeout_ms: 0
)"s));
}
