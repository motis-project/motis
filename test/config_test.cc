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
  first_day: '2024-10-02'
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
  max_matching_distance: 25
  preprocess_max_matching_distance: 250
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
        - url: 'https://stc.traines.eu/mirror/german-delfi-gtfs-rt/latest.gtfs-rt.pbf'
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
        - url: 'https://gtfs.ovapi.nl/nl/trainUpdates.pb'
          protocol: gtfsrt
        - url: 'https://gtfs.ovapi.nl/nl/tripUpdates.pb'
          protocol: gtfsrt
  assistance_times: assistance.csv
elevators: false
street_routing: true
limits:
  geocode_max_suggestions: 512
  gpu_timeout_ms: 2000
  gtfsrt_expose_max_trip_updates: 100
  levels_max_box_diagonal_meters: 20000
  map_max_results: 20000
  max_max_matching_distance: 250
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
                                 << c)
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
timetable:
  datasets: {nl: {path: nl.zip}}
states:
  gpus:
    - raptor: 4
    - raptor: 1
      raptor_mc: 1
limits:
  gpu_mc_bag_pool_blocks: 3
  gpu_mc_breadcrumbs: 4
  gpu_rt_locations: 0
  gpu_rt_transports: 1000
  gpu_timeout_ms: 500
)"s);
  EXPECT_EQ((std::vector<config::raptor_states>{
                {.total_ = 4U, .mc_ = 4U, .via_ = 0U},
                {.total_ = 1U, .mc_ = 1U, .via_ = 0U}}),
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

// Options with enum, bool-or-struct and text-or-map types, written by hand in
// the config file.
TEST(motis, config_enums_and_variants) {
  auto const c = config::read(R"(
osm: europe-latest.osm.pbf
osr_footpath: true
timetable:
  datasets:
    x:
      path: x.zip
      clasz_reservation_not_required:
        COACH: true
      rt:
        - url: http://localhost/siri
          protocol: siri_json
  route_shapes:
    mode: missing
gbfs:
  feeds:
    a:
      url: http://localhost/a
      name: 5 Minuten
      ignore_geofencing: true
      oauth:
        token_url: http://localhost/token
        client_id: id
        client_secret: secret
        auth_method: client_secret_post
    b:
      url: http://localhost/b
      name:
        x: true if free
      ignore_geofencing:
        x: true
elevators:
  feeds:
    e:
      url: http://localhost/e
street_routing:
  elevation_data_dir: srtm/
)"s);

  // enums are read by name
  auto const& d = c.timetable_->datasets_.at("x");
  EXPECT_EQ(config::timetable::dataset::rt::protocol::siri_json,
            d.rt_->at(0).protocol_);
  EXPECT_EQ(config::timetable::route_shapes::mode::missing,
            c.timetable_->route_shapes_->mode_);
  auto const& a = c.gbfs_->feeds_.at("a");
  EXPECT_EQ(config::gbfs::oauth_settings::auth_method::client_secret_post,
            a.oauth_->auth_method_);

  // a given map replaces the default map (AIR, COACH, NIGHT, ... = false)
  EXPECT_EQ((std::map<std::string, bool>{{"COACH", true}}),
            d.clasz_reservation_not_required_);

  // text or map, bool or map: text starting with a number or bool stays text
  auto const& b = c.gbfs_->feeds_.at("b");
  using names_t = std::map<std::string, std::string>;
  EXPECT_EQ("5 Minuten", std::get<std::string>(*a.name_));
  EXPECT_EQ((names_t{{"x", "true if free"}}), std::get<names_t>(*b.name_));
  EXPECT_TRUE(std::get<bool>(*a.ignore_geofencing_));
  EXPECT_EQ((std::map<std::string, bool>{{"x", true}}),
            (std::get<std::map<std::string, bool>>(*b.ignore_geofencing_)));

  // bool or struct: both given as struct
  EXPECT_EQ("http://localhost/e", c.get_elevators().feeds_.at("e").url_);
  EXPECT_EQ("srtm/", c.get_street_routing()->elevation_data_dir_);

  // writing and reading the config again gives the same config
  EXPECT_EQ(c, config::read((std::stringstream{} << c).str()));
}

// A UTF-8 byte order mark at the start of the file (written by some Windows
// editors) is not part of the first option: osm has to be set.
TEST(motis, config_byte_order_mark) {
  EXPECT_EQ("europe-latest.osm.pbf",
            config::read("\xEF\xBB\xBFosm: europe-latest.osm.pbf\n"s).osm_);
}

// The whole config in flow style, two datasets: the given classes replace the
// default classes of dataset a, dataset b (after the nested maps) is read, too.
TEST(motis, config_flow_style) {
  auto const c = config::read(
      R"({timetable: {datasets: {a: {path: a.zip, clasz_reservation_not_required: {COACH: true}}, b: {path: b.zip}}}})"s);
  auto const& datasets = c.timetable_->datasets_;
  ASSERT_EQ(2U, datasets.size());
  EXPECT_EQ((std::map<std::string, bool>{{"COACH", true}}),
            datasets.at("a").clasz_reservation_not_required_);
  EXPECT_EQ("b.zip", datasets.at("b").path_);
}

// Unknown options are ignored, values of the wrong type are an error.
TEST(motis, config_invalid) {
  EXPECT_NO_THROW(config::read(R"(
osm: europe-latest.osm.pbf
unknown_option: 1
)"s));
  EXPECT_ANY_THROW(config::read(R"(
timetable:
  num_days: abc
)"s));
}

// Number of states per feature, default (not set): one per thread. Rejected: no
// state at all and states for a feature that is not enabled.
TEST(motis, config_states) {
  auto const get = [](std::string const& features, std::string const& states) {
    return config::read("osm: europe-latest.osm.pbf\n" + features +
                        "states:\n" + states)
        .get_states();
  };

  EXPECT_EQ(config::states{}, config::read("geocoding: true\n"s).get_states());

  EXPECT_EQ(6U, get("geocoding: true\n", "  geocoding: 6\n").geocoding_);
  EXPECT_ANY_THROW(get("geocoding: true\n", "  geocoding: 0\n"));
  EXPECT_ANY_THROW(get("geocoding: false\n", "  geocoding: 6\n"));
  EXPECT_ANY_THROW(get("reverse_geocoding: true\n", "  geocoding: 6\n"));

  // No timetable: no raptor states
  EXPECT_ANY_THROW(get("", "  raptor: 6\n"));
  EXPECT_ANY_THROW(get("", "  raptor_mc: 1\n"));
  EXPECT_ANY_THROW(get("", "  raptor_via: 1\n"));
  EXPECT_ANY_THROW(get("", "  gpus: [{raptor: 1, raptor_mc: 1}]\n"));
}

// Number of raptor states and how many of them can run multi-criteria / via
// queries. Defaults: one state per thread, all of them can run everything.
// Explicit values win. More multi-criteria or via states than states in total
// (or none at all) are rejected.
TEST(motis, config_raptor_states) {
  auto const get = [](unsigned const n_threads, std::string const& states) {
    return config::read("server:\n  n_threads: " + std::to_string(n_threads) +
                        "\ntimetable:\n  datasets: {nl: {path: nl.zip}}\n" +
                        states)
        .get_raptor_states();
  };

  EXPECT_EQ((config::raptor_states{.total_ = 24U, .mc_ = 24U, .via_ = 24U}),
            get(24U, ""));
  EXPECT_EQ((config::raptor_states{.total_ = 6U, .mc_ = 6U, .via_ = 6U}),
            get(8U, "states: {raptor: 6}\n"));
  EXPECT_EQ((config::raptor_states{.total_ = 18U, .mc_ = 4U, .via_ = 2U}),
            get(24U, "states: {raptor: 18, raptor_mc: 4, raptor_via: 2}\n"));

  EXPECT_ANY_THROW(get(8U, "states: {raptor: 0}\n"));
  EXPECT_ANY_THROW(get(8U, "states: {raptor: 2, raptor_mc: 3}\n"));
  EXPECT_ANY_THROW(get(8U, "states: {raptor: 2, raptor_mc: 0}\n"));
  EXPECT_ANY_THROW(get(8U, "states: {raptor: 2, raptor_via: 3}\n"));
  EXPECT_ANY_THROW(get(8U, "states: {raptor: 2, raptor_via: 0}\n"));
}

// Number of raptor states per GPU and how many of them can run multi-criteria
// queries. Defaults: one GPU with four states, all of them multi-criteria.
// None of them can run via queries. Bi-criteria states only (raptor_mc: 0) are
// fine: multi-criteria queries run on the CPU then.
TEST(motis, config_gpu_raptor_states) {
  auto const get = [](std::string const& gpus) {
    return config::read("timetable:\n  datasets: {nl: {path: nl.zip}}\n" + gpus)
        .get_gpus();
  };
  using gpus = std::vector<config::raptor_states>;

  EXPECT_EQ((gpus{{.total_ = 4U, .mc_ = 4U, .via_ = 0U}}), get(""));
  EXPECT_EQ((gpus{{.total_ = 2U, .mc_ = 2U, .via_ = 0U},
                  {.total_ = 8U, .mc_ = 1U, .via_ = 0U},
                  {.total_ = 4U, .mc_ = 0U, .via_ = 0U}}),
            get("states: {gpus: [{raptor: 2}, {raptor: 8, raptor_mc: 1}, "
                "{raptor_mc: 0}]}\n"));

  EXPECT_ANY_THROW(get("states: {gpus: []}\n"));
  EXPECT_ANY_THROW(get("states: {gpus: [{raptor: 0}]}\n"));
  EXPECT_ANY_THROW(get("states: {gpus: [{raptor: 2, raptor_mc: 3}]}\n"));
}

// Import and the command line tools do not search: no raptor states and no GPU,
// no matter how many threads there are. Without a GPU in the config, real-time
// data is not uploaded to one either, so they also work on machines without
// GPU.
TEST(motis, config_no_states) {
  auto const c = config{.server_ = config::server{.n_threads_ = 24U},
                        .states_ = config::no_states()};
  EXPECT_EQ((config::raptor_states{.total_ = 0U, .mc_ = 0U, .via_ = 0U}),
            c.get_raptor_states());
  EXPECT_EQ(0U, c.get_states().geocoding_);
  EXPECT_TRUE(c.get_gpus().empty());
}
