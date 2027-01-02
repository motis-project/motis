#pragma once

#include <filesystem>
#include <functional>
#include <iosfwd>
#include <map>
#include <optional>
#include <set>
#include <thread>
#include <variant>
#include <vector>

#include "cista/hashing.h"

#include "utl/verify.h"

namespace motis {

using headers_t = std::map<std::string, std::string>;

struct config {
  friend std::ostream& operator<<(std::ostream&, config const&);
  static config read_simple(std::vector<std::string> const& args);
  static config read(std::filesystem::path const&);
  static config read(std::string const&);

  void verify() const;
  void verify_input_files_exist() const;

  bool requires_rt_timetable_updates() const;
  bool shapes_debug_api_enabled() const;
  bool has_gbfs_feeds() const;
  bool has_prima() const;
  bool has_elevators() const;
  bool has_rt_feeds() const;
  bool use_street_routing() const;

  bool operator==(config const&) const = default;

  struct server {
    bool operator==(server const&) const = default;
    std::string host_{"0.0.0.0"};
    std::string port_{"8080"};
    std::string web_folder_{"ui"};
    unsigned n_threads_{0U};
    std::optional<std::string> data_attribution_link_{};
    std::optional<std::vector<std::string>> lbs_{};
    bool when_unhealthy_return_error_{false};
  };
  std::optional<server> server_{};

  std::optional<std::string> user_agent_{};

  std::optional<std::string> osm_{};

  struct tiles {
    bool operator==(tiles const&) const = default;
    std::string profile_;
    std::optional<std::string> coastline_{};
    std::size_t db_size_{sizeof(void*) >= 8
                             ? 256ULL * 1024ULL * 1024ULL * 1024ULL
                             : 256U * 1024U * 1024U};
    std::size_t flush_threshold_{100'000};
  };
  std::optional<tiles> tiles_{};

  struct timetable {
    struct dataset {
      struct rt {
        bool operator==(rt const&) const = default;
        cista::hash_t hash() const noexcept {
          return cista::build_hash(url_, headers_);
        }
        std::string url_;
        std::optional<headers_t> headers_{};

        enum struct protocol { gtfsrt, auser, siri, siri_json };
        protocol protocol_{protocol::gtfsrt};
      };

      bool operator==(dataset const&) const = default;

      std::string path_;
      std::optional<std::string> script_{};
      bool extend_calendar_{false};
      bool default_bikes_allowed_{false};
      bool default_cars_allowed_{false};
      bool default_reservation_not_required_{true};
      std::optional<std::map<std::string, bool>> clasz_bikes_allowed_{};
      std::optional<std::map<std::string, bool>> clasz_cars_allowed_{};
      std::optional<std::map<std::string, bool>>
          clasz_reservation_not_required_{{{"AIR", false},
                                           {"COACH", false},
                                           {"NIGHT", false},
                                           {"RIDESHARING", false},
                                           {"ODM", false}}};
      std::optional<std::vector<rt>> rt_{};
      std::optional<std::string> default_timezone_{};
    };

    struct shapes_debug {
      bool operator==(shapes_debug const&) const = default;
      std::string path_;
      std::optional<std::vector<std::string>> trips_{};
      std::optional<std::vector<std::string>> route_ids_{};
      std::optional<std::vector<unsigned>> route_indices_{};
      bool all_{false};
      bool all_with_beelines_{false};
      unsigned slow_{0U};
    };

    struct route_shapes {
      enum class mode { all, missing };

      bool operator==(route_shapes const&) const = default;
      mode mode_{mode::all};
      bool cache_reuse_old_osm_data_{false};
      std::size_t cache_db_size_{sizeof(void*) >= 8
                                     ? 256ULL * 1024ULL * 1024ULL * 1024ULL
                                     : 256U * 1024U * 1024U};
      std::optional<std::map<std::string, bool>> clasz_{};
      unsigned max_stops_{0U};
      unsigned n_threads_{0U};
      bool debug_api_{false};
      std::optional<shapes_debug> debug_{};
    };

    bool operator==(timetable const&) const = default;

    std::string first_day_{"TODAY"};
    std::uint16_t num_days_{365U};
    bool railviz_{true};
    bool with_shapes_{true};
    bool adjust_footpaths_{true};
    bool merge_dupes_intra_src_{false};
    bool merge_dupes_inter_src_{false};
    unsigned link_stop_distance_{100U};
    unsigned update_interval_{60};
    unsigned http_timeout_{30};
    bool canned_rt_{false};
    bool incremental_rt_update_{false};
    unsigned rt_max_stale_age_{600};
    bool extend_missing_footpaths_{false};
    std::uint16_t max_footpath_length_{15};
    std::uint16_t default_transfer_time_{2};
    double max_matching_distance_{25.0};
    double preprocess_max_matching_distance_{250.0};
    std::optional<std::string> default_timezone_{};
    std::map<std::string, dataset> datasets_{};
    std::optional<std::string> assistance_times_{};
    std::optional<route_shapes> route_shapes_{};
  };
  timetable const& get_timetable() const;
  std::optional<timetable> timetable_{};

  struct gbfs {
    bool operator==(gbfs const&) const = default;

    struct ttl {
      bool operator==(ttl const&) const = default;

      std::optional<std::map<std::string, unsigned>> default_{};
      std::optional<std::map<std::string, unsigned>> overwrite_{};
    };

    struct restrictions {
      bool operator==(restrictions const&) const = default;
      bool ride_start_allowed_{true};
      bool ride_end_allowed_{true};
      bool ride_through_allowed_{true};
      std::optional<bool> station_parking_{};
      std::optional<std::string> return_constraint_{};
    };

    struct oauth_settings {
      enum struct auth_method { client_secret_basic, client_secret_post };

      bool operator==(oauth_settings const&) const = default;
      std::string token_url_;
      std::string client_id_;
      std::string client_secret_;
      auth_method auth_method_{auth_method::client_secret_basic};
      std::optional<headers_t> headers_{};
      std::optional<unsigned> expires_in_;
    };

    struct feed {
      bool operator==(feed const&) const = default;
      std::string url_;
      std::optional<headers_t> headers_{};
      std::optional<oauth_settings> oauth_{};
      std::optional<
          std::variant<std::string, std::map<std::string, std::string>>>
          group_{};
      std::optional<
          std::variant<std::string, std::map<std::string, std::string>>>
          name_{};
      std::optional<
          std::variant<std::string, std::map<std::string, std::string>>>
          color_{};
      std::optional<std::variant<bool, std::map<std::string, bool>>>
          ignore_geofencing_{};
      std::optional<ttl> ttl_{};
    };

    struct group {
      bool operator==(group const&) const = default;
      std::optional<std::string> name_{};
      std::optional<std::string> color_{};
      std::optional<std::string> url_{};
    };

    std::map<std::string, feed> feeds_{};
    std::map<std::string, group> groups_{};
    std::map<std::string, restrictions> default_restrictions_{};
    bool canned_gbfs_{false};
    unsigned update_interval_{60};
    unsigned http_timeout_{30};
    unsigned cache_size_{50};
    unsigned max_stale_age_{86400};
    std::optional<std::string> proxy_{};
    std::optional<bool> use_connect_{false};
    std::optional<ttl> ttl_{};
  };
  std::optional<gbfs> gbfs_{};

  struct prima {
    bool operator==(prima const&) const = default;
    std::string url_{};
    std::optional<std::string> bounds_{};
    std::optional<std::string> ride_sharing_bounds_{};
  };
  std::optional<prima> prima_{};

  struct elevators {
    struct feed {
      bool operator==(feed const&) const = default;
      std::optional<std::string> url_{};
      std::optional<std::string> init_{};
      std::optional<std::string> osm_mapping_{};
      unsigned http_timeout_{10};
      unsigned max_stale_age_{3600};
      std::optional<headers_t> headers_{};
    };

    bool operator==(elevators const&) const = default;
    std::map<std::string, feed> feeds_{};
  };

  unsigned n_threads() const;

  elevators const& get_elevators() const;

  std::variant<bool, elevators> elevators_{false};

  struct street_routing {
    bool operator==(street_routing const&) const = default;
    std::optional<std::string> elevation_data_dir_;
  };

  std::optional<street_routing> get_street_routing() const;

  std::variant<bool, street_routing> street_routing_{false};

  struct limits {
    bool operator==(limits const&) const = default;
    unsigned geocode_max_suggestions_{512U};
    std::optional<unsigned> gpu_mc_bag_pool_blocks_{};
    std::optional<unsigned> gpu_mc_breadcrumbs_{};
    std::optional<unsigned> gpu_rt_locations_{};
    std::optional<unsigned> gpu_rt_transports_{};
    unsigned gpu_timeout_ms_{2'000U};
    unsigned gtfsrt_expose_max_trip_updates_{100U};
    unsigned levels_max_box_diagonal_meters_{20000U};
    unsigned map_max_results_{20000U};
    double max_max_matching_distance_{250.0};
    unsigned onetoall_max_results_{65535U};
    unsigned onetoall_max_travel_minutes_{90U};
    unsigned onetomany_max_many_{128U};
    unsigned plan_max_leg_alternatives_{10U};
    unsigned plan_max_radius_meters_{200000U};
    unsigned plan_max_results_{256U};
    unsigned plan_max_search_window_minutes_{5760U};
    unsigned reverse_geocode_max_results_{512U};
    unsigned routing_max_timeout_seconds_{90U};
    unsigned stop_max_radius_meters_{10000U};
    unsigned stops_max_results_{8192U};
    unsigned stoptimes_max_results_{1024U};
    unsigned street_routing_max_direct_seconds_{21600U};
    unsigned street_routing_max_prepost_transit_seconds_{3600U};
  };
  limits get_limits() const { return limits_.value_or(limits{}); }
  std::optional<limits> limits_{};

  struct states {
    struct gpu {
      bool operator==(gpu const&) const = default;
      unsigned raptor_{4U};
      std::optional<unsigned> raptor_mc_{};
    };
    bool operator==(states const&) const = default;
    std::optional<unsigned> geocoding_{};
    std::optional<unsigned> raptor_{};
    std::optional<unsigned> raptor_mc_{};
    std::optional<unsigned> raptor_via_{};
    std::optional<std::vector<gpu>> gpus_{};
  };
  static states no_states() {
    return {
        .geocoding_ = 0U, .raptor_ = 0U, .gpus_ = std::vector<states::gpu>{}};
  }
  states get_states() const { return states_.value_or(states{}); }
  std::optional<states> states_{};

  struct raptor_states {
    bool operator==(raptor_states const&) const = default;
    unsigned total_{1U};
    unsigned mc_{1U};
    unsigned via_{1U};
  };
  raptor_states get_raptor_states() const;

  std::vector<raptor_states> get_gpus() const;

  struct logging {
    bool operator==(logging const&) const = default;
    std::optional<std::string> log_level_{};
  };
  std::optional<logging> logging_{};

  bool osr_footpath_{false};
  bool geocoding_{false};
  bool reverse_geocoding_{false};
};

}  // namespace motis
