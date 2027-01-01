#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "cista/memory_holder.h"

#include "date/date.h"

#include "nigiri/rt/vdv_aus.h"
#include "nigiri/types.h"

#include "osr/types.h"

#include "motis-api/motis-api.h"
#include "motis/adr_extend_tt.h"
#include "motis/config.h"
#include "motis/elevators/elevators.h"
#include "motis/fwd.h"
#include "motis/gbfs/data.h"
#include "motis/match_platforms.h"
#include "motis/resource_pool.h"
#include "motis/rt/auser.h"
#include "motis/types.h"

namespace motis {

struct elevators;

template <typename T>
using ptr = std::unique_ptr<T>;

struct rt {
  rt();
  rt(ptr<nigiri::rt_timetable>&&, ptr<elevators>&&, ptr<railviz_rt_index>&&);
  ~rt();
  ptr<nigiri::rt_timetable> rtt_;
  ptr<railviz_rt_index> railviz_rt_;
  ptr<elevators> e_;
};

struct data {
  data(std::filesystem::path);
  data(std::filesystem::path, config const&);
  ~data();

  data(data const&) = delete;
  data& operator=(data const&) = delete;

  friend std::ostream& operator<<(std::ostream&, data const&);

  void load_osr();
  void load_tt(std::filesystem::path const&);
  void load_flex_areas();
  void load_shapes();
  void load_railviz();
  void load_geocoder();
  void load_matches();
  void load_way_matches();
  void load_reverse_geocoder();
  void load_tiles();
  void load_auser_updater(std::string_view, config::timetable::dataset const&);

  void init_initial(std::string_view motis_version);
  void init_rtt(date::sys_days = std::chrono::time_point_cast<date::days>(
                    std::chrono::system_clock::now()));

  auto cista_members() {
    // !!! Remember to add all new members !!!
    return std::tie(config_, initial_response_, t_, adr_ext_, f_, tz_, r_, w_,
                    pl_, l_, elevations_, tt_, tags_, elevator_nodes_,
                    elevator_id_to_nodes_, shapes_, railviz_static_, matches_,
                    way_matches_, rt_, gbfs_, odm_bounds_, ride_sharing_bounds_,
                    flex_areas_, metrics_, auser_, guess_contexts_,
                    raptor_states_, blocked_
#if defined(NIGIRI_CUDA)
                    ,
                    gpu_timetables_, gpu_raptor_states_
#endif
    );
  }

  std::filesystem::path path_;
  config config_;

  api::initial_response initial_response_;
  cista::wrapped<adr::typeahead> t_;
  cista::wrapped<adr_ext> adr_ext_;
  ptr<adr::formatter> f_;
  ptr<vector_map<adr_extra_place_idx_t, date::time_zone const*>> tz_;
  ptr<adr::reverse> r_;
  ptr<osr::ways> w_;
  ptr<osr::platforms> pl_;
  ptr<osr::lookup> l_;
  ptr<osr::elevation_storage> elevations_;
  cista::wrapped<nigiri::timetable> tt_;
  cista::wrapped<tag_lookup> tags_;
  ptr<hash_set<osr::node_idx_t>> elevator_nodes_;
  ptr<elevator_id_to_nodes_t> elevator_id_to_nodes_;
  ptr<nigiri::shapes_storage> shapes_;
  ptr<railviz_static_index> railviz_static_;
  cista::wrapped<vector_map<nigiri::location_idx_t, osr::platform_idx_t>>
      matches_;
  ptr<way_matches_storage> way_matches_;
  ptr<tiles_data> tiles_;
  std::shared_ptr<rt> rt_{std::make_shared<rt>()};
  std::shared_ptr<gbfs::gbfs_data> gbfs_{};
  ptr<odm::bounds> odm_bounds_;
  ptr<odm::ride_sharing_bounds> ride_sharing_bounds_;
  ptr<flex::flex_areas> flex_areas_;
  ptr<metrics_registry> metrics_;
  ptr<std::map<std::string, auser>> auser_;
  resource_pool<adr::guess_context> guess_contexts_;
  resource_pool<nigiri::routing::raptor_state> raptor_states_;
  resource_pool<osr::bitvec<osr::node_idx_t>> blocked_;
#if defined(NIGIRI_CUDA)
  std::vector<ptr<nigiri::routing::gpu::gpu_timetable>> gpu_timetables_;
  resource_pool<ptr<nigiri::routing::gpu::gpu_raptor_state>> gpu_raptor_states_;
#endif
};

}  // namespace motis
