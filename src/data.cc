#include "motis/data.h"

#include <algorithm>
#include <filesystem>
#include <future>
#include <iostream>
#include <new>
#include <tuple>

#include "cista/io.h"

#include "utl/get_or_create.h"
#include "utl/helpers/algorithm.h"
#include "utl/lookup.h"
#include "utl/read_file.h"
#include "utl/verify.h"

#include "adr/adr.h"
#include "adr/formatter.h"
#include "adr/guess_context.h"
#include "adr/reverse.h"
#include "adr/typeahead.h"

#include "osr/elevation_storage.h"
#include "osr/lookup.h"
#include "osr/platforms.h"
#include "osr/ways.h"

#include "nigiri/logging.h"
#include "nigiri/routing/raptor/raptor_state.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/shapes_storage.h"
#include "nigiri/timetable.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/raptor.h"
#endif

#include "motis/config.h"
#include "motis/constants.h"
#include "motis/elevators/update_elevators.h"
#include "motis/endpoints/initial.h"
#include "motis/flex/flex_areas.h"
#include "motis/hashes.h"
#include "motis/match_platforms.h"
#include "motis/metrics_registry.h"
#include "motis/odm/bounds.h"
#include "motis/railviz.h"
#include "motis/raptor_features.h"
#include "motis/resource_pool.h"
#include "motis/rt_update.h"
#include "motis/tag_lookup.h"
#include "motis/tiles_data.h"

namespace fs = std::filesystem;
namespace n = nigiri;

namespace motis {

rt::rt() = default;

rt::rt(ptr<nigiri::rt_timetable>&& rtt,
       ptr<elevators>&& e,
       ptr<railviz_rt_index>&& railviz)
    : rtt_{std::move(rtt)}, railviz_rt_{std::move(railviz)}, e_{std::move(e)} {}

rt::~rt() = default;

std::ostream& operator<<(std::ostream& out, data const& d) {
  return out << "\nt=" << d.t_.get() << "\nr=" << d.r_ << "\nw=" << d.w_
             << "\npl=" << d.pl_ << "\nl=" << d.l_ << "\ntt=" << d.tt_.get()
             << "\nelevator_nodes=" << d.elevator_nodes_
             << "\nmatches=" << d.matches_ << "\nrt=" << d.rt_ << "\n";
}

config without_states(config c) {
  c.states_ = {.geocoding_ = 0U,
               .raptor_ = 0U,
               .gpus_ = std::vector<config::states::gpu>{}};
  return c;
}

data::data(std::filesystem::path p)
    : path_{std::move(p)},
      config_{config::read(path_ / "config.yml")},
      metrics_{std::make_unique<metrics_registry>()} {}

data::data(std::filesystem::path p, config const& c)
    : path_{std::move(p)},
      config_{c},
      metrics_{std::make_unique<metrics_registry>()} {
  auto const verify_version = [&](bool cond, char const* name, auto&& ver) {
    if (!cond) {
      return;
    }
    auto const [key, expected_ver] = ver;
    auto const h = read_hashes(path_, name);
    auto const existing_ver = utl::lookup(h, key);

    utl::verify(existing_ver.has_value(),
                "{}: no existing version found [key={}], please re-run import; "
                "hashes: {}",
                name, key, to_str(h));
    utl::verify(*existing_ver == expected_ver,
                "{}: binary version mismatch [existing={} vs expected={}], "
                "please re-run import; hashes: {}",
                name, *existing_ver, expected_ver, to_str(h));
  };

  verify_version(c.timetable_.has_value(), "tt", n_version());
  verify_version(c.geocoding_ || c.reverse_geocoding_, "adr", adr_version());
  verify_version(c.use_street_routing(), "osr", osr_version());
  verify_version(c.use_street_routing() && c.timetable_, "tt",
                 matches_version());
  verify_version(c.tiles_.has_value(), "tiles", tiles_version());
  verify_version(c.osr_footpath_, "tt", osr_footpath_version());

  rt_ = std::make_shared<rt>();

  if (c.prima_.has_value()) {
    if (c.prima_->bounds_.has_value()) {
      odm_bounds_ = std::make_unique<odm::bounds>(*c.prima_->bounds_);
    }
    if (c.prima_->ride_sharing_bounds_.has_value()) {
      ride_sharing_bounds_ = std::make_unique<odm::ride_sharing_bounds>(
          *c.prima_->ride_sharing_bounds_);
    }
  }

  auto geocoder = std::async(std::launch::async, [&]() {
    f_ = std::make_unique<adr::formatter>();
    if (c.geocoding_) {
      load_geocoder();
    }
    if (c.reverse_geocoding_) {
      load_reverse_geocoder();
    }
  });

  auto tt = std::async(std::launch::async, [&]() {
    if (c.timetable_) {
      load_tt("tt.bin");
      init_rtt();
      if (c.timetable_->with_shapes_) {
        load_shapes();
      }
      if (c.timetable_->railviz_) {
        load_railviz();
      }
      for (auto const& [tag, d] : c.timetable_->datasets_) {
        if (d.rt_ && utl::any_of(*d.rt_, [](auto const& rt) {
              return rt.protocol_ ==
                         config::timetable::dataset::rt::protocol::auser ||
                     rt.protocol_ ==
                         config::timetable::dataset::rt::protocol::siri ||
                     rt.protocol_ ==
                         config::timetable::dataset::rt::protocol::siri_json;
            })) {
          load_auser_updater(tag, d);
        }
      }
    }
  });

  auto street_routing = std::async(std::launch::async, [&]() {
    if (c.use_street_routing()) {
      load_osr();
    }
  });

  auto fa = std::async(std::launch::async, [&]() {
    if (c.timetable_ && c.use_street_routing()) {
      street_routing.wait();
      tt.wait();

      load_flex_areas();
    }
  });

  auto matches = std::async(std::launch::async, [&]() {
    if (c.use_street_routing() && c.timetable_) {
      load_matches();
      load_way_matches();
    }
  });

  auto elevators = std::async(std::launch::async, [&]() {
    if (c.has_elevators()) {
      street_routing.wait();

      auto osm_mappings = std::vector<std::string>{};
      auto init_bodies = std::vector<std::string>{};
      for (auto const& [name, feed] : c.get_elevators().feeds_) {
        if (feed.osm_mapping_.has_value()) {
          osm_mappings.emplace_back(read_inline_or_file(*feed.osm_mapping_));
        }
        if (feed.init_.has_value()) {
          init_bodies.emplace_back(read_inline_or_file(*feed.init_));
        }
      }

      elevator_id_to_nodes_ = std::make_unique<elevator_id_to_nodes_t>(
          get_elevator_id_to_nodes(*w_, *elevator_nodes_, osm_mappings));
      rt_->e_ = std::make_unique<motis::elevators>(
          *w_, elevator_id_to_nodes_.get(), *elevator_nodes_,
          vector_map<elevator_idx_t, elevator>{});

      if (!init_bodies.empty()) {
        tt.wait();
        matches.wait();
        auto new_rtt = std::make_unique<n::rt_timetable>(
            n::rt::create_rt_timetable(*tt_, rt_->rtt_->base_day_));
        rt_->e_ = update_elevators(c, *this, init_bodies, *new_rtt);
        metrics_->gpu_rt_timetable_.Set(
            finalize_rtt(config_, *tt_, *new_rtt) ? 1.0 : 0.0);
        rt_->rtt_ = std::move(new_rtt);
      }
    }
  });

  auto tiles = std::async(std::launch::async, [&]() {
    if (c.tiles_) {
      load_tiles();
    }
  });

  auto const throw_if_failed = [](char const* context, auto& future) {
    try {
      future.get();
    } catch (std::exception const& e) {
      throw utl::fail(
          "loading {} failed (if this happens after a fresh import, please "
          "file a bug report): {}",
          context, e.what());
    }
  };

  geocoder.wait();
  tt.wait();
  fa.wait();
  street_routing.wait();
  matches.wait();
  elevators.wait();
  tiles.wait();

  throw_if_failed("geocoder", geocoder);
  throw_if_failed("tt", tt);
  throw_if_failed("street_routing", street_routing);
  throw_if_failed("matches", matches);
  throw_if_failed("elevators", elevators);
  throw_if_failed("tiles", tiles);

  utl_verify(
      shapes_ == nullptr || tt_ == nullptr ||
          (tt_->n_routes() == shapes_->route_bboxes_.size() &&
           tt_->n_routes() == shapes_->route_segment_bboxes_.size()),
      "mismatch: n_routes={}, n_route_bboxes={}, n_route_segment_bboxes={}",
      tt_->n_routes(), shapes_->route_bboxes_.size(),
      shapes_->route_segment_bboxes_.size());
  // osr_footpath adds virtual locations after matching: never looked up, nigiri
  // hands out their base locations
  if (matches_ != nullptr && tt_ != nullptr) {
    auto const n = static_cast<std::uint32_t>(matches_->size());
    utl_verify(n == tt_->n_locations() ||
                   (tt_->locations_.is_virt(n::location_idx_t{n}) &&
                    !tt_->locations_.is_virt(n::location_idx_t{n - 1U})),
               "mismatch: n_matches={}, n_locations={}", n, tt_->n_locations());
  }

  if (t_) {
    auto const n = c.get_states().geocoding_.value_or(c.n_threads());
    for (auto i = 0U; i != n; ++i) {
      guess_contexts_.add().resize(*t_);
    }
  }
  if (tt_) {
    for (auto const features : get_raptor_features(c.get_raptor_states())) {
      init_raptor_state(*tt_, features, raptor_pools_.cpu_.add(features));
    }
#if defined(NIGIRI_CUDA)
    load_gpu_states();
#endif
  }
}

data::data(std::filesystem::path p, config const& c, no_states)
    : data{std::move(p), without_states(c)} {}

data::~data() = default;

void data::load_osr() {
  auto const osr_path = path_ / "osr";
  w_ = std::make_unique<osr::ways>(osr_path, cista::mmap::protection::READ);
  l_ = std::make_unique<osr::lookup>(*w_, osr_path,
                                     cista::mmap::protection::READ);
  if (config_.get_street_routing()->elevation_data_dir_.has_value()) {
    elevations_ = osr::elevation_storage::try_open(osr_path);
  }
  elevator_nodes_ =
      std::make_unique<hash_set<osr::node_idx_t>>(get_elevator_nodes(*w_));
  pl_ =
      std::make_unique<osr::platforms>(osr_path, cista::mmap::protection::READ);
  pl_->build_rtree(*w_);
}

void data::load_tt(fs::path const& p) {
  tags_ = tag_lookup::read(path_ / "tags.bin");
  tt_ = n::timetable::read(path_ / p);
  tt_->resolve();
}

void data::load_flex_areas() {
  utl::verify(tt_ && w_ && l_, "flex areas requires tt={}, w={}, l={}",
              tt_ != nullptr, w_ != nullptr, l_ != nullptr);
  flex_areas_ = std::make_unique<flex::flex_areas>(*tt_, *w_, *l_);
}

void data::init_initial(std::string_view motis_version) {
  initial_response_ = ep::get_initial_response(*this, motis_version);
}

void data::init_rtt(date::sys_days const d) {
  rt_->rtt_ =
      std::make_unique<n::rt_timetable>(n::rt::create_rt_timetable(*tt_, d));
  metrics_->gpu_rt_timetable_.Set(
      finalize_rtt(config_, *tt_, *rt_->rtt_) ? 1.0 : 0.0);
}

#if defined(NIGIRI_CUDA)
void data::load_gpu_states() {
  struct state {
    unsigned features_, idx_;
    ptr<n::routing::gpu::gpu_raptor_state> state_;
  };

  auto states = std::vector<state>{};
  auto const gpus = config_.get_gpus();
  for (auto i = 0U; i != gpus.size(); ++i) {
    auto const device = static_cast<int>(i);
    auto& gtt = raptor_pools_.gpu_timetables_.emplace_back();
    auto n_states = 0U;
    try {
      gtt = std::make_unique<n::routing::gpu::gpu_timetable>(
          *tt_, device, get_gpu_limits(config_.get_limits()));
      while (n_states != gpus[i].total_) {
        auto const is_mc = n_states < gpus[i].mc_;
        auto s =
            std::make_unique<n::routing::gpu::gpu_raptor_state>(*gtt, is_mc);
        if (n::routing::gpu::get_free_memory(device) <
            kGpuRtReserve + (n_states + 1U) * kGpuQueryReserve) {
          break;
        }
        states.push_back({.features_ = is_mc ? kRaptorMc : 0U,
                          .idx_ = n_states++,
                          .state_ = std::move(s)});
      }
    } catch (std::bad_alloc const& e) {
      n::log(n::log_lvl::info, "motis.gpu", "GPU {}: {}", device, e.what());
    }

    if (n_states == 0U) {
      gtt = nullptr;
    }
    n::log(n_states == 0U ? n::log_lvl::error : n::log_lvl::info, "motis.gpu",
           "GPU {}: {} of {} states fit ({} multi-criteria), {} MB free, {} MB "
           "reserved{}",
           device, n_states, gpus[i].total_, std::min(gpus[i].mc_, n_states),
           n::routing::gpu::get_free_memory(device) >> 20U,
           (kGpuRtReserve + n_states * kGpuQueryReserve) >> 20U,
           n_states == 0U ? ", not used for routing" : "");
  }

  utl::sort(states, [](state const& a, state const& b) {
    return std::tie(a.features_, a.idx_) < std::tie(b.features_, b.idx_);
  });
  for (auto& s : states) {
    raptor_pools_.gpu_.add(s.features_) = std::move(s.state_);
  }
}
#endif

void data::load_shapes() {
  shapes_ = {};
  shapes_ = std::make_unique<nigiri::shapes_storage>(
      nigiri::shapes_storage{path_, cista::mmap::protection::READ});
}

void data::load_railviz() {
  railviz_static_ = std::make_unique<railviz_static_index>(*tt_, shapes_.get());
  rt_->railviz_rt_ = std::make_unique<railviz_rt_index>(*tt_, *rt_->rtt_);
}

void data::load_geocoder() {
  t_ = adr::read(path_ / "adr" /
                 (config_.timetable_.has_value() ? "t_ext.bin" : "t.bin"));

  if (config_.timetable_.has_value()) {
    adr_ext_ = cista::read<adr_ext>(path_ / "adr" / "location_extra_place.bin");
    tz_ = std::make_unique<
        vector_map<adr_extra_place_idx_t, date::time_zone const*>>();
    auto cache = hash_map<std::string, date::time_zone const*>{};
    for (auto const [type, areas] :
         utl::zip(t_->place_type_, t_->place_areas_)) {
      if (type != adr::amenity_category::kExtra) {
        continue;
      }

      auto const tz = t_->get_tz(areas);
      if (tz == adr::timezone_idx_t::invalid()) {
        tz_->push_back(nullptr);
      } else {
        auto const tz_name = t_->timezone_names_[tz].view();
        tz_->push_back(
            utl::get_or_create(cache, tz_name, [&]() -> date::time_zone const* {
              try {
                return date::locate_zone(tz_name);
              } catch (...) {
                return nullptr;
              }
            }));
      }
    }
  }
}

void data::load_reverse_geocoder() {
  r_ = std::make_unique<adr::reverse>(path_ / "adr",
                                      cista::mmap::protection::READ);
}

void data::load_matches() {
  matches_ = cista::read<platform_matches_t>(path_ / "matches.bin");
}

void data::load_way_matches() {
  if (config_.timetable_.value().preprocess_max_matching_distance_ > 0.0) {
    way_matches_ = {};
    way_matches_ = std::make_unique<way_matches_storage>(way_matches_storage{
        path_, cista::mmap::protection::READ,
        config_.timetable_.value().preprocess_max_matching_distance_});
  }
}

void data::load_tiles() {
  auto const db_size = config_.tiles_.value().db_size_;
  tiles_ = std::make_unique<tiles_data>(
      (path_ / "tiles" / "tiles.mdb").generic_string(), db_size);
}

void data::load_auser_updater(std::string_view tag,
                              config::timetable::dataset const& d) {
  if (!auser_) {
    auser_ = std::make_unique<std::map<std::string, auser>>();
  }

  auto const convert = [](config::timetable::dataset::rt::protocol const p) {
    switch (p) {
      case config::timetable::dataset::rt::protocol::auser:
        return n::rt::vdv_aus::updater::xml_format::kVdv;
      case config::timetable::dataset::rt::protocol::siri:
        return n::rt::vdv_aus::updater::xml_format::kSiri;
      case config::timetable::dataset::rt::protocol::siri_json:
        return n::rt::vdv_aus::updater::xml_format::kSiriJson;
      case config::timetable::dataset::rt::protocol::gtfsrt: std::unreachable();
    }
    std::unreachable();
  };

  for (auto const& rt : *d.rt_) {
    if (rt.protocol_ == config::timetable::dataset::rt::protocol::gtfsrt) {
      continue;
    }
    auser_->try_emplace(rt.url_, *tt_, tags_->get_src(tag),
                        convert(rt.protocol_));
  }
}

}  // namespace motis
