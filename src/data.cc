#include "motis/data.h"

#include <algorithm>
#include <filesystem>
#include <future>
#include <iostream>

#include "cista/io.h"

#include "utl/enumerate.h"
#include "utl/get_or_create.h"
#include "utl/helpers/algorithm.h"
#include "utl/lookup.h"
#include "utl/read_file.h"
#include "utl/verify.h"

#include "adr/adr.h"
#include "adr/cache.h"
#include "adr/formatter.h"
#include "adr/reverse.h"
#include "adr/typeahead.h"

#include "osr/elevation_storage.h"
#include "osr/lookup.h"
#include "osr/platforms.h"
#include "osr/ways.h"

#include "nigiri/logging.h"
#include "nigiri/routing/tb/tb_data.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/shapes_storage.h"
#include "nigiri/timetable.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/mcraptor.h"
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
#include "motis/point_rtree.h"
#include "motis/railviz.h"
#include "motis/rt_update.h"
#include "motis/tag_lookup.h"
#include "motis/tiles_data.h"
#include "motis/tt_location_rtree.h"

namespace fs = std::filesystem;
namespace n = nigiri;

namespace motis {

#if defined(NIGIRI_CUDA)
gpu_search_pool::lease::lease(gpu_search_pool& p,
                              n::routing::gpu::gpu_raptor_state& s)
    : pool_{p}, state_{s} {}

gpu_search_pool::lease::~lease() {
  {
    auto const l = std::scoped_lock{pool_.mutex_};
    pool_.free_.push_back(&state_);
  }
  pool_.cv_.notify_all();
}

gpu_search_pool::gpu_search_pool(n::timetable const& tt,
                                 std::vector<config::server::gpu> const& gpus) {
  for (auto const [d, g] : utl::enumerate(gpus)) {
    auto const device = static_cast<int>(d);
    auto const& gtt = *gtts_.emplace_back(
        std::make_unique<n::routing::gpu::gpu_timetable>(tt, device));
    auto const first = states_.size();
    auto const n = g.states_;
    // the plain slots first: they get the memory if the device runs out
    auto const add = [&](bool const mc) {
      if (mc) {
        states_.push_back(std::make_unique<n::routing::gpu::gpu_raptor_state>(
            gtt, n::routing::gpu::gpu_mcraptor_limits{}));
      } else {
        states_.push_back(
            std::make_unique<n::routing::gpu::gpu_raptor_state>(gtt));
      }
    };
    for (auto i = 0U; i != n; ++i) {
      auto const mc = i >= n - std::min(n, g.mc_states_);
      try {
        add(mc);
      } catch (std::exception const& e) {
        if (mc) {
          n::log(n::log_lvl::error, "motis.gpu",
                 "gpu {} state {}: no BM-RAPTOR state ({}), pong/raptor only",
                 device, i, e.what());
          try {
            add(false);
            continue;
          } catch (std::exception const&) {
          }
        }
        if (states_.size() == first) {
          throw;
        }
        n::log(n::log_lvl::error, "motis.gpu",
               "gpu {}: only {}/{} states allocated: {}", device,
               states_.size() - first, n, e.what());
        break;
      }
    }
  }
  for (auto const& s : states_) {
    free_.push_back(s.get());
  }
}

gpu_search_pool::~gpu_search_pool() = default;

gpu_search_pool::lease gpu_search_pool::acquire(bool const mc) {
  auto l = std::unique_lock{mutex_};
  auto it = end(free_);
  cv_.wait(l, [&]() {
    it = utl::find_if(free_, [&](n::routing::gpu::gpu_raptor_state const* s) {
      return s->has_mc() == mc;
    });
    if (it == end(free_) && !mc && !free_.empty()) {
      it = std::prev(end(free_));
    }
    return it != end(free_);
  });
  auto& s = **it;
  free_.erase(it);
  return {*this, s};
}

bool gpu_search_pool::has_mc() const {
  return utl::any_of(states_, [](auto const& s) { return s->has_mc(); });
}
#endif

rt::rt() = default;

rt::rt(ptr<nigiri::rt_timetable>&& rtt,
       ptr<elevators>&& e,
       ptr<railviz_rt_index>&& railviz)
    : rtt_{std::move(rtt)}, railviz_rt_{std::move(railviz)}, e_{std::move(e)} {}

rt::~rt() = default;

std::ostream& operator<<(std::ostream& out, data const& d) {
  return out << "\nt=" << d.t_.get() << "\nr=" << d.r_ << "\ntc=" << d.tc_
             << "\nw=" << d.w_ << "\npl=" << d.pl_ << "\nl=" << d.l_
             << "\ntt=" << d.tt_.get()
             << "\nlocation_rtee=" << d.location_rtree_
             << "\nelevator_nodes=" << d.elevator_nodes_
             << "\nmatches=" << d.matches_ << "\nrt=" << d.rt_ << "\n";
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
      if (c.timetable_->with_shapes_) {
        load_shapes();
      }
      if (c.timetable_->railviz_) {
        load_railviz();
      }
      if (c.timetable_->tb_) {
        load_tbd();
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

      elevator_osm_mapping_ =
          utl::visit(
              config_.elevators_,
              [](std::optional<config::elevators> const& x) { return x; })
              .and_then([](auto const& x) { return x.osm_mapping_; })
              .transform([](std::string const& x) {
                return std::make_unique<elevator_id_osm_mapping_t>(
                    x.starts_with("dhid,diid,osm_kind,osm_id")
                        ? parse_elevator_id_osm_mapping(std::string_view{x})
                        : parse_elevator_id_osm_mapping(fs::path{x}));
              })
              .value_or(nullptr);
      rt_->e_ = std::make_unique<motis::elevators>(
          *w_, elevator_osm_mapping_.get(), *elevator_nodes_,
          vector_map<elevator_idx_t, elevator>{});

      if (c.get_elevators()->init_) {
        tt.wait();
        auto new_rtt = std::make_unique<n::rt_timetable>(
            n::rt::create_rt_timetable(*tt_, rt_->rtt_->base_day_));
        rt_->e_ = update_elevators(
            c, *this,
            c.get_elevators()->init_->starts_with("\n")
                ? std::string_view{*c.get_elevators()->init_}
                : cista::mmap{c.get_elevators()->init_->c_str(),
                              cista::mmap::protection::READ}
                      .view(),
            *new_rtt);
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

#if defined(NIGIRI_CUDA)
  if (c.timetable_) {
    gpu_pool_ = std::make_unique<gpu_search_pool>(*tt_, c.get_gpus());
  }
#endif
}

data::~data() = default;
data::data(data&&) = default;
data& data::operator=(data&&) = default;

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
  location_rtree_ = std::make_unique<point_rtree<n::location_idx_t>>(
      create_location_rtree(*tt_));
  init_rtt();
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

void data::load_shapes() {
  shapes_ = {};
  shapes_ = std::make_unique<nigiri::shapes_storage>(
      nigiri::shapes_storage{path_, cista::mmap::protection::READ});
}

void data::load_railviz() {
  railviz_static_ = std::make_unique<railviz_static_index>(*tt_, shapes_.get());
  rt_->railviz_rt_ = std::make_unique<railviz_rt_index>(*tt_, *rt_->rtt_);
}

void data::load_tbd() {
  tbd_ = cista::read<n::routing::tb::tb_data>(path_ / "tbd.bin");
}

void data::load_geocoder() {
  t_ = adr::read(path_ / "adr" /
                 (config_.timetable_.has_value() ? "t_ext.bin" : "t.bin"));
  tc_ = std::make_unique<adr::cache>(t_->strings_.size(), 100U);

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
