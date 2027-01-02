#include "motis/config.h"

#include <iostream>

#include "boost/url.hpp"

#include "fmt/std.h"

#include "utl/erase.h"
#include "utl/read_file.h"
#include "utl/to_vec.h"
#include "utl/verify.h"
#include "utl/visit.h"

#include "nigiri/clasz.h"
#include "nigiri/footpath.h"
#include "nigiri/routing/limits.h"

#include "glaze/glaze.hpp"
#include "glaze/yaml.hpp"

namespace fs = std::filesystem;

template <typename T>
concept motis_config_type = glz::type_name<T>.starts_with("motis::config");

template <motis_config_type T>
  requires std::is_aggregate_v<T>
struct glz::meta<T> {
  static constexpr auto rename_key(std::string_view const k) {
    return k.ends_with('_') ? k.substr(0, k.size() - 1) : k;
  }
};

template <>
struct glz::from<glz::YAML, std::optional<std::map<std::string, bool>>> {
  template <auto Opts>
  static void op(auto&& value, auto&& ctx, auto&& it, auto end) {
    glz::from<glz::YAML, std::map<std::string, bool>>::template op<Opts>(
        value.emplace(), ctx, it, end);
  }
};

template <typename T, int... Is>
consteval auto enumerate_all() {
  constexpr auto kNext = static_cast<int>(sizeof...(Is));
  if constexpr (glz::get_name<static_cast<T>(kNext)>().contains(')')) {
    return glz::enumerate(static_cast<T>(Is)...);
  } else {
    return enumerate_all<T, Is..., kNext>();
  }
}

template <motis_config_type T>
  requires std::is_enum_v<T>
struct glz::meta<T> {
  static constexpr auto value = enumerate_all<T>();
};

namespace motis {

std::ostream& operator<<(std::ostream& out, config const& c) {
  auto s = std::string{};
  auto const ec = glz::write<glz::yaml::yaml_opts{}>(c, s);
  utl::verify(!ec, "could not write config");
  return out << s;
}

config config::read_simple(std::vector<std::string> const& args) {
  auto c = config{};
  for (auto const& arg : args) {
    auto const p = fs::path{arg};
    utl::verify(fs::exists(p), "path {} does not exist", p);
    if (fs::is_regular_file(p) && p.generic_string().ends_with("osm.pbf")) {
      c.osm_ = p.generic_string();
      c.street_routing_ = true;
      c.geocoding_ = true;
      c.reverse_geocoding_ = true;
      c.tiles_ = {config::tiles{.profile_ = "tiles-profiles/full.lua"}};
    } else {
      if (!c.timetable_.has_value()) {
        c.timetable_ = {timetable{.railviz_ = true}};
      }

      auto tag = p.stem().generic_string();
      utl::erase(tag, '_');
      utl::erase(tag, '.');
      c.timetable_->datasets_.emplace(
          tag, timetable::dataset{.path_ = p.generic_string()});
    }
  }
  return c;
}

config config::read(std::filesystem::path const& p) {
  auto const file_content = utl::read_file(p.generic_string().c_str());
  utl::verify(file_content.has_value(), "could not read config file at {}", p);
  return read(*file_content);
}

config config::read(std::string const& s) {
  constexpr auto kByteOrderMark = std::string_view{"\xEF\xBB\xBF"};
  auto const yaml = std::string_view{s}.substr(
      s.starts_with(kByteOrderMark) ? kByteOrderMark.size() : 0U);
  auto c = config{};
  auto const ec =
      glz::read<glz::yaml::yaml_opts{.error_on_unknown_keys = false}>(c, yaml);
  utl::verify(!ec, "config: {}", glz::format_error(ec, yaml));
  if (!c.limits_.has_value()) {
    c.limits_.emplace(limits{});
  }

  bool has_user_agent = c.user_agent_.has_value();
  auto ensure_user_agent = [&](auto& h) {
    if (!h.has_value()) {
      h = headers_t{};
    }
    h->try_emplace("User-Agent", *c.user_agent_);
  };

  if (has_user_agent) {
    if (c.has_gbfs_feeds()) {
      for (auto& [_, feed] : c.gbfs_->feeds_) {
        ensure_user_agent(feed.headers_);
      }
    }

    if (c.requires_rt_timetable_updates()) {
      for (auto& [_, dataset] : c.timetable_->datasets_) {
        if (dataset.rt_.has_value()) {
          for (auto& feed : *dataset.rt_) {
            ensure_user_agent(feed.headers_);
          }
        }
      }
    }
  }

  c.verify();
  return c;
}

void config::verify() const {
  auto const street_routing = use_street_routing();

  utl::verify(!tiles_ || osm_, "feature TILES requires OpenStreetMap data");
  utl::verify(!street_routing || osm_,
              "feature STREET_ROUTING requires OpenStreetMap data");
  utl::verify(!timetable_ || !timetable_->datasets_.empty(),
              "feature TIMETABLE requires timetable data");
  utl::verify(
      !osr_footpath_ || (street_routing && timetable_),
      "feature OSR_FOOTPATH requires features STREET_ROUTING and TIMETABLE");
  utl::verify(!has_elevators() || (street_routing && timetable_),
              "feature ELEVATORS requires STREET_ROUTING and TIMETABLE");
  utl::verify(!has_gbfs_feeds() || street_routing,
              "feature GBFS requires feature STREET_ROUTING");
  utl::verify(!has_prima() || (street_routing && timetable_),
              "feature ODM requires feature STREET_ROUTING");
  utl::verify(!has_elevators() || osr_footpath_,
              "feature ELEVATORS requires feature OSR_FOOTPATHS");
  utl::verify(
      !has_elevators() || (!get_elevators().feeds_.empty() &&
                           utl::all_of(get_elevators().feeds_,
                                       [](auto&& f) {
                                         return f.second.url_.has_value() ||
                                                f.second.init_.has_value();
                                       })),
      "feature ELEVATORS requires feeds, each with url or init");
  utl::verify(limits_.value().plan_max_search_window_minutes_ <=
                  nigiri::routing::kMaxSearchIntervalSize.count(),
              "plan_max_search_window_minutes limit cannot be above {}",
              nigiri::routing::kMaxSearchIntervalSize.count());
  utl::verify(!timetable_ || timetable_->max_footpath_length_ <=
                                 nigiri::footpath::kMax.count(),
              "max_footpath_length cannot be above {}",
              nigiri::footpath::kMax.count());
  utl::verify(limits_.value().geocode_max_suggestions_ >= 1U,
              "geocode_max_suggestions must be >= 1");
  utl::verify(limits_.value().gpu_timeout_ms_ >= 1U,
              "gpu_timeout_ms must be >= 1");
  utl::verify(limits_.value().reverse_geocode_max_results_ >= 1U,
              "reverse_geocode_max_results must be >= 1");
  utl::verify(!gbfs_ || gbfs_->cache_size_ >= 1U,
              "gbfs.cache_size must be >= 1");
  auto const states = get_states();
  utl::verify(!states.geocoding_ || geocoding_,
              "states.geocoding requires feature GEOCODING");
  utl::verify(states.geocoding_.value_or(1U) >= 1U,
              "states.geocoding must be >= 1");
  utl::verify(
      (!states.raptor_ && !states.raptor_mc_ && !states.raptor_via_) ||
          timetable_,
      "states.raptor, raptor_mc and raptor_via require feature TIMETABLE");
  auto const raptor = get_raptor_states();
  utl::verify(raptor.total_ >= 1U, "states.raptor must be >= 1");
  utl::verify(raptor.mc_ >= 1U && raptor.mc_ <= raptor.total_,
              "states.raptor_mc must be >= 1 and <= raptor");
  utl::verify(raptor.via_ >= 1U && raptor.via_ <= raptor.total_,
              "states.raptor_via must be >= 1 and <= raptor");
  utl::verify(!states.gpus_ || timetable_,
              "states.gpus requires feature TIMETABLE");
  auto const gpus = get_gpus();
  utl::verify(!gpus.empty(), "states.gpus must not be empty");
  for (auto const& g : gpus) {
    utl::verify(g.total_ >= 1U, "states.gpus: raptor must be >= 1");
    utl::verify(g.mc_ <= g.total_, "states.gpus: raptor_mc must be <= raptor");
  }

  if (timetable_) {
    utl::verify(!timetable_->route_shapes_.has_value() ||
                    (timetable_->with_shapes_ && street_routing),
                "feature ROUTE_SHAPES requires SHAPES and STREET_ROUTING");

    for (auto const& [id, d] : timetable_->datasets_) {
      utl::verify(!id.contains("_"), "dataset identifier may not contain '_'");
      if (d.rt_.has_value()) {
        for (auto const& rt : *d.rt_) {
          try {
            boost::urls::url{rt.url_};
          } catch (std::exception const& e) {
            throw utl::fail("{} is not a valid url: {}", rt.url_, e.what());
          }
          utl::verify(rt.protocol_ != timetable::dataset::rt::protocol::auser ||
                          timetable_->incremental_rt_update_,
                      "VDV AUS requires incremental RT update scheme");
        }
      }
    }
  }
}

void config::verify_input_files_exist() const {
  utl::verify(!osm_ || fs::is_regular_file(*osm_),
              "OpenStreetMap file does not exist: {}", osm_.value_or(""));

  utl::verify(!tiles_ || fs::is_regular_file(tiles_->profile_),
              "tiles profile {} does not exist",
              tiles_.value_or(tiles{}).profile_);

  utl::verify(!tiles_ || !tiles_->coastline_ ||
                  fs::is_regular_file(*tiles_->coastline_),
              "coastline file {} does not exist",
              tiles_.value_or(tiles{}).coastline_.value_or(""));

  if (timetable_) {
    for (auto const& [tag, d] : timetable_->datasets_) {
      utl::verify(d.path_.starts_with("\n#") || fs::is_directory(d.path_) ||
                      fs::is_regular_file(d.path_),
                  "timetable dataset {} does not exist: {}", tag, d.path_);

      utl::verify(!d.script_.has_value() ||
                      d.script_->starts_with("\nfunction") ||
                      fs::is_regular_file(*d.script_),
                  "user script for {} not found at path: \"{}\"", tag,
                  d.script_.value_or(""));

      if (d.clasz_bikes_allowed_.has_value()) {
        for (auto const& c : *d.clasz_bikes_allowed_) {
          nigiri::to_clasz(c.first);
        }
      }
      if (d.clasz_cars_allowed_.has_value()) {
        for (auto const& c : *d.clasz_cars_allowed_) {
          nigiri::to_clasz(c.first);
        }
      }
      if (d.clasz_reservation_not_required_.has_value()) {
        for (auto const& c : *d.clasz_reservation_not_required_) {
          nigiri::to_clasz(c.first);
        }
      }
    }

    if (timetable_->route_shapes_) {
      if (timetable_->route_shapes_->clasz_) {
        for (auto const& c : *timetable_->route_shapes_->clasz_) {
          nigiri::to_clasz(c.first);
        }
      }
    }
  }
}

bool config::requires_rt_timetable_updates() const {
  return timetable_.has_value() &&
         ((has_elevators() &&
           utl::any_of(get_elevators().feeds_,
                       [](auto&& f) { return f.second.url_.has_value(); })) ||
          has_rt_feeds());
}

bool config::shapes_debug_api_enabled() const {
  return timetable_.has_value() && timetable_->route_shapes_.has_value() &&
         timetable_->route_shapes_->debug_api_;
}

bool config::has_gbfs_feeds() const {
  return gbfs_.has_value() && !gbfs_->feeds_.empty();
}

bool config::has_prima() const { return prima_.has_value(); }

unsigned config::n_threads() const {
  return server_
      .and_then([](config::server const& s) {
        return s.n_threads_ == 0U ? std::nullopt : std::optional{s.n_threads_};
      })
      .value_or(std::thread::hardware_concurrency());
}

config::elevators const& config::get_elevators() const {
  utl::verify(has_elevators(),
              "config::get_elevators() requires config::has_elevators()");
  return std::get<elevators>(elevators_);
}

bool config::has_elevators() const {
  return utl::visit(
      elevators_, [](elevators const&) { return true; },
      [](bool const x) {
        utl::verify(!x, "elevators=true is not supported");
        return x;
      });
}

bool config::has_rt_feeds() const {
  return utl::any_of(timetable_->datasets_, [](auto&& d) {
    return d.second.rt_.has_value() && !d.second.rt_->empty();
  });
}

std::vector<config::raptor_states> config::get_gpus() const {
  return utl::to_vec(get_states().gpus_.value_or(std::vector{states::gpu{}}),
                     [](states::gpu const& g) {
                       return raptor_states{
                           .total_ = g.raptor_,
                           .mc_ = g.raptor_mc_.value_or(g.raptor_),
                           .via_ = 0U};
                     });
}

config::raptor_states config::get_raptor_states() const {
  auto const s = get_states();
  auto const total = s.raptor_.value_or(n_threads());
  return {.total_ = total,
          .mc_ = s.raptor_mc_.value_or(total),
          .via_ = s.raptor_via_.value_or(total)};
}

config::timetable const& config::get_timetable() const {
  static auto const default_timetable = timetable{};
  return timetable_.has_value() ? *timetable_ : default_timetable;
}

std::optional<config::street_routing> config::get_street_routing() const {
  return utl::visit(
      street_routing_,
      [](config::street_routing const& x) { return std::optional{x}; },
      [](bool const street_routing) {
        return street_routing ? std::optional{config::street_routing{}}
                              : std::nullopt;
      });
}

bool config::use_street_routing() const {
  return utl::visit(
      street_routing_, [](street_routing const&) { return true; },
      [](bool const b) { return b; });
}

}  // namespace motis
