#include "osr/geojson.h"

#include "motis/adr_extend_tt.h"

#include "nigiri/special_stations.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "utl/erase_duplicates.h"
#include "utl/get_or_create.h"
#include "utl/helpers/algorithm.h"
#include "utl/parallel_for.h"
#include "utl/timer.h"
#include "utl/to_vec.h"
#include "utl/verify.h"

#include "nigiri/timetable.h"
#include "nigiri/translations_view.h"

#include "adr/area_database.h"
#include "adr/score.h"
#include "adr/typeahead.h"

#include "motis/timetable/clasz_to_mode.h"
#include "motis/tt_location_rtree.h"
#include "motis/types.h"

namespace a = adr;
namespace n = nigiri;
namespace json = boost::json;

namespace motis {

constexpr auto const kClaszMax =
    static_cast<std::underlying_type_t<n::clasz>>(n::kNumClasses);

constexpr auto const kTrainMask = n::routing::to_mask(n::clasz::kHighSpeed) |
                                  n::routing::to_mask(n::clasz::kLongDistance) |
                                  n::routing::to_mask(n::clasz::kNight) |
                                  n::routing::to_mask(n::clasz::kRegional) |
                                  n::routing::to_mask(n::clasz::kSuburban);

constexpr auto const kTrainStationRadius = 200.F;

date::time_zone const* get_tz(n::timetable const& tt,
                              adr_ext const* ae,
                              tz_map_t const* tz,
                              n::location_idx_t const l) {
  auto const p = tt.locations_.parents_[l];
  auto const x = p == n::location_idx_t::invalid() ? l : p;

  auto const p_idx =
      !ae || !tz ? adr_extra_place_idx_t::invalid() : ae->location_place_.at(x);
  if (p_idx != adr_extra_place_idx_t::invalid()) {
    return tz->at(p_idx);
  }

  return nullptr;
}

std::string normalize_name(std::string_view s) {
  // Whole words that mark a station (or pier) or a stop next to it.
  static auto const kStationWords = hash_set<std::string_view>{
      "bahnhof",       "hauptbahnhof", "busbahnhof",
      "bhf",           "bf",           "hbf",
      "hauptbf",       "haupt",        "zob",
      "p+r",           "flixtrain",    "anleger",
      "fahre",         "fahranleger",  "schiffsanleger",
      "schiffanleger", "station",      "stn",
      "rail",          "railway",      "interchange",
      "international", "int",          "central",
      "centrale",      "centraal",     "gare",
      "stazione",      "estacion",     "estacio",
      "estacao",       "dworzec",      "pkp",
      "nadrazi",       "stanica",      "zel",
      "vasutallomas",  "asema",        "matkakeskus"};

  auto x = std::string{};
  adr::for_each_token(
      adr::normalize(s),
      [&](std::string_view token) {
        if (!token.empty()) {
          x.append(kStationWords.contains(token) ? "hbf" : token).append(" ");
        }
        return utl::continue_t::kContinue;
      },
      ' ', '-', ',', ';', '/', '(', ')', '.');
  return x;
}

bool contains_tokens(std::string const& norm, std::string const& tokens) {
  return !tokens.empty() && (" " + norm).contains(" " + tokens);
}

std::string drop_area_names(std::string const& norm,
                            std::vector<std::string> const& area_names,
                            std::string const& other_norm) {
  auto stripped = norm;
  for (auto const& area_name : area_names) {
    if (area_name.empty() || contains_tokens(other_norm, area_name)) {
      continue;
    }
    auto pos = std::size_t{0U};
    while ((pos = stripped.find(area_name, pos)) != std::string::npos) {
      if (pos == 0U || stripped[pos - 1U] == ' ') {
        stripped.erase(pos, area_name.size());
      } else {
        ++pos;
      }
    }
  }
  return stripped.empty() ? norm : stripped;
}

// str1, str2: normalize_name() applied
adr::score_t get_diff(std::string const& str1,
                      std::string const& str2,
                      std::vector<adr::sift_offset>& sift4_offset_arr) {
  if (str1.empty() && str2.empty()) {
    return 0;
  }

  auto a = std::vector<std::string_view>{};
  auto b = std::vector<std::string_view>{};

  adr::for_each_token(
      str1,
      [&](auto&& p_token) mutable {
        if (!p_token.empty()) {
          a.emplace_back(p_token);
        }
        return utl::continue_t::kContinue;
      },
      ' ', '-');
  adr::for_each_token(
      str2,
      [&](auto&& p_token) mutable {
        if (!p_token.empty()) {
          b.emplace_back(p_token);
        }
        return utl::continue_t::kContinue;
      },
      ' ', '-');

  std::erase(a, "hbf");
  std::erase(b, "hbf");
  if (a.size() > b.size()) {
    std::swap(a, b);
  }

  auto covered = std::uint32_t{};
  auto score = adr::score_t{0U};

  for (auto i = 0U; i != a.size(); ++i) {
    auto best = std::numeric_limits<adr::score_t>::max();
    auto best_j = 0U;
    for (auto j = 0U; j != b.size(); ++j) {
      if ((covered & (1U << j)) != 0U) {
        continue;
      }

      auto const dist = std::min(
          static_cast<adr::edit_dist_t>(std::max(a[i].size(), b[j].size())),
          adr::sift4(a[i], b[j], 3,
                     static_cast<adr::edit_dist_t>(
                         std::min(a[i].size(), b[j].size()) / 2U + 2U),
                     sift4_offset_arr));
      if (dist < best) {
        best = dist;
        best_j = j;
      }
    }

    covered |= (1U << best_j);
    score += best;
  }

  for (auto j = 0U; j != b.size(); ++j) {
    if ((covered & (1U << j)) == 0U) {
      score += 0.5F * b[j].size();  // e.g. town prefix
    }
  }

  return static_cast<float>(score) /
         static_cast<float>(std::max(str1.length(), str2.length()));
}

adr_ext adr_extend_tt(nigiri::timetable const& tt,
                      a::area_database const* area_db,
                      a::typeahead& t) {
  if (tt.n_locations() == 0) {
    return {};
  }

  auto const timer = utl::scoped_timer{"guesser candidates"};

  auto ret = adr_ext{};

  auto area_set_lookup = [&]() {
    auto x = hash_map<basic_string<a::area_idx_t>, a::area_set_idx_t>{};
    for (auto const [i, area_set] : utl::enumerate(t.area_sets_)) {
      x.emplace(area_set.view(), a::area_set_idx_t{i});
    }
    return x;
  }();

  // mapping: location_idx -> place_idx
  // reverse: place_idx -> location_idx
  auto place_location = n::vecvec<adr_extra_place_idx_t, n::location_idx_t>{};
  auto const add_place = [&](n::location_idx_t const l) {
    auto const i = adr_extra_place_idx_t{place_location.size()};
    ret.location_place_[l] = i;
    place_location.emplace_back({l});
    return i;
  };

  auto const get_transitive_equivalences = [&](n::location_idx_t const l) {
    auto q = std::vector<n::location_idx_t>{};
    auto visited = hash_set<n::location_idx_t>{};

    auto const visit = [&](n::location_idx_t const x) {
      auto const [_, inserted] = visited.insert(x);
      if (!inserted) {
        return;
      }
      for (auto const eq : tt.locations_.equivalences_[x]) {
        if (!visited.contains(eq)) {
          q.push_back(eq);
        }
      }
    };

    visit(l);
    while (!q.empty()) {
      auto const next = q.back();
      q.resize(q.size() - 1);
      visit(next);
    }

    return visited;
  };

  {
    ret.location_place_.resize(tt.n_locations(),
                               adr_extra_place_idx_t::invalid());

    // Map each location + its equivalents with the same name to one
    // place_idx.
    auto sift4_dist = std::vector<adr::sift_offset>{};
    auto normalized = vector_map<n::location_idx_t, std::optional<std::string>>(
        tt.n_locations());
    auto const get_normalized =
        [&](n::location_idx_t const x) -> std::string const& {
      auto& norm = normalized[x];
      return norm ? *norm
                  : norm.emplace(normalize_name(
                        tt.get_default_translation(tt.locations_.names_[x])));
    };

    auto area_names = hash_map<a::area_idx_t, std::vector<std::string>>{};
    auto const get_area_names =
        [&](a::area_idx_t const area) -> std::vector<std::string> const& {
      return utl::get_or_create(area_names, area, [&]() {
        auto names =
            utl::to_vec(t.area_names_[area], [&](a::string_idx_t const s) {
              return normalize_name(t.strings_[s].view());
            });
        utl::erase_duplicates(names);
        return names;
      });
    };

    auto areas_buf = basic_string<a::area_idx_t>{};
    auto name_areas =
        vector_map<n::location_idx_t, std::optional<std::vector<std::string>>>(
            tt.n_locations());
    auto const get_name_areas =
        [&](n::location_idx_t const x) -> std::vector<std::string> const& {
      auto& in_name = name_areas[x];
      if (in_name) {
        return *in_name;
      }
      in_name.emplace();
      if (area_db == nullptr) {
        auto const name = tt.get_default_translation(tt.locations_.names_[x]);
        if (auto const comma = name.find(',');
            comma != std::string_view::npos) {
          in_name->push_back(normalize_name(name.substr(0U, comma)));
        }
        return *in_name;
      }
      area_db->lookup(
          t, a::coordinates::from_latlng(tt.locations_.coordinates_[x]),
          areas_buf);
      for (auto const area : areas_buf) {
        if (t.area_admin_level_[area] == a::kPostalCodeAdminLevel) {
          continue;
        }
        for (auto const& area_name : get_area_names(area)) {
          if (contains_tokens(get_normalized(x), area_name)) {
            in_name->push_back(area_name);
          }
        }
      }
      return *in_name;
    };

    auto const get_name_diff = [&](n::location_idx_t const x,
                                   n::location_idx_t const y) {
      auto const& x_norm = get_normalized(x);
      auto const& y_norm = get_normalized(y);
      return get_diff(drop_area_names(x_norm, get_name_areas(x), y_norm),
                      drop_area_names(y_norm, get_name_areas(y), x_norm),
                      sift4_dist);
    };

    auto const rtree = create_location_rtree(tt);

    // Start with the biggest train stations.
    auto n_train_routes =
        vector_map<n::location_idx_t, unsigned>(tt.n_locations());
    auto order = std::vector<n::location_idx_t>{};
    for (auto l = n::location_idx_t{nigiri::kNSpecialStations};
         l != tt.n_locations(); ++l) {
      order.push_back(l);
      n_train_routes[tt.locations_.get_root_idx(l)] +=
          utl::count_if(tt.location_routes_[l], [&](n::route_idx_t const r) {
            return (n::routing::to_mask(tt.route_clasz_[r]) & kTrainMask) != 0U;
          });
    }
    std::ranges::stable_sort(
        order, std::greater<>{},
        [&](n::location_idx_t const l) { return n_train_routes[l]; });

    for (auto const l : order) {
      if (ret.location_place_[l] != adr_extra_place_idx_t::invalid() ||
          tt.locations_.parents_[l] != n::location_idx_t::invalid()) {
        continue;
      }

      auto const place_idx = add_place(l);

      auto candidates = get_transitive_equivalences(l);
      if (n_train_routes[l] != 0U) {
        rtree.in_radius(tt.locations_.coordinates_[l], kTrainStationRadius,
                        [&](n::location_idx_t const x) {
                          if (!candidates.contains(x)) {
                            auto const eqs = get_transitive_equivalences(x);
                            candidates.insert(begin(eqs), end(eqs));
                          }
                        });
      }

      for (auto i = 0U; i != place_location.back().size(); ++i) {
        auto const x = n::location_idx_t{place_location.back()[i]};
        auto const name = tt.get_default_translation(tt.locations_.names_[x]);
        for (auto const eq : candidates) {
          if (ret.location_place_[eq] != adr_extra_place_idx_t::invalid() ||
              tt.locations_.parents_[eq] != n::location_idx_t::invalid()) {
            continue;
          }

          if (tt.get_default_translation(tt.locations_.names_[eq]) == name) {
            ret.location_place_[eq] = place_idx;
            place_location.back().push_back(eq);
          } else if (x == l) {
            auto const dist = geo::distance(tt.locations_.coordinates_[l],
                                            tt.locations_.coordinates_[eq]);
            auto const are_stations = n_train_routes[l] != 0U &&
                                      (n_train_routes[eq] != 0U ||
                                       get_normalized(eq).contains("hbf "));
            auto const cutoff = are_stations
                                    ? kTrainStationRadius
                                    : 150.F - 450.F * get_name_diff(l, eq);
            auto const good = dist < cutoff;

            if (good) {
              ret.location_place_[eq] = place_idx;
              place_location.back().push_back(eq);
            }
          }
        }
      }
    }

    // Map all children to root.
    for (auto l = n::location_idx_t{0U}; l != tt.n_locations(); ++l) {
      if (tt.locations_.parents_[l] != n::location_idx_t::invalid()) {
        ret.location_place_[l] =
            ret.location_place_[tt.locations_.get_root_idx(l)];
      }
    }
  }

  for (auto const [i, place] : utl::enumerate(ret.location_place_)) {
    if (place == adr_extra_place_idx_t::invalid()) {
      place = adr_extra_place_idx_t{0U};
    }
  }

  for (auto const [i, p] : utl::enumerate(ret.location_place_)) {
    auto const l = n::location_idx_t{i};
    if (l >= n::kNSpecialStations && p == adr_extra_place_idx_t::invalid()) {
      auto const parent =
          tt.locations_.parents_[l] == n::location_idx_t::invalid()
              ? n::get_special_station(n::special_station::kEnd)
              : tt.locations_.parents_[l];
      auto const grand_parent =
          tt.locations_.parents_[parent] == n::location_idx_t::invalid()
              ? n::get_special_station(n::special_station::kEnd)
              : tt.locations_.parents_[parent];

      utl::log_error(
          "adr_extend", "invalid place for {} (parent={}, grand_parent={})",
          n::loc{tt, l}, n::loc{tt, parent}, n::loc{tt, grand_parent});

      ret.location_place_[l] = adr_extra_place_idx_t{0U};
    }
  }

  // For each station without parent:
  // Compute importance = transport count weighted by clasz.
  ret.place_importance_.resize(place_location.size());
  ret.place_clasz_.resize(place_location.size());
  auto most_important = vector_map<adr_extra_place_idx_t, n::location_idx_t>{};
  most_important.resize(place_location.size(), n::location_idx_t::invalid());
  {
    auto const event_counts = utl::scoped_timer{"guesser event_counts"};
    auto route_days = vector_map<n::route_idx_t, unsigned>(tt.n_routes());
    for (auto r = n::route_idx_t{0U}; r != tt.n_routes(); ++r) {
      for (auto const tr : tt.route_transport_ranges_[r]) {
        route_days[r] += tt.bitfields_[tt.transport_traffic_days_[tr]].count();
      }
    }
    for (auto i = n::kNSpecialStations; i < tt.n_locations(); ++i) {
      auto const l = n::location_idx_t{i};

      auto transport_counts = std::array<unsigned, n::kNumClasses>{};
      for (auto const& r : tt.location_routes_[l]) {
        auto const clasz =
            static_cast<std::underlying_type_t<n::clasz>>(tt.route_clasz_[r]);
        transport_counts[clasz] += route_days[r];
      }

      constexpr auto const prio =
          std::array<float, kClaszMax>{/* Air */ 300,
                                       /* HighSpeed */ 300,
                                       /* LongDistance */ 250,
                                       /* Coach */ 150,
                                       /* Night */ 250,
                                       /* RideSharing */ 5,
                                       /* Regional */ 100,
                                       /* Suburban */ 80,
                                       /* Subway */ 80,
                                       /* Tram */ 3,
                                       /* Bus  */ 2,
                                       /* Ship  */ 10,
                                       /* CableCar */ 5,
                                       /* Funicular */ 5,
                                       /* AerialLift */ 5,
                                       /* Other  */ 1};
      auto const root = tt.locations_.get_root_idx(l);
      auto const place_idx = ret.location_place_[root];

      for (auto const [clasz, t_count] : utl::enumerate(transport_counts)) {
        ret.place_importance_[place_idx] +=
            prio[clasz] * static_cast<float>(t_count);

        auto const c = n::clasz{static_cast<std::uint8_t>(clasz)};
        if (t_count != 0U) {
          auto const curr_mask = n::routing::to_mask(c);
          auto const old_min = cista::trailing_zeros(
              static_cast<unsigned>(ret.place_clasz_[place_idx]));
          auto const new_min = cista::trailing_zeros(
              static_cast<unsigned>(ret.place_clasz_[place_idx] | curr_mask));
          if (most_important[place_idx] == n::location_idx_t::invalid() ||
              new_min < old_min) {
            most_important[place_idx] = root;
          }
          ret.place_clasz_[place_idx] |= curr_mask;
        }
      }
    }
  }

  // Update counts of meta-stations with the sum of their priorities.
  // Meta stations have equivalence relations to other stops and are at (0,0)
  for (auto i = n::kNSpecialStations; i < tt.n_locations(); ++i) {
    auto const l = n::location_idx_t{i};
    auto const is_meta =
        tt.locations_.coordinates_[l] == geo::latlng{} &&
        tt.locations_.parents_[l] == n::location_idx_t::invalid() &&
        !tt.locations_.equivalences_[l].empty();
    if (!is_meta) {
      continue;
    }

    auto const place_idx = ret.location_place_[l];
    for (auto const eq : get_transitive_equivalences(l)) {
      auto const eq_root = tt.locations_.get_root_idx(eq);
      auto const eq_place_idx = ret.location_place_[eq_root];
      ret.place_importance_[place_idx] += ret.place_importance_[eq_place_idx];
      ret.place_clasz_[place_idx] |= ret.place_clasz_[eq_place_idx];
    }
  }

  utl::verify(!ret.place_importance_.empty(), "no places");

  // Normalize to interval [0, 1] by dividing by max. importance.
  {
    auto const normalize = utl::scoped_timer{"guesser normalize"};
    auto const max_it = std::max_element(begin(ret.place_importance_),
                                         end(ret.place_importance_));
    auto const max_importance = std::max(*max_it, 1.F);
    for (auto& i : ret.place_importance_) {
      i /= max_importance;
    }
  }

  // Add to typeahead.
  auto const add_string = [&](std::string_view s,
                              a::place_idx_t const place_idx) {
    auto const str_idx = a::string_idx_t{t.strings_.size()};
    t.strings_.emplace_back(s);
    t.string_to_location_.emplace_back(
        std::initializer_list<std::uint32_t>{to_idx(place_idx)});
    t.string_to_type_.emplace_back(
        std::initializer_list<a::location_type_t>{a::location_type_t::kPlace});
    return str_idx;
  };
  auto areas = basic_string<a::area_idx_t>{};
  auto no_areas_idx = adr::area_set_idx_t{t.area_sets_.size()};
  if (area_db == nullptr) {
    t.area_sets_.emplace_back(areas);
  }

  auto extra_place_idx = adr_extra_place_idx_t{0U};
  for (auto const [prio, locations, representative] :
       utl::zip(ret.place_importance_, place_location, most_important)) {
    auto const repr_name =
        representative != n::location_idx_t::invalid()
            ? tt.get_default_translation(tt.locations_.names_[representative])
            : std::string_view{};
    utl::sort(
        locations, [&](n::location_idx_t const a, n::location_idx_t const b) {
          if (a == b) {
            return false;
          }
          if (a == representative) {
            return true;
          }
          if (b == representative) {
            return false;
          }
          auto const an = tt.get_default_translation(tt.locations_.names_[a]);
          auto const bn = tt.get_default_translation(tt.locations_.names_[b]);
          return (an != repr_name) < (bn != repr_name);
        });

    auto const place_idx = a::place_idx_t{t.place_names_.size()};

    auto names = std::vector<std::pair<a::string_idx_t, a::language_idx_t>>{};
    auto const add_names = [&](n::location_idx_t const loc) {
      for (auto const [lang, text] :
           n::get_translation_view(tt, tt.locations_.names_[loc])) {
        names.emplace_back(add_string(text, place_idx),
                           t.get_or_create_lang_idx(tt.languages_.get(lang)));
      }
    };

    for (auto const l : locations) {
      add_names(l);
      for (auto const& c : tt.locations_.children_[l]) {
        if (tt.locations_.types_[c] == nigiri::location_type::kStation &&
            tt.get_default_translation(tt.locations_.names_[c]) !=
                tt.get_default_translation(tt.locations_.names_[l])) {
          add_names(c);
        }
      }
    }

    auto const pos_loc = representative != n::location_idx_t::invalid()
                             ? representative
                             : locations[0];
    auto const pos =
        a::coordinates::from_latlng(tt.locations_.coordinates_[pos_loc]);
    auto const rtree_coord = pos.as_latlng().lnglat_float();
    ret.place_rtree_.insert(rtree_coord, rtree_coord, extra_place_idx);

    t.place_type_.emplace_back(a::amenity_category::kExtra);
    t.place_names_.emplace_back(
        names | std::views::transform([](auto&& n) { return n.first; }));
    t.place_name_lang_.emplace_back(
        names | std::views::transform([](auto&& n) { return n.second; }));
    t.place_coordinates_.emplace_back(pos);
    t.place_osm_ids_.emplace_back(
        locations | std::views::transform([&](auto&& l) { return to_idx(l); }));
    t.place_population_.emplace_back(static_cast<std::uint16_t>(
        (prio * 1'000'000) / a::population::kCompressionFactor));
    t.place_is_way_.resize(t.place_is_way_.size() + 1U);

    if (area_db == nullptr) {
      t.place_areas_.emplace_back(no_areas_idx);
    } else {
      area_db->lookup(t, a::coordinates::from_latlng(pos), areas);
      t.place_areas_.emplace_back(
          utl::get_or_create(area_set_lookup, areas, [&]() {
            auto const set_idx = a::area_set_idx_t{t.area_sets_.size()};
            t.area_sets_.emplace_back(areas);
            return set_idx;
          }));
    }

    ++extra_place_idx;
  }

  t.build_ngram_index();

  return ret;
}

}  // namespace motis
