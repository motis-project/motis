#include "motis/flex/flex.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <ranges>
#include <utility>

#include "utl/concat.h"
#include "utl/enumerate.h"
#include "utl/erase_duplicates.h"
#include "utl/erase_if.h"
#include "utl/to_vec.h"
#include "utl/visit.h"

#include "geo/rtree.h"

#include "osr/lookup.h"
#include "osr/routing/parameters.h"
#include "osr/routing/profiles/foot.h"
#include "osr/routing/route.h"
#include "osr/ways.h"

#include "nigiri/routing/limits.h"
#include "nigiri/routing/raptor/pong.h"

#include "motis/constants.h"
#include "motis/data.h"
#include "motis/endpoints/routing.h"
#include "motis/flex/flex_areas.h"
#include "motis/flex/flex_routing_data.h"
#include "motis/match_platforms.h"
#include "motis/osr/max_distance.h"
#include "motis/osr/one_to_many_searches.h"

namespace n = nigiri;

namespace motis::flex {

auto get_to_stops(n::timetable const& tt,
                  mode_payload const id,
                  osr::direction const dir) {
  auto const stop_seq =
      tt.flex_stop_seq_[tt.flex_transport_stop_seq_[id.get_flex_transport()]];
  auto const stop = std::size_t{id.get_stop()};
  auto const fwd = dir == osr::direction::kForward;
  auto const last = fwd ? stop_seq.size() - 1U - stop : stop;
  return std::views::iota(std::size_t{1U}, last + 1U)  //
         | std::views::transform([=](std::size_t const i) {
             return stop_seq.at(fwd ? stop + i : stop - i);
           });
}

osr::sharing_data prepare_sharing_data(n::timetable const& tt,
                                       osr::ways const& w,
                                       osr::lookup const& lookup,
                                       osr::platforms const* pl,
                                       flex_areas const& fa,
                                       platform_matches_t const* pl_matches,
                                       mode_payload const id,
                                       osr::direction const dir,
                                       flex_routing_data& frd) {
  auto const stop_seq =
      tt.flex_stop_seq_[tt.flex_transport_stop_seq_[id.get_flex_transport()]];
  auto const from_stop = stop_seq.at(id.get_stop());
  auto const to_stops = get_to_stops(tt, id, dir);

  // Count additional nodes and allocate bit vectors.
  auto n_nodes = w.n_nodes();
  utl::visit(from_stop, [&](n::location_group_idx_t const from_lg) {
    n_nodes += tt.location_group_locations_[from_lg].size();
  });
  for (auto const& to_stop : to_stops) {
    utl::visit(to_stop, [&](n::location_group_idx_t const to_lg) {
      n_nodes += tt.location_group_locations_[to_lg].size();
    });
  }
  frd.additional_nodes_.reset(w.n_nodes());
  frd.start_allowed_.resize(n_nodes);
  frd.end_allowed_.resize(n_nodes);
  frd.through_allowed_.resize(n_nodes);
  frd.start_allowed_.zero_out();
  frd.end_allowed_.zero_out();
  frd.through_allowed_.one_out();

  // Creates an additional node for the given timetable location
  // and adds additional edges to/from this node.
  auto next_add_node_idx = osr::node_idx_t{w.n_nodes()};
  auto const add_tt_location = [&](n::location_idx_t const l) {
    frd.additional_nodes_.locations_.emplace_back(l);
    frd.additional_nodes_.coordinates_.emplace_back(
        tt.locations_.coordinates_[l]);

    auto const pos = get_location(&tt, &w, pl, pl_matches, tt_location{l});
    auto const l_additional_node_idx = next_add_node_idx++;

    auto matches = osr::match_result{};
    matches.start(pos.lvl_);
    lookup.get_way_candidates<osr::foot<false>>(
        osr::foot<false>::parameters{}, pos, false, osr::direction::kForward,
        kMaxGbfsMatchingDistance, nullptr, matches);
    matches.finish();

    auto const m = matches[osr::match_idx_t{0U}];
    for (auto j = std::size_t{0U}; j != m.size(); ++j) {
      auto const handle_node = [&](osr::candidate_node const& node) {
        if (!node.valid() || node.dist_to_node_ > kMaxGbfsMatchingDistance) {
          return;
        }

        auto const edge_to_an = osr::additional_edge{
            l_additional_node_idx,
            static_cast<osr::distance_t>(node.dist_to_node_)};
        auto& node_edges = frd.additional_nodes_.edges_[node.node_];
        if (utl::find(node_edges, edge_to_an) == end(node_edges)) {
          node_edges.emplace_back(edge_to_an);
        }

        auto& add_node_out =
            frd.additional_nodes_.edges_[l_additional_node_idx];
        auto const edge_from_an = osr::additional_edge{
            node.node_, static_cast<osr::distance_t>(node.dist_to_node_)};
        if (utl::find(add_node_out, edge_from_an) == end(add_node_out)) {
          add_node_out.emplace_back(edge_from_an);
        }
      };

      handle_node(m.left(j));
      handle_node(m.right(j));
    }

    return l_additional_node_idx;
  };

  // Set start allowed in start area / location group.
  auto tmp = osr::bitvec<osr::node_idx_t>{};
  utl::visit(
      from_stop,
      [&](n::location_group_idx_t const from_lg) {
        for (auto const& l : tt.location_group_locations_[from_lg]) {
          frd.start_allowed_.set(add_tt_location(l), true);
        }
      },
      [&](n::flex_area_idx_t const from_area) {
        fa.add_area(from_area, frd.start_allowed_, tmp);
      });

  // Set end allowed in follow-up areas / location groups.
  for (auto const& to_stop : to_stops) {
    utl::visit(
        to_stop,
        [&](n::location_group_idx_t const to_lg) {
          for (auto const& l : tt.location_group_locations_[to_lg]) {
            frd.end_allowed_.set(add_tt_location(l), true);
          }
        },
        [&](n::flex_area_idx_t const to_area) {
          fa.add_area(to_area, frd.end_allowed_, tmp);
        });
  }

  if (dir == osr::direction::kBackward) {
    std::swap(frd.start_allowed_, frd.end_allowed_);
  }

  return frd.to_sharing_data();
}

n::interval<n::day_idx_t> get_relevant_days(
    n::timetable const& tt, n::routing::start_time_t const start_time) {
  auto const to_sys_days = [](n::unixtime_t const t) {
    return std::chrono::time_point_cast<date::sys_days::duration>(t);
  };
  auto const margin =
      std::chrono::duration_cast<date::days>(n::routing::kMaxLookAhead +
                                             n::routing::kMaxTravelTime) +
      date::days{1};
  auto const iv = utl::visit(
      start_time, [](n::unixtime_t const t) { return n::interval{t, t}; },
      [](n::interval<n::unixtime_t> const x) { return x; });
  auto const tt_days = tt.internal_interval_days();
  auto const from =
      std::clamp(to_sys_days(iv.from_) - margin, tt_days.from_, tt_days.to_);
  return n::interval{
      tt.day_idx(from),
      tt.day_idx(std::clamp(to_sys_days(iv.to_) + margin, from, tt_days.to_))};
}

template <typename Fn>
void for_each_target_box(n::timetable const& tt,
                         n::flex_stop_t const& stop,
                         double const margin,
                         Fn&& fn) {
  utl::visit(
      stop,
      [&](n::flex_area_idx_t const a) {
        auto b = tt.flex_area_bbox_[a];
        b.extend(margin);
        fn(b);
      },
      [&](n::location_group_idx_t const lg) {
        for (auto const l : tt.location_group_locations_[lg]) {
          fn(geo::box{tt.locations_.coordinates_[l], margin});
        }
      });
}

bool may_reach(n::timetable const& tt,
               mode_payload const id,
               geo::latlng const& from,
               geo::latlng const& to,
               double const margin) {
  auto reached = geo::distance(from, to) < margin;
  for (auto const& stop : get_to_stops(tt, id, id.get_dir())) {
    for_each_target_box(tt, stop, margin, [&](geo::box const& b) {
      reached = reached || b.contains(to);
    });
  }
  return reached;
}

flex_routings_t get_flex_routings(n::timetable const& tt,
                                  n::routing::start_time_t const start_time,
                                  geo::latlng const& pos,
                                  osr::direction const dir,
                                  std::chrono::seconds const max,
                                  osr_parameters const& osr_params) {
  auto routings = flex_routings_t{};

  // Traffic days helpers.
  auto const day_idx_iv = get_relevant_days(tt, start_time);
  auto const is_active = [&](n::flex_transport_idx_t const t) {
    auto const& bitfield = tt.bitfields_[tt.flex_transport_traffic_days_[t]];
    return utl::any_of(day_idx_iv, [&](n::day_idx_t const i) {
      return bitfield.test(to_idx(i));
    });
  };

  // Stop index helper.
  auto const get_stop_idx =
      [&](n::flex_stop_seq_idx_t const stop_seq_idx,
          n::flex_stop_t const x) -> std::optional<n::stop_idx_t> {
    auto const stops = tt.flex_stop_seq_[stop_seq_idx];
    auto const is_last = [&](n::stop_idx_t const stop_idx) {
      return (dir == osr::direction::kBackward && stop_idx == 0U) ||
             (dir == osr::direction::kForward && stop_idx == stops.size() - 1U);
    };
    for (auto c = 0U; c != stops.size(); ++c) {
      auto const stop_idx = static_cast<n::stop_idx_t>(
          dir == osr::direction::kForward ? c : stops.size() - c - 1);
      if (stops[stop_idx] == x && !is_last(stop_idx)) {
        return stop_idx;
      }
    }
    return std::nullopt;
  };

  // Collect area transports.
  auto const add_area_flex_transports = [&](n::flex_area_idx_t const a) {
    for (auto const t : tt.flex_area_transports_[a]) {
      if (!is_active(t)) {
        continue;
      }

      auto const stop_idx = get_stop_idx(tt.flex_transport_stop_seq_[t], a);
      if (stop_idx.has_value()) {
        routings[std::pair{tt.flex_transport_stop_seq_[t], *stop_idx}]
            .emplace_back(t, *stop_idx, dir);
      }
    }
  };
  auto const walk_dist =
      get_max_distance(osr::search_profile::kFoot, osr_params, max);
  auto const box = geo::box{pos, walk_dist};
  tt.flex_area_rtree_.search(box.min_.lnglat_float(), box.max_.lnglat_float(),
                             [&](auto&&, auto&&, n::flex_area_idx_t const a) {
                               add_area_flex_transports(a);
                               return true;
                             });

  // Collect location group transports.
  auto location_groups = hash_set<n::location_group_idx_t>{};
  auto const& rtree = tt.locations_.rtree_;
  geo::in_radius(rtree, pos, walk_dist, [&](n::location_idx_t const l) {
    for (auto const lg : tt.location_location_groups_[l]) {
      location_groups.emplace(lg);
    }
    return true;
  });
  for (auto const& lg : location_groups) {
    for (auto const t : tt.location_group_transports_[lg]) {
      if (!is_active(t)) {
        continue;
      }

      auto const stop_idx = get_stop_idx(tt.flex_transport_stop_seq_[t], lg);
      if (stop_idx.has_value()) {
        routings[std::pair{tt.flex_transport_stop_seq_[t], *stop_idx}]
            .emplace_back(t, *stop_idx, dir);
      }
    }
  }

  return routings;
}

std::optional<std::pair<n::flex_transport_idx_t, n::unixtime_t>>
get_flex_transport(n::timetable const& tt,
                   std::vector<mode_payload> const& ids,
                   n::stop_idx_t const stop,
                   n::unixtime_t const t) {
  auto ret = std::optional<std::pair<n::flex_transport_idx_t, n::unixtime_t>>{};
  auto latest_start = n::unixtime_t::min();
  for (auto const d : get_relevant_days(tt, t)) {
    for (auto const id : ids) {
      auto const x = id.get_flex_transport();
      auto const w = tt.flex_transport_stop_time_windows_[x][stop];
      auto const start = tt.to_unixtime(d, w.from_);
      if (latest_start < start && start <= t && t < tt.to_unixtime(d, w.to_) &&
          tt.bitfields_[tt.flex_transport_traffic_days_[x]].test(to_idx(d))) {
        ret = std::pair{x, tt.to_unixtime(d)};
        latest_start = start;
      }
    }
  }
  return ret;
}

bool is_in_flex_stop(n::timetable const& tt,
                     osr::ways const& w,
                     flex_areas const& fa,
                     flex_additional_nodes const& additional_nodes,
                     n::flex_stop_t const& s,
                     osr::node_idx_t const n) {
  return utl::visit(
      s,
      [&](n::flex_area_idx_t const a) {
        return !w.is_additional_node(n) && n != osr::node_idx_t::invalid() &&
               fa.is_in_area(a, w.get_node_pos(n));
      },
      [&](n::location_group_idx_t const lg) {
        if (!w.is_additional_node(n)) {
          return false;
        }
        auto const locations = tt.location_group_locations_.at(lg);
        auto const l = additional_nodes.get(n);
        return utl::find(locations, l) != end(locations);
      });
}

std::vector<n::location_idx_t> get_flex_targets(n::timetable const& tt,
                                                flex_routings_t const& routings,
                                                geo::latlng const& pos,
                                                double const margin,
                                                double const max_dist) {
  auto targets = geo::in_radius(tt.locations_.rtree_, pos, margin);
  auto const add = [&](n::location_idx_t const l) { targets.push_back(l); };
  for (auto const& [key, _] : routings) {
    for (auto const& stop : tt.flex_stop_seq_[key.first]) {
      for_each_target_box(tt, stop, margin, [&](geo::box const& b) {
        geo::in_box(tt.locations_.rtree_, b,
                    [&](n::location_idx_t const l) { add(l); });
      });
    }
  }
  utl::erase_duplicates(targets);
  utl::erase_if(targets, [&](n::location_idx_t const l) {
    return geo::distance(pos, tt.locations_.coordinates_[l]) >= max_dist;
  });
  return targets;
}

void add_flex_td_offsets(osr::ways const& w,
                         osr::lookup const& lookup,
                         osr::platforms const* pl,
                         platform_matches_t const* matches,
                         way_matches_storage const* way_matches,
                         n::timetable const& tt,
                         flex_areas const& fa,
                         n::routing::start_time_t const start_time,
                         osr::location const& pos,
                         osr::direction const dir,
                         std::chrono::seconds const max,
                         double const max_matching_distance,
                         osr_parameters const& osr_params,
                         flex_routing_data& frd,
                         n::routing::td_offsets_t& ret,
                         std::map<std::string, std::uint64_t>& stats,
                         one_to_many_side* const states) {
  UTL_START_TIMING(flex_lookup_timer);

  auto const routings =
      get_flex_routings(tt, start_time, pos.pos_, dir, max, osr_params);
  if (routings.empty()) {
    return;
  }

  auto const near_stops = get_flex_targets(
      tt, routings, pos.pos_,
      get_max_distance(osr::search_profile::kFoot, osr_params, max) +
          max_matching_distance + kMaxGbfsMatchingDistance,
      get_max_distance(osr::search_profile::kCar, osr_params, max));
  auto const near_stop_locations =
      utl::to_vec(near_stops, [&](n::location_idx_t const l) {
        return get_location(&tt, &w, pl, matches, tt_location{l});
      });

  auto const params =
      to_profile_parameters(osr::search_profile::kCarSharing, osr_params);
  auto pos_match = osr::match_result{};
  lookup.match(params, pos, false, dir, max_matching_distance, nullptr,
               osr::search_profile::kCarSharing, {}, pos_match);
  auto const near_stop_matches = get_reverse_platform_way_matches(
      lookup, way_matches, osr::search_profile::kCarSharing, near_stops,
      near_stop_locations, dir, max_matching_distance);

  stats.emplace(fmt::format("prepare_{}_FLEX_lookup", to_str(dir)),
                UTL_GET_TIMING_MS(flex_lookup_timer));

  for (auto const& [stop_seq, transports] : routings) {
    UTL_START_TIMING(routing_timer);

    auto const sharing_data = prepare_sharing_data(
        tt, w, lookup, pl, fa, matches, transports.front(), dir, frd);

    auto state = osr::route_one_to_many(
        params, w, lookup, osr::search_profile::kCarSharing, pos,
        near_stop_locations, pos_match[osr::match_idx_t{0U}], near_stop_matches,
        max, dir, nullptr, &sharing_data, nullptr);
    auto const& paths = state->results();

    // Store osr routing state for later path reconstruction.
    if (states != nullptr) {
      auto dest_idx = hash_map<n::location_idx_t, std::size_t>{};
      for (auto const [i, l] : utl::enumerate(near_stops)) {
        if (paths[i].has_value()) {
          dest_idx.emplace(l, i);
        }
      }

      if (!dest_idx.empty()) {
        state->prune();
        auto const search_idx = states->searches_.size();
        states->searches_.emplace_back(
            one_to_many_search{std::move(state), std::move(dest_idx),
                               std::move(frd.additional_nodes_)});

        for (auto const id : transports) {
          states
              ->by_mode_[transport_mode(api::ModeEnum::FLEX, id.to_payload())] =
              search_idx;
        }
      }
    }

    auto const day_idx_iv = get_relevant_days(tt, start_time);
    for (auto const id : transports) {
      auto const t = id.get_flex_transport();
      auto const from_stop_idx = id.get_stop();

      for (auto const day_idx : day_idx_iv) {
        if (!tt.bitfields_[tt.flex_transport_traffic_days_[t]].test(
                to_idx(day_idx))) {
          continue;
        }

        auto const day =
            tt.internal_interval().from_ + to_idx(day_idx) * date::days{1U};
        auto const from_stop_time_window =
            tt.flex_transport_stop_time_windows_[t][from_stop_idx];
        auto const abs_from_stop_iv = n::interval{
            day + from_stop_time_window.from_, day + from_stop_time_window.to_};
        for (auto const [p, s, l] :
             utl::zip(paths, near_stop_locations, near_stops)) {
          if (p.has_value()) {
            auto const rel_to_stop_idx = 0U;
            auto const to_stop_idx = static_cast<n::stop_idx_t>(
                dir == osr::direction::kForward
                    ? from_stop_idx + rel_to_stop_idx
                    : from_stop_idx - rel_to_stop_idx);
            auto const duration = n::duration_t{p->duration_.count() / 60};
            auto const to_stop_time_window =
                tt.flex_transport_stop_time_windows_[t][to_stop_idx];
            auto const abs_to_stop_iv = n::interval{
                day + to_stop_time_window.from_, day + to_stop_time_window.to_};

            auto const iv_at_to_stop =
                (dir == osr::direction::kForward ? abs_from_stop_iv >> duration
                                                 : abs_from_stop_iv << duration)
                    .intersect(abs_to_stop_iv);
            auto const iv_at_from_stop = dir == osr::direction::kForward
                                             ? iv_at_to_stop << duration
                                             : iv_at_to_stop >> duration;

            if (iv_at_from_stop.from_ < iv_at_from_stop.to_) {
              auto const mode =
                  transport_mode(api::ModeEnum::FLEX, id.to_payload());
              auto& offsets = ret[l];
              offsets.push_back(n::routing::td_offset::make(
                  iv_at_from_stop.from_, duration, mode));
              offsets.push_back(n::routing::td_offset::make(
                  iv_at_from_stop.to_, n::kTdFootpathBan, mode));
            }
          }
        }
      }
    }

    stats.emplace(
        fmt::format(
            "prepare_{}_FLEX_{}", to_str(dir),
            utl::visit(
                tt.flex_stop_seq_[stop_seq.first][stop_seq.second],
                [&](n::location_group_idx_t const g) {
                  return tt.get_default_translation(tt.location_group_name_[g]);
                },
                [&](n::flex_area_idx_t const a) {
                  return tt.get_default_translation(tt.flex_area_name_[a]);
                })),
        UTL_GET_TIMING_MS(routing_timer));
  }
}

}  // namespace motis::flex
