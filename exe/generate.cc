#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>

#include "conf/configuration.h"

#include "boost/url/url.hpp"

#include "tg.h"

#include "nigiri/common/interval.h"
#include "nigiri/flex.h"
#include "nigiri/location_routes.h"
#include "nigiri/routing/dijkstra.h"
#include "nigiri/routing/raptor/debug.h"
#include "nigiri/routing/search.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

#include "geo/box.h"

#include "osr/routing/route.h"
#include "utl/helpers/algorithm.h"
#include "utl/parallel_for.h"
#include "utl/progress_tracker.h"
#include "utl/raii.h"
#include "utl/verify.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/constants.h"
#include "motis/data.h"
#include "motis/endpoints/routing.h"
#include "motis/odm/bounds.h"
#include "motis/osr/parameters.h"
#include "motis/point_rtree.h"
#include "motis/tag_lookup.h"

#include "./flags.h"

namespace n = nigiri;
namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace motis {

constexpr auto kMinRank = 16U;

constexpr auto kEuropeBounds = R"({
  "type": "Polygon",
  "coordinates":
    [[ [ -11, 72 ], [ -11, 36 ], [ 32, 36 ], [ 32, 72 ], [ -11, 72 ] ]]
})";

static std::atomic_uint32_t seed{0U};

std::uint32_t rand_in(std::uint32_t const from, std::uint32_t const to) {
  auto a = ++seed;
  a = (a ^ 61U) ^ (a >> 16U);
  a = a + (a << 3U);
  a = a ^ (a >> 4U);
  a = a * 0x27d4eb2d;
  a = a ^ (a >> 15U);
  return from + (a % (to - from));
}

std::uint64_t rand_in(std::uint64_t const from, std::uint64_t const to) {
  auto const hi = rand_in(0U, std::numeric_limits<std::uint32_t>::max());
  auto const lo = rand_in(0U, std::numeric_limits<std::uint32_t>::max());
  auto const combined =
      (static_cast<std::uint64_t>(hi) << 32U) | static_cast<std::uint64_t>(lo);
  return from + (combined % (to - from));
}

template <typename It>
It rand_in(It const begin, It const end) {
  return std::next(
      begin,
      rand_in(0U, static_cast<std::uint32_t>(std::distance(begin, end))));
}

template <typename Collection>
Collection::value_type rand_in(Collection const& c) {
  using std::begin;
  using std::end;
  utl::verify(!c.empty(), "empty collection");
  return *rand_in(begin(c), end(c));
}

n::location_idx_t random_stop(n::timetable const& tt,
                              std::vector<n::location_idx_t> const& stops) {
  auto s = n::location_idx_t::invalid();
  do {
    s = rand_in(stops);
  } while (!n::any_route_at(tt, s));
  return s;
}

n::interval<date::sys_days> busiest_window(n::timetable const& tt,
                                           unsigned const max_window_days,
                                           bool const with_flex) {
  auto const& date_range = tt.date_range_;
  auto const tt_days =
      static_cast<unsigned>((date_range.to_ - date_range.from_).count());
  auto const window_days = std::min(max_window_days, tt_days);

  auto stops_per_bitfield =
      n::vector_map<n::bitfield_idx_t, std::uint64_t>(tt.bitfields_.size());
  for (auto t = n::transport_idx_t{0U}; t != tt.transport_traffic_days_.size();
       ++t) {
    stops_per_bitfield[tt.transport_traffic_days_[t]] +=
        tt.route_location_seq_[tt.transport_route_[t]].size();
  }
  if (with_flex) {
    for (auto t = n::flex_transport_idx_t{0U};
         t != tt.flex_transport_traffic_days_.size(); ++t) {
      stops_per_bitfield[tt.flex_transport_traffic_days_[t]] +=
          tt.flex_stop_seq_[tt.flex_transport_stop_seq_[t]].size();
    }
  }

  auto const first_day_idx = to_idx(tt.day_idx(date_range.from_));
  auto stops_per_day = std::vector<std::uint64_t>(tt_days, 0ULL);
  for (auto i = n::bitfield_idx_t{0U}; i != stops_per_bitfield.size(); ++i) {
    auto const n_stops = stops_per_bitfield[i];
    if (n_stops == 0U) {
      continue;
    }
    auto const& b = tt.bitfields_[i];
    for (auto day = 0U; day != tt_days; ++day) {
      if (b.test(first_day_idx + day)) {
        stops_per_day[day] += n_stops;
      }
    }
  }

  auto sum = std::accumulate(stops_per_day.begin(),
                             std::next(stops_per_day.begin(), window_days),
                             std::uint64_t{0U});
  auto best_sum = sum;
  auto best_start = 0U;
  for (auto day = window_days; day != tt_days; ++day) {
    sum += stops_per_day[day];
    sum -= stops_per_day[day - window_days];
    if (sum > best_sum) {
      best_sum = sum;
      best_start = day - window_days + 1U;
    }
  }

  return {date_range.from_ + date::days{best_start},
          date_range.from_ + date::days{best_start + window_days}};
}

int generate(int ac, char** av) {
  auto data_path = fs::path{"data"};
  auto n = 100U;
  auto first_day = std::optional<date::sys_days>{};
  auto n_days = 14U;
  auto time_of_day = std::optional<std::uint32_t>{};
  auto modes = std::optional<std::vector<api::ModeEnum>>{};
  auto max_dist = 800.0;  // m
  auto max_direct = 0U;
  auto use_walk = false;
  auto use_bike = false;
  auto use_car = false;
  auto use_odm = false;
  auto use_flex = false;
  auto lb_rank = true;
  auto geo_rank = std::optional<std::uint64_t>{};
  auto event_weighted = false;
  tg_geom* bounds{nullptr};
  auto const free_bounds = utl::make_finally([&]() { tg_geom_free(bounds); });
  auto master_params = api::plan_params{};

  auto const parse_date = [](std::string_view const s) {
    std::stringstream in;
    in.exceptions(std::ios::badbit | std::ios::failbit);
    in << s;
    auto d = date::sys_days{};
    in >> date::parse("%Y-%m-%d", d);
    return d;
  };

  auto const parse_first_day = [&](std::string_view const s) {
    first_day = parse_date(s);
  };

  auto const parse_modes = [&](std::string_view const s) {
    modes = std::vector<api::ModeEnum>{};
    if (s.contains("WALK")) {
      modes->emplace_back(api::ModeEnum::WALK);
      use_walk = true;
    }
    if (s.contains("BIKE")) {
      modes->emplace_back(api::ModeEnum::BIKE);
      use_bike = true;
    }
    if (s.contains("CAR")) {
      modes->emplace_back(api::ModeEnum::CAR);
      use_car = true;
    }
    if (s.contains("ODM")) {
      modes->emplace_back(api::ModeEnum::ODM);
      use_odm = true;
    }
    if (s.contains("RIDE_SHARING")) {
      modes->emplace_back(api::ModeEnum::RIDE_SHARING);
      use_odm = true;
    }
    if (s.contains("FLEX")) {
      modes->emplace_back(api::ModeEnum::FLEX);
      use_flex = true;
    }
  };

  // --bbox min_lat,min_lon,max_lat,max_lon: restrict both endpoints of every
  // generated query to a geographic box, so a run can target one city.
  auto bbox_filter = std::optional<geo::box>{};
  auto const parse_bbox = [&](std::string const& str) {
    auto v = std::array<double, 4>{};
    utl::verify(std::sscanf(str.c_str(), "%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2],
                            &v[3]) == 4,
                "--bbox needs min_lat,min_lon,max_lat,max_lon, got \"{}\"",
                str);
    bbox_filter =
        geo::box{geo::latlng{std::min(v[0], v[2]), std::min(v[1], v[3])},
                 geo::latlng{std::max(v[0], v[2]), std::max(v[1], v[3])}};
  };

  auto const parse_time_of_day = [&](std::uint32_t const h) {
    time_of_day = h % 24U;
  };

  auto const parse_bounds = [&](std::string_view const s) {
    bounds = s == "europe" ? tg_parse_geojson(kEuropeBounds)
                           : tg_parse_geojsonn(s.data(), s.size());
    if (char const* err = tg_geom_error(bounds)) {
      throw utl::fail("unable to parse bounds GeoJSON: {}", err);
    }
  };

  auto desc = po::options_description{"Options"};
  desc.add_options()  //
      ("help", "Prints this help message")  //
      ("n,n", po::value(&n)->default_value(n), "number of queries")  //
      ("first_day", po::value<std::string>()->notifier(parse_first_day),
       "first day of query generation, format: YYYY-MM-DD (default: start of "
       "the n_days window with the most stop events)")  //
      ("n_days", po::value(&n_days)->default_value(n_days),
       "number of days of query generation")  //
      ("time_of_day", po::value<std::uint32_t>()->notifier(parse_time_of_day),
       "fixes the time of day of all queries to the given number of hours "
       "after midnight, i.e., 0 - 23")  //
      ("modes,m", po::value<std::string>()->notifier(parse_modes),
       "comma-separated list of modes for first/last mile and "
       "direct (requires "
       "street routing), supported: WALK, BIKE, CAR, ODM")  //
      ("all,a",
       "requires OSM nodes to be accessible by all specified modes, otherwise "
       "OSM nodes accessible by at least one mode are eligible, only used for "
       "intermodal queries")  //
      ("max_dist", po::value(&max_dist)->default_value(max_dist),
       "maximum distance from a public transit stop in meters, only used for "
       "intermodal queries")  //
      ("max_direct", po::value(&max_direct)->default_value(max_direct),
       "discard queries with a direct (walking) connection within this many "
       "minutes, 0 = keep all")  //
      ("max_travel_time",
       po::value<std::int64_t>()->notifier(
           [&](auto const v) { master_params.maxTravelTime_ = v; }),
       "sets maximum travel time of the queries")  //
      ("max_matching_distance",
       po::value(&master_params.maxMatchingDistance_)
           ->default_value(master_params.maxMatchingDistance_),
       "sets the maximum matching distance of the queries")  //
      ("fastest_direct_factor",
       po::value(&master_params.fastestDirectFactor_)
           ->default_value(master_params.fastestDirectFactor_),
       "sets fastest direct factor of the queries")  //
      ("bbox", po::value<std::string>()->notifier(parse_bbox),
       "restrict both endpoints to min_lat,min_lon,max_lat,max_lon")  //
      ("lb_rank", po::value(&lb_rank)->default_value(lb_rank),
       "emit queries uniformly distributed over the lower bounds (lb) ranks, "
       "lb rank n:  2^n-th stop when sorting all stops by their lb value from "
       "the start (min. rank: 4, max. rank: derived from number of eligible "
       "stops)")  //
      ("geo_rank",
       po::value<std::uint64_t>()->notifier(
           [&](std::uint64_t const r) { geo_rank = r; }),
       "emit queries with geo-rank r, i.e., the target is the 2^r-th stop from "
       "the source in terms of geographical distance, overrides lb_rank")  //
      ("event_weighted",
       po::value(&event_weighted)->default_value(event_weighted),
       "sample from_place with probability proportional to its departure "
       "count and to_place with probability proportional to its arrival "
       "count within [first_day, last_day); with lb_rank/geo_rank, the "
       "weighting is applied within the respective rank bucket instead of "
       "picking the exact rank")  //
      ("bounds,b", po::value<std::string>()->notifier(parse_bounds),
       "randomize locations within bounds, format: GeoJSON"
       "(shorthand for Europe \"-b europe\")")  //
      ("src", po::value<std::string>(),
       "restrict from/to stops to the ones of these dataset tags (comma "
       "separated)");
  add_data_path_opt(desc, data_path);
  auto vm = parse_opt(ac, av, desc);

  if (vm.count("help")) {
    std::cout << desc << "\n";
    return 0;
  }

  auto const c = config::read(data_path / "config.yml");
  utl::verify(c.timetable_.has_value(), "timetable required");
  utl::verify(!modes || c.use_street_routing(),
              "intermodal requires street routing");

  auto d = data{data_path, c};
  utl::verify(d.tt_, "timetable required");

  fmt::println("Timetable ---\nn_locations: {}\nn_routes: {}\nn_trips: {}\n---",
               d.tt_->n_locations(), d.tt_->n_routes(), d.tt_->n_trips());

  auto last_day = date::sys_days{};
  if (first_day) {
    first_day = d.tt_->date_range_.clamp(*first_day);
    last_day = d.tt_->date_range_.clamp(*first_day + date::days{n_days});
  } else {
    auto const window = busiest_window(*d.tt_, n_days, use_flex);
    first_day = window.from_;
    last_day = window.to_;
  }
  if (*first_day == last_day) {
    fmt::println(
        "can not generate queries: date range [{}, {}) has zero length after "
        "clamping",
        *first_day, last_day);
    return 1;
  }
  fmt::println("date range: [{}, {}), tt={}", *first_day, last_day,
               d.tt_->external_interval());

  auto const in_bounds = [&](auto const& pos) {
    if (bounds == nullptr) {
      return true;
    }

    auto const point = tg_geom_new_point(tg_point{pos.lng(), pos.lat()});
    auto const result = tg_geom_within(point, bounds);
    tg_geom_free(point);
    return result;
  };

  auto const use_odm_bounds = modes && use_odm && d.odm_bounds_ != nullptr;
  auto node_rtree = point_rtree<osr::node_idx_t>{};
  if (modes) {
    if (modes->empty()) {
      fmt::println(
          "can not generate queries: provided modes option without valid "
          "mode");
      return 1;
    }
    std::cout << "modes:";
    for (auto const m : *modes) {
      std::cout << " " << m;
    }
    std::cout << "\n";

    master_params.directModes_ = *modes;
    master_params.preTransitModes_ = *modes;
    master_params.postTransitModes_ = *modes;

    auto const mode_match = [&](auto const node) {
      auto const can_walk = [&](auto const x) {
        return utl::any_of(d.w_->r_->node_ways_[x], [&](auto const w) {
          return d.w_->r_->way_properties_[w].is_foot_accessible();
        });
      };

      auto const can_bike = [&](auto const x) {
        return utl::any_of(d.w_->r_->node_ways_[x], [&](auto const w) {
          return d.w_->r_->way_properties_[w].is_bike_accessible();
        });
      };

      auto const can_car = [&](auto const x) {
        return utl::any_of(d.w_->r_->node_ways_[x], [&](auto const w) {
          return d.w_->r_->way_properties_[w].is_car_accessible();
        });
      };

      return vm.count("all") ? ((!use_walk || can_walk(node)) &&
                                (!use_bike || can_bike(node)) &&
                                (!(use_car || use_odm) || can_car(node)))
                             : ((use_walk && can_walk(node)) ||
                                (use_bike && can_bike(node)) ||
                                ((use_car || use_odm) && can_car(node)));
    };

    auto const in_odm_bounds = [&](auto const& pos) {
      return (!use_odm_bounds || d.odm_bounds_->contains(pos)) &&
             (!bbox_filter.has_value() || bbox_filter->contains(pos));
    };

    for (auto i = osr::node_idx_t{0U}; i < d.w_->n_nodes(); ++i) {
      if (mode_match(i) && in_bounds(d.w_->get_node_pos(i)) &&
          in_odm_bounds(d.w_->get_node_pos(i))) {
        node_rtree.add(d.w_->get_node_pos(i), i);
      }
    }
  } else {
    fmt::println("station-to-station");
  }

  auto const src_filter = [&]() -> std::optional<std::vector<n::source_idx_t>> {
    if (!vm.count("src")) {
      return std::nullopt;
    }
    auto srcs = std::vector<n::source_idx_t>{};
    for (auto const tag : std::views::split(vm["src"].as<std::string>(), ',')) {
      auto const t = std::string{tag.begin(), tag.end()};
      srcs.push_back(d.tags_->get_src(t));
      utl::verify(srcs.back() != n::source_idx_t::invalid(),
                  "unknown dataset tag {}", t);
    }
    return srcs;
  }();
  auto const master_stops = [&] {
    auto v = std::vector<n::location_idx_t>{};
    for (auto i = 0U; i != d.tt_->n_locations(); ++i) {
      auto const l = n::location_idx_t{i};
      if (n::is_special(l)) {
        continue;
      }
      if (src_filter && utl::find(*src_filter, d.tt_->locations_.src_[l]) ==
                            end(*src_filter)) {
        continue;
      }
      auto const pos = d.tt_->locations_.coordinates_[l];

      if (!in_bounds(pos) ||
          (use_odm_bounds && !d.odm_bounds_->contains(pos)) ||
          (bbox_filter.has_value() && !bbox_filter->contains(pos))) {
        continue;
      }
      if (d.tt_->locations_.is_virt(l)) {
        continue;
      }
      v.emplace_back(l);
    }
    return v;
  }();

  if (bounds != nullptr || src_filter) {
    fmt::println("eligible: {}/{} stops", master_stops.size(),
                 d.tt_->n_locations());
  }

  // dep_weight_/arr_weight_: number of departure/arrival events per stop
  // within [first_day, last_day), accounting for each transport's traffic
  // day bitfield.
  auto dep_weight = std::vector<std::uint64_t>{};
  auto arr_weight = std::vector<std::uint64_t>{};
  if (event_weighted) {
    dep_weight.assign(d.tt_->n_locations(), 0U);
    arr_weight.assign(d.tt_->n_locations(), 0U);

    auto const day_from = d.tt_->day_idx(*first_day);
    auto const day_to = d.tt_->day_idx(last_day);

    for (auto i = 0U; i != d.tt_->n_routes(); ++i) {
      auto const route = n::route_idx_t{i};
      auto const loc_seq = d.tt_->route_location_seq_[route];
      auto const n_stops = static_cast<n::stop_idx_t>(loc_seq.size());
      if (n_stops < 2U) {
        continue;
      }

      auto active_days = std::uint64_t{0U};
      for (auto const t : d.tt_->route_transport_ranges_[route]) {
        for (auto day = day_from; day != day_to; ++day) {
          if (d.tt_->is_transport_active(t, day)) {
            ++active_days;
          }
        }
      }
      if (active_days == 0U) {
        continue;
      }

      for (auto stop_idx = n::stop_idx_t{0U}; stop_idx != n_stops; ++stop_idx) {
        auto const st = n::stop{loc_seq[stop_idx]};
        auto const l = to_idx(st.location_idx());
        if (stop_idx + 1U != n_stops && st.in_allowed()) {
          dep_weight[l] += active_days;
        }
        if (stop_idx != 0U && st.out_allowed()) {
          arr_weight[l] += active_days;
        }
      }
    }
  }

  // cumulative departure weight over master_stops, used to sample from_place
  // in O(log n) via binary search (master_stops itself is never reordered).
  auto const dep_cum = [&] {
    auto v = std::vector<std::uint64_t>{};
    if (!event_weighted) {
      return v;
    }
    v.reserve(master_stops.size());
    auto acc = std::uint64_t{0U};
    for (auto const l : master_stops) {
      acc += dep_weight[to_idx(l)];
      v.push_back(acc);
    }
    return v;
  }();

  struct flex_seed {
    geo::latlng from_;
    n::location_idx_t rank_stop_;
  };
  auto const flex_seeds = [&] {
    auto v = std::vector<flex_seed>{};
    if (use_flex) {
      for (auto i = 0U; i != d.tt_->flex_area_locations_.size(); ++i) {
        auto const a = n::flex_area_idx_t{i};
        auto const area_stops = d.tt_->flex_area_locations_[a];
        for (auto const l : area_stops) {
          v.emplace_back(d.tt_->locations_.coordinates_[l], l);
        }
        auto const& bbox = d.tt_->flex_area_bbox_[a];
        v.emplace_back(  // use flex area center
            geo::latlng{(bbox.min_.lat_ + bbox.max_.lat_) / 2.0,
                        (bbox.min_.lng_ + bbox.max_.lng_) / 2.0},
            area_stops.empty() ? n::location_idx_t::invalid() : area_stops[0]);
      }
      utl::verify(!v.empty(), "no flex areas in timetable");
      fmt::println("flex: {} areas, {} seeds (stops + area centers)",
                   d.tt_->flex_area_locations_.size(), v.size());
    }
    return v;
  }();

  auto const ranks = [&] {
    auto ret = std::vector(n, 0U);
    for (auto [i, r] = std::tuple{0U, kMinRank}; i != n;
         ++i, r = r * 2U < master_stops.size() ? r * 2U : kMinRank) {
      ret[i] = r;
    }
    return ret;
  }();

  auto geo_rank_index = 0UL;
  auto const event_desc = [&](char const* what) {
    return fmt::format("weighted by {} count within [{}, {})", what, *first_day,
                       last_day);
  };
  auto const from_desc = event_weighted
                             ? event_desc("departure")
                             : std::string{"drawn uniformly at random"};
  auto to_desc = std::string{};
  if (geo_rank) {
    geo_rank_index = 1UL << *geo_rank;
    if (geo_rank_index > master_stops.size() - 1U) {
      fmt::println("geo-rank index exceeds number of stops: {} > {}",
                   geo_rank_index, master_stops.size() - 1U);
      return -1;
    }
    to_desc =
        fmt::format("geo-rank {} of `from`: the {}-th nearest stop by distance",
                    *geo_rank, geo_rank_index);
    lb_rank = false;
  } else if (lb_rank) {
    to_desc =
        "lower-bounds rank of `from`: the 2^n-th stop by travel-time lower "
        "bound, n varied per query";
  } else {
    to_desc = event_weighted ? event_desc("arrival")
                             : std::string{"drawn uniformly at random"};
  }
  if (event_weighted && (lb_rank || geo_rank)) {
    to_desc += fmt::format(", {} within the rank bucket (2^(n-1), 2^n]",
                           event_desc("arrival"));
  }
  // picks a stop from master_stops with probability proportional to its
  // departure weight (dep_cum_ is a cumulative sum over master_stops).
  auto const weighted_from_stop =
      [&](std::vector<n::location_idx_t> const& stops) -> n::location_idx_t {
    if (dep_cum.empty() || dep_cum.back() == 0U) {
      return random_stop(*d.tt_, stops);
    }
    auto const x = rand_in(std::uint64_t{0U}, dep_cum.back());
    auto const it = std::upper_bound(dep_cum.begin(), dep_cum.end(), x);
    auto const idx =
        std::min(static_cast<std::size_t>(std::distance(dep_cum.begin(), it)),
                 master_stops.size() - 1U);
    return master_stops[idx];
  };

  // picks a stop from stops[lo, hi) with probability proportional to its
  // weight, falling back to a uniform pick within the range if all weights
  // in range are zero.
  auto const weighted_pick_in_range =
      [&](std::vector<n::location_idx_t> const& stops,
          std::vector<std::uint64_t> const& weight, std::size_t lo,
          std::size_t hi) -> n::location_idx_t {
    hi = std::min(hi, stops.size());
    lo = std::min(lo, hi > 0U ? hi - 1U : 0U);
    auto total = std::uint64_t{0U};
    for (auto k = lo; k != hi; ++k) {
      total += weight[to_idx(stops[k])];
    }
    if (total == 0U) {
      return stops[lo + rand_in(0U, static_cast<std::uint32_t>(hi - lo))];
    }
    auto const x = rand_in(std::uint64_t{0U}, total);
    auto acc = std::uint64_t{0U};
    for (auto k = lo; k != hi; ++k) {
      acc += weight[to_idx(stops[k])];
      if (x < acc) {
        return stops[k];
      }
    }
    return stops[hi - 1U];
  };
  fmt::println("from: {}", from_desc);
  fmt::println("to:   {}", to_desc);

  auto t = utl::scoped_timer{"generate queries"};
  auto out = std::ofstream{"queries.txt"};
  auto const progress_tracker =
      utl::activate_progress_tracker(fmt::format("generating {} queries", n));
  progress_tracker->in_high(n);
  auto const silencer = utl::global_progress_bars{false};
  auto mutex = std::mutex{};
  struct state {
    api::plan_params p_{};
    std::vector<n::location_idx_t> stops_;
    std::vector<std::uint16_t> travel_time_lower_bounds_;
    hash_map<n::location_idx_t, double> geo_distance_;
  };
  auto n_rejected = std::atomic_uint{0U};
  utl::parallel_for_run_threadlocal<state>(ranks.size(), [&](state& s,
                                                             auto const i) {
    auto const r = ranks[i];
    s.p_ = master_params;
    s.stops_ = master_stops;
    s.geo_distance_.reserve(master_stops.size());

    auto const get_place =
        [&](n::location_idx_t const l,
            geo::latlng& pos_out) -> std::optional<std::string> {
      if (!modes) {
        pos_out = d.tt_->locations_.coordinates_[l];
        return d.tags_->id(*d.tt_, l);
      }

      auto const nodes =
          node_rtree.in_radius(d.tt_->locations_.coordinates_[l], max_dist);
      if (nodes.empty()) {
        return std::nullopt;
      }

      auto const pos = d.w_->get_node_pos(rand_in(nodes));
      pos_out = geo::latlng{pos.lat(), pos.lng()};
      return fmt::format("{},{}", pos.lat(), pos.lng());
    };

    auto const has_short_direct = [&](geo::latlng const& from,
                                      geo::latlng const& to) {
      if (max_direct == 0U || d.w_ == nullptr || d.l_ == nullptr) {
        return false;
      }
      auto const max = std::chrono::seconds{max_direct * 60U};
      auto const p = osr::route(
          to_profile_parameters(osr::search_profile::kFoot, {}), *d.w_, *d.l_,
          osr::search_profile::kFoot, osr::location{from, osr::level_t{}},
          osr::location{to, osr::level_t{}}, max, osr::direction::kForward,
          kMaxMatchingDistance);
      return p.has_value() && p->duration_ <= max;
    };

    auto const random_from_to = [&] {
      auto from_place = std::optional<std::string>{};
      auto to_place = std::optional<std::string>{};

      auto from_pos = geo::latlng{};
      auto to_pos = geo::latlng{};

      for (auto x = 0U; x != 1000U; ++x) {
        // stop used to lb-rank the destination (invalid -> random
        // destination)
        auto rank_stop = n::location_idx_t::invalid();
        if (use_flex) {
          auto const seed = rand_in(flex_seeds);
          from_pos = seed.from_;
          from_place = fmt::format("{},{}", seed.from_.lat_, seed.from_.lng_);
          rank_stop = seed.rank_stop_;
        } else {
          rank_stop = event_weighted ? weighted_from_stop(s.stops_)
                                     : random_stop(*d.tt_, s.stops_);
          from_place = get_place(rank_stop, from_pos);
          if (!from_place) {
            continue;
          }
        }

        if (lb_rank && rank_stop != n::location_idx_t::invalid()) {
          n::routing::dijkstra(
              *d.tt_, nullptr,
              n::routing::query{
                  .start_time_ = d.tt_->date_range_.from_,
                  .destination_ = {{rank_stop, n::duration_t{0U}, 0}}},
              n::direction::kBackward, s.travel_time_lower_bounds_);
          utl::sort(s.stops_, [&](auto const& a, auto const& b) {
            return s.travel_time_lower_bounds_[to_idx(a)] <
                   s.travel_time_lower_bounds_[to_idx(b)];
          });
          to_place =
              event_weighted
                  ? get_place(weighted_pick_in_range(s.stops_, arr_weight,
                                                     r / 2U + 1U, r + 1U),
                              to_pos)
                  : get_place(s.stops_[r], to_pos);
        } else if (geo_rank && rank_stop != n::location_idx_t::invalid()) {
          auto const& rank_stop_pos = d.tt_->locations_.coordinates_[rank_stop];
          auto const lng_degrees =
              geo::approx_distance_lng_degrees(rank_stop_pos);
          for (auto const l : s.stops_) {
            s.geo_distance_[l] = geo::approx_squared_distance(
                rank_stop_pos, d.tt_->locations_.coordinates_[l], lng_degrees);
          }
          utl::sort(s.stops_, [&](auto const& a, auto const& b) {
            return s.geo_distance_[a] < s.geo_distance_[b];
          });
          to_place =
              event_weighted
                  ? get_place(weighted_pick_in_range(s.stops_, arr_weight,
                                                     geo_rank_index / 2UL + 1UL,
                                                     geo_rank_index + 1UL),
                              to_pos)
                  : get_place(s.stops_[geo_rank_index], to_pos);
        } else if (event_weighted) {
          to_place = get_place(
              weighted_pick_in_range(s.stops_, arr_weight, 0U, s.stops_.size()),
              to_pos);
        } else {
          to_place = get_place(random_stop(*d.tt_, s.stops_), to_pos);
        }
        if (to_place && !has_short_direct(from_pos, to_pos)) {
          break;
        }
        to_place.reset();
      }

      if (!from_place.has_value() || !to_place.has_value()) {
        return false;
      }
      s.p_.fromPlace_ = *from_place;
      s.p_.toPlace_ = *to_place;
      return true;
    };

    auto const random_time = [&] {
      using namespace std::chrono_literals;
      s.p_.time_ =
          *first_day +
          rand_in(0U,
                  static_cast<std::uint32_t>((last_day - *first_day).count())) *
              date::days{1U} +
          (time_of_day ? *time_of_day : rand_in(6U, 18U)) * 1h;
    };

    if (!random_from_to()) {
      ++n_rejected;
      return;
    }
    random_time();

    auto guard = std::lock_guard{mutex};
    out << s.p_.to_url(kPlanPath) << "\n";
    progress_tracker->increment();
  });

  if (n_rejected != 0U) {
    std::cerr << fmt::format(
        "{} of {} queries not written: every pair drawn (1000 per query) was "
        "rejected, check --max_direct, --src, --bounds\n",
        n_rejected.load(), ranks.size());
    return 1;
  }
  return 0;
}

}  // namespace motis
