#include "motis/crop.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "utl/erase_duplicates.h"

#include "geo/box.h"

#include "nigiri/loader/compress_stop_times.h"
#include "nigiri/loader/import_context.h"
#include "nigiri/loader/register.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

namespace motis {
namespace n = nigiri;
namespace nl = nigiri::loader;

namespace {

bool valid(crop_box const& b) {
  return -90 <= b.min_lat_ && b.min_lat_ < b.max_lat_ && b.max_lat_ <= 90 &&
         -180 <= b.min_lon_ && b.min_lon_ < b.max_lon_ && b.max_lon_ <= 180;
}

template <std::size_t N>
std::array<double, N> coordinates(std::string_view s) {
  auto out = std::array<double, N>{};
  for (auto i = std::size_t{0}; i != N; ++i) {
    auto const comma = s.find(',');
    auto const part = s.substr(0, comma);
    if (part.empty() || (comma == s.npos) != (i == N - 1)) {
      throw std::invalid_argument{"expected comma-separated coordinates"};
    }
    auto const end = part.data() + part.size();
    auto const [p, ec] = std::from_chars(part.data(), end, out[i]);
    if (p != end || ec != std::errc{} || !std::isfinite(out[i])) {
      throw std::invalid_argument{"invalid coordinate"};
    }
    if (comma != s.npos) {
      s.remove_prefix(comma + 1);
    }
  }
  return out;
}

crop_box checked_box(crop_box const b) {
  if (!valid(b)) {
    throw std::invalid_argument{"invalid or inverted bounding box"};
  }
  return b;
}

date::sys_seconds parse_timestamp(std::string_view s) {
  for (auto const* fmt : {"%FT%T%Ez", "%FT%TZ", "%FT%T"}) {
    auto in = std::istringstream{std::string{s}};
    auto t = date::sys_seconds{};
    if ((in >> date::parse(fmt, t)) &&
        in.peek() == std::char_traits<char>::eof()) {
      return t;
    }
  }
  throw std::invalid_argument{"invalid extract timestamp"};
}

n::bitfield traffic_mask(n::timetable const& tt, crop_options const& opts) {
  auto mask = n::bitfield{};
  if (!opts.window_) {
    return ~mask;
  }
  auto const first =
      date::floor<date::days>(opts.window_->from_) - date::days{1};
  auto const last = date::floor<date::days>(opts.window_->to_);
  auto const base = tt.internal_interval_days().from_;
  for (auto i = 0U; i != n::kMaxDays; ++i) {
    auto const day = base + date::days{i};
    mask.set(i, first <= day && day <= last);
  }
  return mask;
}

template <typename Map, typename Key>
auto get_bucket(Map const& map, Key const key) {
  using value = typename decltype(map[key])::value_type;
  if (to_idx(key) < map.size()) {
    auto const b = map[key];
    return std::span<value const>{begin(b), b.size()};
  }
  return std::span<value const>{};
}

template <typename Bucket>
auto section_slice(Bucket const& b, unsigned const from, unsigned const to) {
  using value = typename Bucket::value_type;
  if (b.size() <= 1U) {
    return n::basic_string<value>{begin(b), end(b)};
  }
  return n::basic_string<value>{begin(b) + from, begin(b) + to};
}

struct route_slice {
  n::interval<n::stop_idx_t> stops_;
  std::vector<n::transport_idx_t> transports_;
};

struct transport_mapping {
  n::transport_idx_t idx_{n::transport_idx_t::invalid()};
  n::interval<n::stop_idx_t> stops_{};
};

unsigned copy_transfer_rules(
    n::timetable const& tt,
    n::timetable& out,
    n::vector_map<n::location_idx_t, n::location_idx_t> const& locations,
    n::vector_map<n::trip_idx_t, n::trip_idx_t> const& trips) {
  auto const no_trip = n::trip_idx_t::invalid();
  auto const no_location = n::location_idx_t::invalid();
  auto const no_rule = n::transfer_rule_idx_t::invalid();
  auto const& src = tt.transfer_rules_;
  auto& dst = out.transfer_rules_;
  dst.is_rule_location_.resize(out.n_locations());
  dst.max_rule_duration_.resize(out.n_locations(), n::duration_t{0});
  dst.trip_has_rule_.resize(out.n_trips());

  // Keep the location metadata for the virtual stops and footpaths that were
  // already compiled during import, even if a rule is no longer applicable.
  for (auto l = n::location_idx_t{0U}; l != locations.size(); ++l) {
    if (auto const mapped = locations[l]; mapped != no_location) {
      if (to_idx(l) < src.is_rule_location_.size()) {
        dst.is_rule_location_.set(mapped, src.is_rule_location_.test(l));
      }
      if (to_idx(l) < src.max_rule_duration_.size()) {
        dst.max_rule_duration_[mapped] = src.max_rule_duration_[l];
      }
    }
  }

  // Duplicate merging can attach a rule side to surviving trips in addition
  // to the trip named in the rule. Use one of those if that trip is cropped.
  auto representatives =
      n::vector_map<n::transfer_rule_idx_t, std::array<n::trip_idx_t, 2>>(
          src.rules_.size(), {no_trip, no_trip});
  auto const side_index = [](n::event_type const ev) {
    return ev == n::event_type::kArr ? 0U : 1U;
  };
  for (auto const& entry : src.trip_rules_) {
    auto& representative =
        representatives[entry.side_.rule()][side_index(entry.side_.ev_type())];
    if (auto const trip = trips[entry.qualifier_]; trip != no_trip) {
      representative = trip;
    }
  }

  auto const map_trip = [&](n::trip_idx_t const trip,
                            n::trip_idx_t const fallback) {
    if (trip == no_trip) {
      return no_trip;
    }
    auto const mapped = trips[trip];
    return mapped == no_trip ? fallback : mapped;
  };
  auto remapped = n::vector_map<n::transfer_rule_idx_t, n::transfer_rule_idx_t>(
      src.rules_.size(), no_rule);
  for (auto i = n::transfer_rule_idx_t{0U}; i != src.rules_.size(); ++i) {
    auto rule = src.rules_[i];
    rule.from_stop_ = locations[rule.from_stop_];
    rule.to_stop_ = locations[rule.to_stop_];
    auto const [from, to] = representatives[i];
    if (rule.from_trip_ != no_trip) {
      rule.from_trip_ = map_trip(rule.from_trip_, from);
    }
    if (rule.to_trip_ != no_trip) {
      rule.to_trip_ = map_trip(rule.to_trip_, to);
    }
    if (rule.from_stop_ == no_location || rule.to_stop_ == no_location ||
        (rule.from_trip_ == no_trip && src.rules_[i].from_trip_ != no_trip) ||
        (rule.to_trip_ == no_trip && src.rules_[i].to_trip_ != no_trip)) {
      continue;
    }

    // Keep source order: Nigiri uses the rule index to break specificity ties.
    remapped[i] = n::transfer_rule_idx_t{dst.rules_.size()};
    dst.rules_.push_back(rule);
    if (rule.is_qualified()) {
      dst.to_stops_.push_back({rule.from_stop_, rule.to_stop_});
      dst.from_stops_.push_back({rule.to_stop_, rule.from_stop_});
    }
  }

  for (auto const& entry : src.trip_rules_) {
    auto const trip = trips[entry.qualifier_];
    auto const rule = remapped[entry.side_.rule()];
    if (trip != no_trip && rule != no_rule) {
      dst.trip_rules_.push_back(
          {trip, locations[entry.root_], {rule, entry.side_.ev_type()}});
      dst.trip_has_rule_.set(trip);
    }
  }
  std::ranges::sort(dst.trip_rules_);
  for (auto const& entry : src.route_rules_) {
    if (auto const rule = remapped[entry.side_.rule()]; rule != no_rule) {
      dst.route_rules_.push_back({entry.qualifier_,
                                  locations[entry.root_],
                                  {rule, entry.side_.ev_type()}});
      auto const [source, route] = entry.qualifier_;
      for (auto const trip : out.route_ids_[source].route_id_trips_[route]) {
        dst.trip_has_rule_.set(trip);
      }
    }
  }
  for (auto const& [stop, side] : src.stop_rules_) {
    if (auto const rule = remapped[side.rule()]; rule != no_rule) {
      dst.stop_rules_.push_back({locations[stop], {rule, side.ev_type()}});
    }
  }
  utl::erase_duplicates(dst.from_stops_);
  utl::erase_duplicates(dst.to_stops_);
  return src.rules_.size() - dst.rules_.size();
}

}  // namespace

crop_box parse_crop_box(std::string_view s) {
  auto const [min_lat, min_lon, max_lat, max_lon] = coordinates<4>(s);
  return checked_box({min_lat, min_lon, max_lat, max_lon});
}

crop_box parse_crop_box(std::string_view min, std::string_view max) {
  auto const [min_lat, max_lon] = coordinates<2>(min);
  auto const [max_lat, min_lon] = coordinates<2>(max);
  return checked_box({min_lat, min_lon, max_lat, max_lon});
}

std::optional<n::interval<n::unixtime_t>> parse_crop_window(
    std::optional<std::string_view> start,
    std::optional<std::string_view> end) {
  if (!start && !end) {
    return std::nullopt;
  }
  if (!start || !end) {
    throw std::invalid_argument{"start and end must both be specified"};
  }
  auto const from = parse_timestamp(*start);
  auto const to = parse_timestamp(*end);
  if (from >= to) {
    throw std::invalid_argument{"start must precede end"};
  }
  auto const first = date::floor<std::chrono::minutes>(from);
  auto const last = date::floor<std::chrono::minutes>(to);
  if (!std::in_range<n::i32_minutes::rep>(first.time_since_epoch().count()) ||
      !std::in_range<n::i32_minutes::rep>(last.time_since_epoch().count())) {
    throw std::invalid_argument{"extract timestamp out of range"};
  }
  return n::interval<n::unixtime_t>{
      std::chrono::time_point_cast<n::i32_minutes>(first),
      std::chrono::time_point_cast<n::i32_minutes>(last)};
}

n::timetable crop(n::timetable const& tt,
                  crop_options const& opts,
                  crop_stats* stats) {
  if (opts.boxes_.empty() || !std::isfinite(opts.buffer_m_) ||
      opts.buffer_m_ < 0 ||
      (opts.window_ && opts.window_->from_ > opts.window_->to_)) {
    throw std::invalid_argument{"invalid crop options"};
  }
  auto boxes = std::vector<geo::box>{};
  for (auto const& input : opts.boxes_) {
    auto const b = checked_box(input);
    auto box = geo::box{{b.min_lat_, b.min_lon_}, {b.max_lat_, b.max_lon_}};
    if (opts.buffer_m_ != 0.0) {
      box.extend(opts.buffer_m_);
    }
    boxes.push_back(box);
  }
  auto in_region = n::bitvec_map<n::location_idx_t>{};
  in_region.resize(tt.n_locations());
  for (auto l = n::location_idx_t{0U}; l != tt.n_locations(); ++l) {
    auto const pos = tt.locations_.coordinates_[l];
    in_region.set(
        l, n::is_special(l) || std::ranges::any_of(boxes, [&](auto const& b) {
             return b.overlaps(geo::box{pos, pos});
           }));
  }
  auto keep = in_region;
  auto const mask = traffic_mask(tt, opts);
  auto stop_times = std::uint64_t{0U};
  auto routes = n::vector_map<n::route_idx_t, route_slice>{};
  routes.resize(tt.n_routes());
  for (auto r = n::route_idx_t{0U}; r != tt.n_routes(); ++r) {
    auto const seq = tt.route_location_seq_[r];
    auto const inside = [&](auto const s) {
      return in_region.test(n::stop{s}.location_idx());
    };
    auto const first = std::find_if(begin(seq), end(seq), inside);
    auto const last = std::find_if(seq.rbegin(), seq.rend(), inside).base();
    if (last - first < 2) {
      continue;
    }
    auto const n_stops = static_cast<std::uint64_t>(last - first);
    auto& slice = routes[r];
    for (auto const t : tt.route_transport_ranges_[r]) {
      if ((tt.bitfields_[tt.transport_traffic_days_[t]] & mask).any()) {
        if (opts.max_stop_times_ &&
            (n_stops > *opts.max_stop_times_ ||
             stop_times > *opts.max_stop_times_ - n_stops)) {
          throw crop_budget_exceeded{
              "extract exceeds the stop time budget: use smaller boxes or a "
              "shorter time window, or raise 'extract_max_stop_times' in "
              "config.yml"};
        }
        stop_times += n_stops;
        slice.transports_.push_back(t);
      }
    }
    if (!slice.transports_.empty()) {
      slice.stops_ = {static_cast<n::stop_idx_t>(first - begin(seq)),
                      static_cast<n::stop_idx_t>(last - begin(seq))};
      for (auto it = first; it != last; ++it) {
        keep.set(n::stop{*it}.location_idx());
      }
    }
  }

  auto const no_location = n::location_idx_t::invalid();
  for (auto l = n::location_idx_t{0U}; l != tt.n_locations(); ++l) {
    if (keep.test(l)) {
      for (auto p = tt.locations_.parents_[l];
           p != no_location && !keep.test(p); p = tt.locations_.parents_[p]) {
        keep.set(p);
      }
    }
  }

  auto out = n::timetable{};
  auto ctx = nl::import_context{out};
  auto drops = crop_stats{.stop_times_ = stop_times,
                          .transfer_rules_dropped_ = 0U,
                          .flex_areas_dropped_ = tt.flex_area_id_.size(),
                          .fare_join_rules_dropped_ = 0U};
  out.date_range_ = tt.date_range_;
  out.timezones_ = tt.timezones_;
  out.src_end_date_ = tt.src_end_date_;
  out.n_sources_ = tt.n_sources_;
  out.categories_ = tt.categories_;
  out.route_ids_ = tt.route_ids_;
  // Keep timetable::dbg usable without exporting importer paths.
  auto const redacted_source = out.register_source_file("<extract>");
  out.attributes_ = tt.attributes_;
  out.attribute_combinations_ = tt.attribute_combinations_;
  out.providers_ = tt.providers_;
  out.provider_id_to_idx_ = tt.provider_id_to_idx_;
  out.profiles_ = tt.profiles_;
  out.fares_ = tt.fares_;
  for (auto& f : out.fares_) {
    drops.fare_join_rules_dropped_ += f.fare_leg_join_rules_.size();
    f.fare_leg_join_rules_ = {};
  }
  out.areas_ = tt.areas_;
  out.strings_ = tt.strings_;
  out.translations_ = tt.translations_;
  out.translation_language_ = tt.translation_language_;
  out.translation_has_international_ = tt.translation_has_international_;
  out.languages_ = tt.languages_;
  out.ticketing_links_ = tt.ticketing_links_;
  nl::register_bitfield(out, ctx, n::bitfield{});

  auto locations = n::vector_map<n::location_idx_t, n::location_idx_t>{};
  locations.resize(tt.n_locations(), no_location);
  for (auto l = n::location_idx_t{0U}; l != tt.n_locations(); ++l) {
    if (keep.test(l)) {
      locations[l] = nl::register_location(out, ctx, nl::location{tt, l});
    }
  }

  auto transports = n::vector_map<n::transport_idx_t, transport_mapping>{};
  transports.resize(tt.transport_route_.size());
  auto trips = n::vector_map<n::trip_idx_t, n::trip_idx_t>{};
  trips.resize(tt.n_trips(), n::trip_idx_t::invalid());
  auto merged = n::vector_map<n::merged_trips_idx_t, n::merged_trips_idx_t>{};
  merged.resize(tt.merged_trips_.size(), n::merged_trips_idx_t::invalid());
  auto const remap_merged = [&](n::merged_trips_idx_t const m) {
    if (merged[m] == n::merged_trips_idx_t::invalid()) {
      auto ids = n::basic_string<n::trip_idx_t>{};
      for (auto const old : tt.merged_trips_[m]) {
        if (trips[old] == n::trip_idx_t::invalid()) {
          trips[old] = n::trip_idx_t{out.n_trips()};
          out.trip_id_strings_.emplace_back(tt.trip_id_strings_[old]);
          out.trip_id_src_.push_back(tt.trip_id_src_[old]);
          out.trip_route_id_.push_back(tt.trip_route_id_[old]);
          out.trip_debug_.push_back({redacted_source, 0U, 0U});
          out.trip_short_names_.push_back(tt.trip_short_names_[old]);
          out.trip_display_names_.push_back(tt.trip_display_names_[old]);
          ctx.trip_ticketing_identifier_.emplace_back(
              get_bucket(tt.trip_ticketing_identifier_, old));
          ctx.trip_transport_ranges_.emplace_back_empty();
        }
        ids.push_back(trips[old]);
      }
      merged[m] = out.register_merged_trip(ids);
    }
    return merged[m];
  };

  auto location_routes = n::paged_vecvec<n::location_idx_t, n::route_idx_t>{};
  location_routes.resize(out.n_locations());
  for (auto r = n::route_idx_t{0U}; r != tt.n_routes(); ++r) {
    auto const& slice = routes[r];
    if (slice.transports_.empty()) {
      continue;
    }
    auto const first = slice.stops_.from_;
    auto const last = slice.stops_.to_;
    auto const last_stop = static_cast<n::stop_idx_t>(last - 1U);
    auto seq = n::basic_string<n::stop::value_type>{};
    for (auto s = first; s != last; ++s) {
      auto const stop = n::stop{tt.route_location_seq_[r][s]};
      seq.push_back(stop.with_location(locations[stop.location_idx()]).value());
    }
    auto flags = std::array<n::bitvec, n::kNumRouteFlags>{};
    for (auto f = 0U; f != n::kNumRouteFlags; ++f) {
      auto const all = tt.route_flags_[f].test(to_idx(r) * 2U);
      auto const per_section = tt.route_flags_per_section_[f][r];
      flags[f].resize(last - first - 1U);
      for (auto s = first; s != last - 1U; ++s) {
        flags[f].set(s - first,
                     all || (!per_section.empty() && per_section[s]));
      }
    }
    auto const route = out.register_route(
        seq, section_slice(tt.route_section_clasz_[r], first, last - 1U),
        flags);
    for (auto const s : seq) {
      auto list = location_routes[n::stop{s}.location_idx()];
      if (list.empty() || list.back() != route) {
        list.push_back(route);
      }
    }
    auto route_days = n::bitfield{};
    for (auto const t : slice.transports_) {
      transports[t] = {out.next_transport_idx(), slice.stops_};
      auto const days = tt.bitfields_[tt.transport_traffic_days_[t]] & mask;
      auto const max_day =
          tt.event_mam(r, t, last_stop, n::event_type::kArr).days();
      for (auto d = 0; d <= max_day; ++d) {
        route_days |= days << static_cast<unsigned>(d);
      }
      auto ids =
          section_slice(tt.transport_to_trip_section_[t], first, last - 1U);
      for (auto& m : ids) {
        m = remap_merged(m);
      }
      nl::add_transport(
          out, ctx,
          {.bitfield_idx_ = nl::register_bitfield(out, ctx, days),
           .route_idx_ = route,
           .first_dep_offset_ = tt.transport_first_dep_offset_[t],
           .external_trip_ids_ = ids,
           .section_attributes_ = section_slice(
               tt.transport_section_attributes_[t], first, last - 1U),
           .section_providers_ = section_slice(
               tt.transport_section_providers_[t], first, last - 1U),
           .section_directions_ = section_slice(
               tt.transport_section_directions_[t], first, last - 1U)});
    }
    out.finish_route();
    out.route_traffic_days_.push_back(
        nl::register_bitfield(out, ctx, route_days));
    auto const begin = ctx.route_stop_times_.size();
    for (auto s = first; s != last_stop; ++s) {
      for (auto const t : slice.transports_) {
        ctx.route_stop_times_.push_back(
            tt.event_mam(r, t, s, n::event_type::kDep));
      }
      for (auto const t : slice.transports_) {
        ctx.route_stop_times_.push_back(tt.event_mam(
            r, t, static_cast<n::stop_idx_t>(s + 1U), n::event_type::kArr));
      }
    }
    ctx.route_stop_time_ranges_.emplace_back(begin,
                                             ctx.route_stop_times_.size());
  }
  out.location_routes_ = cista::raw::make_vecvec(location_routes);
  nl::compress_stop_times(out, ctx);

  auto original_trips = n::vector_map<n::trip_idx_t, n::trip_idx_t>{};
  original_trips.resize(out.n_trips());
  for (auto const old : tt.trip_id_to_idx_) {
    if (auto const trip = trips[old]; trip != n::trip_idx_t::invalid()) {
      original_trips[trip] = old;
      out.trip_id_to_idx_.push_back(trip);
    }
  }
  auto const remap_trip = [&](n::trip_idx_t t) {
    return t == n::trip_idx_t::invalid() ? t : trips[t];
  };
  out.trip_direction_id_.resize(out.n_trips());
  out.trip_ticketing_unavailable_.resize(out.n_trips());
  for (auto trip = n::trip_idx_t{0U}; trip != out.n_trips(); ++trip) {
    auto const old = original_trips[trip];
    auto fully_kept = true;
    for (auto const [t, stops] : tt.trip_transport_ranges_[old]) {
      auto const [new_t, slice] = transports[t];
      if (new_t == n::transport_idx_t::invalid()) {
        continue;
      }
      auto const from = std::max(stops.from_, slice.from_);
      auto const to = std::min(stops.to_, slice.to_);
      if (to - from >= 2) {
        ctx.trip_transport_ranges_[trip].emplace_back(n::transport_range_t{
            new_t,
            {static_cast<n::stop_idx_t>(from - slice.from_),
             static_cast<n::stop_idx_t>(to - slice.from_)}});
        fully_kept &= from == stops.from_ && to == stops.to_;
      }
    }
    auto const seq = get_bucket(tt.trip_stop_seq_numbers_, old);
    ctx.trip_stop_seq_numbers_.emplace_back(ctx.trip_stop_seq_numbers_cache_,
                                            fully_kept ? seq : decltype(seq){});
    out.trip_direction_id_.set(trip,
                               to_idx(old) < tt.trip_direction_id_.size() &&
                                   tt.trip_direction_id_.test(old));
    out.trip_ticketing_unavailable_.set(
        trip, to_idx(old) < tt.trip_ticketing_unavailable_.size() &&
                  tt.trip_ticketing_unavailable_.test(old));
  }
  out.trip_stop_seq_numbers_ =
      n::make_sparse_vecvec(std::move(ctx.trip_stop_seq_numbers_));
  out.trip_transport_ranges_ =
      n::make_sparse_vecvec(ctx.trip_transport_ranges_);
  out.trip_ticketing_identifier_ =
      n::make_sparse_vecvec(ctx.trip_ticketing_identifier_);
  for (auto src = n::source_idx_t{0U}; src != tt.route_ids_.size(); ++src) {
    auto remapped = n::vecvec<n::route_id_idx_t, n::trip_idx_t>{};
    for (auto const bucket : tt.route_ids_[src].route_id_trips_) {
      auto ids = n::basic_string<n::trip_idx_t>{};
      for (auto const old : bucket) {
        if (auto const trip = remap_trip(old);
            trip != n::trip_idx_t::invalid()) {
          ids.push_back(trip);
        }
      }
      remapped.emplace_back(ids);
    }
    out.route_ids_[src].route_id_trips_ = std::move(remapped);
  }

  auto const& loc = tt.locations_;
  auto& dst = out.locations_;
  auto const remap_location = [&](n::location_idx_t l) {
    return l == no_location ? l : locations[l];
  };
  auto const copy_footpaths = [&](auto const& src, auto& dest, auto const l) {
    if (!src.empty()) {
      auto paths = std::vector<n::footpath>{};
      for (auto const& fp : src[l]) {
        if (auto const target = remap_location(fp.target());
            target != no_location) {
          paths.emplace_back(target, fp.duration());
        }
      }
      dest.emplace_back(paths);
    }
  };
  dst.ticketing_unavailable_.resize(out.n_locations());
  out.location_location_groups_ =
      decltype(out.location_location_groups_)::with_default({});
  out.location_location_groups_.resize(out.n_locations());
  for (auto l = n::location_idx_t{0U}; l != tt.n_locations(); ++l) {
    auto const idx = locations[l];
    if (idx == no_location) {
      continue;
    }
    dst.preferred_transfers_.emplace_back();
    dst.parents_[idx] = remap_location(loc.parents_[l]);
    for (auto const c : get_bucket(loc.children_, l)) {
      if (auto const child = locations[c]; child != no_location) {
        ctx.children_[idx].push_back(child);
      }
    }
    for (auto const e : get_bucket(loc.equivalences_, l)) {
      if (auto const eq = locations[e]; eq != no_location) {
        ctx.equivalences_[idx].push_back(eq);
      }
    }
    for (auto p = n::profile_idx_t{0U}; p != n::kNProfiles; ++p) {
      copy_footpaths(loc.footpaths_out_[p], dst.footpaths_out_[p], l);
      copy_footpaths(loc.footpaths_in_[p], dst.footpaths_in_[p], l);
      copy_footpaths(tt.fwd_search_lb_graph_[p], out.fwd_search_lb_graph_[p],
                     l);
      copy_footpaths(tt.bwd_search_lb_graph_[p], out.bwd_search_lb_graph_[p],
                     l);
    }
    for (auto p : get_bucket(loc.preferred_transfers_, l)) {
      auto const from = remap_trip(p.from_trip_);
      auto const to = remap_trip(p.to_trip_);
      p.to_ = remap_location(p.to_);
      if (p.to_ == no_location ||
          (from == n::trip_idx_t::invalid() && p.from_trip_ != from) ||
          (to == n::trip_idx_t::invalid() && p.to_trip_ != to)) {
        continue;
      }
      p.from_trip_ = from;
      p.to_trip_ = to;
      dst.preferred_transfers_[idx].push_back(p);
    }
    ctx.location_areas_.emplace_back(get_bucket(tt.location_areas_, l));
    ctx.location_ticketing_identifier_.emplace_back(
        get_bucket(tt.location_ticketing_identifier_, l));
    dst.ticketing_unavailable_.set(
        idx, to_idx(l) < loc.ticketing_unavailable_.size() &&
                 loc.ticketing_unavailable_.test(l));
    auto const importance = loc.location_importance_[l];
    dst.location_importance_.push_back(importance);
    dst.max_importance_ = std::max(dst.max_importance_, importance);
    if (!dst.is_virt(idx)) {
      auto const pos = dst.coordinates_[idx].lnglat_float();
      dst.rtree_.insert(pos, pos, idx);
    }
  }
  dst.children_ = n::make_sparse_vecvec(ctx.children_);
  dst.equivalences_ = cista::raw::make_vecvec(ctx.equivalences_);
  out.location_areas_ = n::make_sparse_vecvec(ctx.location_areas_);
  out.location_ticketing_identifier_ =
      n::make_sparse_vecvec(ctx.location_ticketing_identifier_);
  drops.transfer_rules_dropped_ =
      copy_transfer_rules(tt, out, locations, trips);
  if (stats != nullptr) {
    *stats = drops;
  }
  return out;
}

}  // namespace motis
