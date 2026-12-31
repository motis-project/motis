#include "motis/crop.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <span>
#include <sstream>
#include <string>
#include <utility>

#include "cista/containers/vecvec.h"
#include "date/date.h"

#include "geo/box.h"

#include "nigiri/loader/compress_stop_times.h"
#include "nigiri/loader/import_context.h"
#include "nigiri/loader/register.h"
#include "nigiri/common/sparse_vecvec.h"
#include "nigiri/footpath.h"
#include "nigiri/special_stations.h"
#include "nigiri/stop.h"
#include "nigiri/timetable.h"

#include "motis/crop_metadata.h"
#include "motis/crop_transfer_rules.h"

namespace motis {
namespace n = nigiri;
namespace nl = nigiri::loader;

namespace {

bool is_valid_box(crop_box const& b) {
  return -90 <= b.min_lat_ && b.min_lat_ < b.max_lat_ && b.max_lat_ <= 90 &&
         -180 <= b.min_lon_ && b.min_lon_ < b.max_lon_ && b.max_lon_ <= 180;
}

template <std::size_t N>
std::array<double, N> parse_coordinates(std::string_view s) {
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
  if (!is_valid_box(b)) {
    throw std::invalid_argument{"invalid or inverted bounding box"};
  }
  return b;
}

// Accept only RFC 3339 offsets (+hh:mm) within real-world bounds.
bool valid_utc_offset(std::string_view s) {
  if (s.size() < 6) {
    return false;
  }
  auto const offset = s.substr(s.size() - 6);
  auto const digit = [](char const c) { return c >= '0' && c <= '9'; };
  if ((offset[0] != '+' && offset[0] != '-') || offset[3] != ':' ||
      !digit(offset[1]) || !digit(offset[2]) || !digit(offset[4]) ||
      !digit(offset[5])) {
    return false;
  }
  auto const hours = (offset[1] - '0') * 10 + (offset[2] - '0');
  auto const minutes = (offset[4] - '0') * 10 + (offset[5] - '0');
  return minutes < 60 && hours * 60 + minutes <= 14 * 60;
}

date::sys_seconds parse_timestamp(std::string_view s) {
  for (auto const* fmt : {"%FT%T%Ez", "%FT%TZ", "%FT%T"}) {
    auto in = std::istringstream{std::string{s}};
    auto t = date::sys_seconds{};
    if ((in >> date::parse(fmt, t)) &&
        in.peek() == std::char_traits<char>::eof()) {
      if (fmt == std::string_view{"%FT%T%Ez"} && !valid_utc_offset(s)) {
        throw std::invalid_argument{"invalid extract timestamp"};
      }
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

constexpr auto kNoLocation = n::location_idx_t::invalid();

struct crop_selection {
  n::bitfield mask_;
  n::bitvec_map<n::location_idx_t> locations_;
  n::vector_map<n::route_idx_t, route_slice> routes_;
  std::uint64_t stop_times_{};
};

n::bitvec_map<n::location_idx_t> locations_in_region(n::timetable const& tt,
                                                     crop_options const& opts) {
  auto boxes = std::vector<geo::box>{};
  for (auto const& input : opts.boxes_) {
    auto const b = checked_box(input);
    boxes.emplace_back(
        geo::box{{b.min_lat_, b.min_lon_}, {b.max_lat_, b.max_lon_}});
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
  return in_region;
}

void include_parent_locations(
    n::timetable const& tt, n::bitvec_map<n::location_idx_t>& kept_locations) {
  for (auto l = n::location_idx_t{0U}; l != tt.n_locations(); ++l) {
    if (kept_locations.test(l)) {
      for (auto p = tt.locations_.parents_[l];
           p != kNoLocation && !kept_locations.test(p);
           p = tt.locations_.parents_[p]) {
        kept_locations.set(p);
      }
    }
  }
}

crop_selection select_routes(n::timetable const& tt, crop_options const& opts) {
  auto const in_region = locations_in_region(tt, opts);
  auto const limit = opts.max_retained_stop_times_;
  auto selection = crop_selection{
      .mask_ = traffic_mask(tt, opts), .locations_ = in_region, .routes_ = {}};
  selection.routes_.resize(tt.n_routes());
  for (auto r = n::route_idx_t{0U}; r != tt.n_routes(); ++r) {
    auto const stop_seq = tt.route_location_seq_[r];
    auto const is_in_region = [&](auto const s) {
      return in_region.test(n::stop{s}.location_idx());
    };
    auto const first_in_region =
        std::find_if(begin(stop_seq), end(stop_seq), is_in_region);
    auto const end_in_region =
        std::find_if(stop_seq.rbegin(), stop_seq.rend(), is_in_region).base();
    if (end_in_region - first_in_region < 2) {
      continue;
    }
    auto const n_stops =
        static_cast<std::uint64_t>(end_in_region - first_in_region);
    auto& slice = selection.routes_[r];
    for (auto const t : tt.route_transport_ranges_[r]) {
      auto const& days = tt.bitfields_[tt.transport_traffic_days_[t]];
      if (!(days & selection.mask_).any()) {
        continue;
      }
      if (limit &&
          (n_stops > *limit || selection.stop_times_ > *limit - n_stops)) {
        throw crop_budget_exceeded{
            "extract exceeds the stop time budget: use smaller boxes or a "
            "shorter time window, or raise "
            "'extract_max_retained_stop_times' in config.yml"};
      }
      selection.stop_times_ += n_stops;
      slice.transports_.push_back(t);
    }
    if (!slice.transports_.empty()) {
      slice.stops_ = {
          static_cast<n::stop_idx_t>(first_in_region - begin(stop_seq)),
          static_cast<n::stop_idx_t>(end_in_region - begin(stop_seq))};
      for (auto it = first_in_region; it != end_in_region; ++it) {
        selection.locations_.set(n::stop{*it}.location_idx());
      }
    }
  }
  include_parent_locations(tt, selection.locations_);
  return selection;
}

void copy_timetable_metadata(n::timetable const& tt,
                             n::timetable& out,
                             crop_stats& stats) {
  out.date_range_ = tt.date_range_;
  out.timezones_ = tt.timezones_;
  out.src_end_date_ = tt.src_end_date_;
  out.n_sources_ = tt.n_sources_;
  out.categories_ = tt.categories_;
  out.route_ids_ = tt.route_ids_;
  out.attributes_ = tt.attributes_;
  out.attribute_combinations_ = tt.attribute_combinations_;
  out.providers_ = tt.providers_;
  out.provider_id_to_idx_ = tt.provider_id_to_idx_;
  out.profiles_ = tt.profiles_;
  out.fares_ = tt.fares_;
  for (auto& f : out.fares_) {
    stats.fare_join_rules_dropped_ += f.fare_leg_join_rules_.size();
    f.fare_leg_join_rules_ = {};
  }
  out.areas_ = tt.areas_;
  out.strings_ = tt.strings_;
  out.translations_ = tt.translations_;
  out.translation_language_ = tt.translation_language_;
  out.translation_has_international_ = tt.translation_has_international_;
  out.languages_ = tt.languages_;
  out.ticketing_links_ = tt.ticketing_links_;
}

struct crop_mapping {
  n::trip_idx_t remap_trip(n::trip_idx_t const t) const {
    return t == n::trip_idx_t::invalid() ? t : trips_[t];
  }

  n::location_idx_t remap_location(n::location_idx_t const l) const {
    return l == kNoLocation ? l : locations_[l];
  }

  n::vector_map<n::location_idx_t, n::location_idx_t> locations_;
  n::vector_map<n::transport_idx_t, transport_mapping> transports_;
  n::vector_map<n::trip_idx_t, n::trip_idx_t> trips_;
};

n::route_idx_t register_route(
    n::timetable const& tt,
    n::timetable& out,
    n::route_idx_t const r,
    n::interval<n::stop_idx_t> const stops,
    crop_mapping const& mapping,
    n::paged_vecvec<n::location_idx_t, n::route_idx_t>& location_routes) {
  auto const [first, last] = stops;
  auto seq = n::basic_string<n::stop::value_type>{};
  for (auto s = first; s != last; ++s) {
    auto const stop = n::stop{tt.route_location_seq_[r][s]};
    seq.push_back(
        stop.with_location(mapping.locations_[stop.location_idx()]).value());
  }
  auto flags = std::array<n::bitvec, n::kNumRouteFlags>{};
  for (auto f = 0U; f != n::kNumRouteFlags; ++f) {
    auto const all = tt.route_flags_[f].test(to_idx(r) * 2U);
    auto const per_section = tt.route_flags_per_section_[f][r];
    flags[f].resize(last - first - 1U);
    for (auto s = first; s != last - 1U; ++s) {
      flags[f].set(s - first, all || (!per_section.empty() && per_section[s]));
    }
  }
  auto const route = out.register_route(
      seq, section_slice(tt.route_section_clasz_[r], first, last - 1U), flags);
  for (auto const s : seq) {
    auto list = location_routes[n::stop{s}.location_idx()];
    if (list.empty() || list.back() != route) {
      list.push_back(route);
    }
  }
  return route;
}

void copy_stop_times(n::timetable const& tt,
                     nl::import_context& ctx,
                     n::route_idx_t const r,
                     route_slice const& slice) {
  auto const last_stop = static_cast<n::stop_idx_t>(slice.stops_.to_ - 1U);
  auto const begin = ctx.route_stop_times_.size();
  for (auto s = slice.stops_.from_; s != last_stop; ++s) {
    for (auto const t : slice.transports_) {
      ctx.route_stop_times_.push_back(
          tt.event_mam(r, t, s, n::event_type::kDep));
    }
    for (auto const t : slice.transports_) {
      ctx.route_stop_times_.push_back(tt.event_mam(
          r, t, static_cast<n::stop_idx_t>(s + 1U), n::event_type::kArr));
    }
  }
  ctx.route_stop_time_ranges_.emplace_back(begin, ctx.route_stop_times_.size());
}

struct merged_trip_mapper {
  n::merged_trips_idx_t remap(n::merged_trips_idx_t const id) {
    auto& mapped = merged_[id];
    if (mapped != n::merged_trips_idx_t::invalid()) {
      return mapped;
    }
    auto ids = n::basic_string<n::trip_idx_t>{};
    for (auto const old_trip : tt_.merged_trips_[id]) {
      auto& trip = trips_[old_trip];
      if (trip == n::trip_idx_t::invalid()) {
        trip = n::trip_idx_t{out_.n_trips()};
        out_.trip_id_strings_.emplace_back(tt_.trip_id_strings_[old_trip]);
        out_.trip_id_src_.push_back(tt_.trip_id_src_[old_trip]);
        out_.trip_route_id_.push_back(tt_.trip_route_id_[old_trip]);
        out_.trip_debug_.push_back({redacted_source_, 0U, 0U});
        out_.trip_short_names_.push_back(tt_.trip_short_names_[old_trip]);
        out_.trip_display_names_.push_back(tt_.trip_display_names_[old_trip]);
        ctx_.trip_ticketing_identifier_.emplace_back(
            get_bucket(tt_.trip_ticketing_identifier_, old_trip));
        ctx_.trip_transport_ranges_.emplace_back_empty();
      }
      ids.push_back(trip);
    }
    mapped = out_.register_merged_trip(ids);
    return mapped;
  }

  n::timetable const& tt_;
  n::timetable& out_;
  nl::import_context& ctx_;
  n::vector_map<n::trip_idx_t, n::trip_idx_t>& trips_;
  // Keep timetable::dbg usable without exporting importer paths.
  n::source_file_idx_t const redacted_source_{
      out_.register_source_file("<extract>")};
  n::vector_map<n::merged_trips_idx_t, n::merged_trips_idx_t> merged_{
      tt_.merged_trips_.size(), n::merged_trips_idx_t::invalid()};
};

crop_mapping copy_routes(n::timetable const& tt,
                         n::timetable& out,
                         nl::import_context& ctx,
                         crop_selection const& selection) {
  auto mapping = crop_mapping{};
  auto& [locations, transports, trips] = mapping;
  locations.resize(tt.n_locations(), kNoLocation);
  for (auto l = n::location_idx_t{0U}; l != tt.n_locations(); ++l) {
    if (selection.locations_.test(l)) {
      locations[l] = nl::register_location(out, ctx, nl::location{tt, l});
    }
  }

  transports.resize(tt.transport_route_.size());
  trips.resize(tt.n_trips(), n::trip_idx_t::invalid());
  auto merged_trips = merged_trip_mapper{tt, out, ctx, trips};
  auto location_routes = n::paged_vecvec<n::location_idx_t, n::route_idx_t>{};
  location_routes.resize(out.n_locations());
  for (auto r = n::route_idx_t{0U}; r != tt.n_routes(); ++r) {
    auto const& slice = selection.routes_[r];
    if (slice.transports_.empty()) {
      continue;
    }
    auto const [first, last] = slice.stops_;
    auto const last_stop = static_cast<n::stop_idx_t>(last - 1U);
    auto const route =
        register_route(tt, out, r, slice.stops_, mapping, location_routes);
    auto route_days = n::bitfield{};
    for (auto const t : slice.transports_) {
      transports[t] = {out.next_transport_idx(), slice.stops_};
      auto const days =
          tt.bitfields_[tt.transport_traffic_days_[t]] & selection.mask_;
      auto const max_day =
          tt.event_mam(r, t, last_stop, n::event_type::kArr).days();
      for (auto d = 0; d <= max_day; ++d) {
        route_days |= days << static_cast<unsigned>(d);
      }
      auto const sections = [&](auto const& values) {
        return section_slice(values[t], first, last_stop);
      };
      auto ids = sections(tt.transport_to_trip_section_);
      for (auto& id : ids) {
        id = merged_trips.remap(id);
      }
      nl::add_transport(
          out, ctx,
          {.bitfield_idx_ = nl::register_bitfield(out, ctx, days),
           .route_idx_ = route,
           .first_dep_offset_ = tt.transport_first_dep_offset_[t],
           .external_trip_ids_ = ids,
           .section_attributes_ = sections(tt.transport_section_attributes_),
           .section_providers_ = sections(tt.transport_section_providers_),
           .section_directions_ = sections(tt.transport_section_directions_)});
    }
    out.finish_route();
    out.route_traffic_days_.push_back(
        nl::register_bitfield(out, ctx, route_days));
    copy_stop_times(tt, ctx, r, slice);
  }
  out.location_routes_ = cista::raw::make_vecvec(location_routes);
  nl::compress_stop_times(out, ctx);
  return mapping;
}

void copy_trip_data(n::timetable const& tt,
                    n::timetable& out,
                    nl::import_context& ctx,
                    crop_mapping const& mapping) {
  auto original_trips = n::vector_map<n::trip_idx_t, n::trip_idx_t>{};
  original_trips.resize(out.n_trips());
  for (auto const old : tt.trip_id_to_idx_) {
    if (auto const trip = mapping.trips_[old];
        trip != n::trip_idx_t::invalid()) {
      original_trips[trip] = old;
      out.trip_id_to_idx_.push_back(trip);
    }
  }
  out.trip_direction_id_.resize(out.n_trips());
  out.trip_ticketing_unavailable_.resize(out.n_trips());
  for (auto trip = n::trip_idx_t{0U}; trip != out.n_trips(); ++trip) {
    auto const old = original_trips[trip];
    auto keep_stop_sequence = true;
    for (auto const [old_transport, trip_stops] :
         tt.trip_transport_ranges_[old]) {
      auto const [new_transport, route_stops] =
          mapping.transports_[old_transport];
      if (new_transport == n::transport_idx_t::invalid()) {
        continue;
      }
      auto const retained_stops = trip_stops.intersect(route_stops);
      if (retained_stops.size() < 2) {
        continue;
      }
      auto const relative_stops = retained_stops << route_stops.from_;
      ctx.trip_transport_ranges_[trip].emplace_back(
          n::transport_range_t{new_transport, relative_stops});
      keep_stop_sequence &= retained_stops == trip_stops;
    }
    auto const seq = get_bucket(tt.trip_stop_seq_numbers_, old);
    ctx.trip_stop_seq_numbers_.emplace_back(
        ctx.trip_stop_seq_numbers_cache_,
        keep_stop_sequence ? seq : decltype(seq){});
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
        if (auto const trip = mapping.remap_trip(old);
            trip != n::trip_idx_t::invalid()) {
          ids.push_back(trip);
        }
      }
      remapped.emplace_back(ids);
    }
    out.route_ids_[src].route_id_trips_ = std::move(remapped);
  }
}

void copy_preferred_transfers(n::timetable const& tt,
                              n::timetable& out,
                              crop_mapping const& mapping,
                              n::location_idx_t const l) {
  auto& transfers = out.locations_.preferred_transfers_;
  transfers.emplace_back();
  for (auto p : get_bucket(tt.locations_.preferred_transfers_, l)) {
    auto const from = mapping.remap_trip(p.from_trip_);
    auto const to = mapping.remap_trip(p.to_trip_);
    p.to_ = mapping.remap_location(p.to_);
    if (p.to_ == kNoLocation ||
        (from == n::trip_idx_t::invalid() && p.from_trip_ != from) ||
        (to == n::trip_idx_t::invalid() && p.to_trip_ != to)) {
      continue;
    }
    p.from_trip_ = from;
    p.to_trip_ = to;
    transfers[mapping.locations_[l]].push_back(p);
  }
}

void copy_location_data(n::timetable const& tt,
                        n::timetable& out,
                        nl::import_context& ctx,
                        crop_mapping const& mapping) {
  auto const& loc = tt.locations_;
  auto& dst = out.locations_;
  auto const copy_footpaths = [&](auto const& src, auto& dest, auto const l) {
    if (!src.empty()) {
      auto paths = std::vector<n::footpath>{};
      for (auto const& fp : src[l]) {
        if (auto const target = mapping.remap_location(fp.target());
            target != kNoLocation) {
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
    auto const idx = mapping.locations_[l];
    if (idx == kNoLocation) {
      continue;
    }
    dst.parents_[idx] = mapping.remap_location(loc.parents_[l]);
    auto const copy_locations = [&](auto const& src, auto& dest) {
      for (auto const old : get_bucket(src, l)) {
        if (auto const mapped = mapping.remap_location(old);
            mapped != kNoLocation) {
          dest[idx].push_back(mapped);
        }
      }
    };
    copy_locations(loc.children_, ctx.children_);
    copy_locations(loc.equivalences_, ctx.equivalences_);
    for (auto p = n::profile_idx_t{0U}; p != n::kNProfiles; ++p) {
      copy_footpaths(loc.footpaths_out_[p], dst.footpaths_out_[p], l);
      copy_footpaths(loc.footpaths_in_[p], dst.footpaths_in_[p], l);
      copy_footpaths(tt.fwd_search_lb_graph_[p], out.fwd_search_lb_graph_[p],
                     l);
      copy_footpaths(tt.bwd_search_lb_graph_[p], out.bwd_search_lb_graph_[p],
                     l);
    }
    copy_preferred_transfers(tt, out, mapping, l);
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
}

}  // namespace

crop_box parse_crop_box(std::string_view s) {
  auto const [min_lat, min_lon, max_lat, max_lon] = parse_coordinates<4>(s);
  return checked_box({min_lat, min_lon, max_lat, max_lon});
}

crop_box parse_crop_box(std::string_view min, std::string_view max) {
  auto const [min_lat, max_lon] = parse_coordinates<2>(min);
  auto const [max_lat, min_lon] = parse_coordinates<2>(max);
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
  if (opts.boxes_.empty() ||
      (opts.window_ && opts.window_->from_ > opts.window_->to_)) {
    throw std::invalid_argument{"invalid crop options"};
  }

  auto const selection = select_routes(tt, opts);
  auto out = n::timetable{};
  auto ctx = nl::import_context{out};
  auto result_stats = crop_stats{.stop_times_ = selection.stop_times_,
                                 .transfer_rules_dropped_ = 0U,
                                 .flex_areas_dropped_ = tt.flex_area_id_.size(),
                                 .fare_join_rules_dropped_ = 0U};
  copy_timetable_metadata(tt, out, result_stats);
  nl::register_bitfield(out, ctx, n::bitfield{});
  auto const mapping = copy_routes(tt, out, ctx, selection);
  copy_trip_data(tt, out, ctx, mapping);
  copy_location_data(tt, out, ctx, mapping);
  result_stats.transfer_rules_dropped_ =
      copy_transfer_rules(tt, out, mapping.locations_, mapping.trips_);
  drop_unreferenced_metadata(out);
  if (stats != nullptr) {
    *stats = result_stats;
  }
  return out;
}

}  // namespace motis
