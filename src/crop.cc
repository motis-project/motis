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

template <typename Vec, typename Idx>
void copy_entry(Vec const& from, Vec& to, Idx const old, Idx const idx) {
  if (to_idx(old) < from.size()) {
    if (to.size() < to_idx(idx)) {
      to.resize(to_idx(idx));
    }
    to.push_back(from[old]);
  }
}

template <typename Idx, typename Vec>
bool valid_idx(Idx const idx, Vec const& vec) {
  return idx != Idx::invalid() && to_idx(idx) < vec.size();
}

template <typename Idx, typename Vec>
void mark_used(Vec& used, Idx const idx) {
  if (valid_idx(idx, used)) {
    used[to_idx(idx)] = true;
  }
}

// Every string_idx_t field of the timetable. Flex and booking rules are
// never copied into an extract, but are listed so the walk stays complete.
template <typename Fn>
void for_each_string(n::timetable& tt, Fn&& fn) {
  for (auto& p : tt.providers_) {
    fn(p.id_);
  }
  for (auto& c : tt.categories_) {
    fn(c.id_);
  }
  for (auto& a : tt.areas_) {
    fn(a.id_);
    fn(a.name_);
  }
  for (auto& f : tt.fares_) {
    for (auto& s : f.leg_group_name_) {
      fn(s);
    }
    for (auto& m : f.fare_media_) {
      fn(m.name_);
    }
    for (auto products : f.fare_products_) {
      for (auto& p : products) {
        fn(p.name_);
        fn(p.currency_code_);
      }
    }
    for (auto& s : f.fare_product_id_) {
      fn(s);
    }
    for (auto& r : f.rider_categories_) {
      fn(r.name_);
      fn(r.eligibility_url_);
    }
    for (auto timeframes : f.timeframes_) {
      for (auto& t : timeframes) {
        fn(t.service_id_);
      }
    }
    for (auto& s : f.timeframe_id_) {
      fn(s);
    }
    for (auto& network : f.networks_) {
      fn(network.id_);
      fn(network.name_);
    }
    for (auto& s : f.area_set_ids_) {
      fn(s);
    }
  }
  for (auto ids : tt.location_ticketing_identifier_.data_) {
    for (auto& id : ids) {
      fn(id.second);
    }
  }
  for (auto ids : tt.trip_ticketing_identifier_.data_) {
    for (auto& id : ids) {
      fn(id);
    }
  }
  for (auto& s : tt.location_group_id_) {
    fn(s);
  }
  for (auto& s : tt.flex_area_id_) {
    fn(s);
  }
  for (auto& r : tt.booking_rules_) {
    fn(r.id_);
  }
}

// Every translation_idx_t field of the timetable (see for_each_string).
template <typename Fn>
void for_each_translation(n::timetable const& tt, Fn&& fn) {
  auto const each = [&](auto const& v) {
    for (auto const t : v) {
      fn(t);
    }
  };
  auto const& loc = tt.locations_;
  each(loc.names_);
  each(loc.platform_codes_);
  each(loc.stop_codes_);
  each(loc.descriptions_);
  for (auto const& c : tt.categories_) {
    fn(c.name_);
    fn(c.short_name_);
  }
  for (auto const& a : tt.attributes_) {
    fn(a.text_);
  }
  for (auto const& p : tt.providers_) {
    fn(p.name_);
    fn(p.url_);
    fn(p.fare_url_);
  }
  for (auto const& ids : tt.route_ids_) {
    each(ids.route_id_short_names_);
    each(ids.route_id_long_names_);
    each(ids.route_id_url_);
  }
  each(tt.trip_short_names_);
  each(tt.trip_display_names_);
  for (auto t = n::transport_idx_t{0U}; t != tt.transport_route_.size(); ++t) {
    each(tt.transport_section_directions_[t]);
  }
  each(tt.location_group_name_);
  each(tt.flex_area_name_);
  each(tt.flex_area_desc_);
  for (auto const& r : tt.booking_rules_) {
    fn(r.message_);
    fn(r.pickup_message_);
    fn(r.drop_off_message_);
    fn(r.phone_number_);
    fn(r.info_url_);
    fn(r.booking_url_);
  }
}

// Strip feed metadata that no retained trip, stop, or rule refers to, so an
// extract does not republish every route, agency, and fare table of the feed.
// Route ids and strings are compacted in order (lookups stay sorted); other
// records keep their index and lose their text.
void drop_unreferenced_metadata(n::timetable& out) {
  // Route ids, per source.
  auto used_routes = std::vector<std::vector<bool>>{};
  for (auto const& ids : out.route_ids_) {
    used_routes.emplace_back(ids.ids_.size(), false);
  }
  auto const use_route = [&](n::source_idx_t const src,
                             n::route_id_idx_t const r) {
    if (valid_idx(src, used_routes) && valid_idx(r, used_routes[to_idx(src)])) {
      used_routes[to_idx(src)][to_idx(r)] = true;
    }
  };
  auto used_sources = std::vector<bool>(out.fares_.size());
  for (auto t = n::trip_idx_t{0U}; t != out.n_trips(); ++t) {
    auto const src = out.trip_id_src_[t];
    use_route(src, out.trip_route_id_[t]);
    mark_used(used_sources, src);
  }
  for (auto const& rule : out.transfer_rules_.rules_) {
    use_route(rule.src_, rule.from_route_);
    use_route(rule.src_, rule.to_route_);
  }
  for (auto const& entry : out.transfer_rules_.route_rules_) {
    use_route(entry.qualifier_.first, entry.qualifier_.second);
  }
  auto& loc = out.locations_;
  for (auto l = n::location_idx_t{0U}; l != loc.preferred_transfers_.size();
       ++l) {
    for (auto const& p : loc.preferred_transfers_[l]) {
      use_route(loc.src_[l], p.from_route_);
      use_route(loc.src_[l], p.to_route_);
    }
  }

  auto route_map = std::vector<std::vector<n::route_id_idx_t>>{};
  for (auto src = n::source_idx_t{0U}; src != out.route_ids_.size(); ++src) {
    auto& ids = out.route_ids_[src];
    auto& map =
        route_map.emplace_back(ids.ids_.size(), n::route_id_idx_t::invalid());
    auto next = n::timetable::route_ids{};
    for (auto r = n::route_id_idx_t{0U}; r != ids.ids_.size(); ++r) {
      if (!used_routes[to_idx(src)][to_idx(r)]) {
        continue;
      }
      auto const idx = next.ids_.store(ids.ids_.get(r));
      map[to_idx(r)] = idx;
      copy_entry(ids.route_id_category_, next.route_id_category_, r, idx);
      copy_entry(ids.route_id_short_names_, next.route_id_short_names_, r, idx);
      copy_entry(ids.route_id_long_names_, next.route_id_long_names_, r, idx);
      copy_entry(ids.route_id_url_, next.route_id_url_, r, idx);
      copy_entry(ids.route_id_type_, next.route_id_type_, r, idx);
      copy_entry(ids.route_id_provider_, next.route_id_provider_, r, idx);
      copy_entry(ids.route_id_colors_, next.route_id_colors_, r, idx);
      copy_entry(ids.route_id_ticketing_link_, next.route_id_ticketing_link_, r,
                 idx);
      if (to_idx(r) < ids.route_id_trips_.size()) {
        next.route_id_trips_.emplace_back(ids.route_id_trips_[r]);
      } else {
        next.route_id_trips_.emplace_back(n::basic_string<n::trip_idx_t>{});
      }
    }
    ids = std::move(next);
  }
  auto const remap_route = [&](n::source_idx_t const src,
                               n::route_id_idx_t& r) {
    if (valid_idx(src, route_map) && valid_idx(r, route_map[to_idx(src)])) {
      r = route_map[to_idx(src)][to_idx(r)];
    }
  };
  for (auto t = n::trip_idx_t{0U}; t != out.n_trips(); ++t) {
    remap_route(out.trip_id_src_[t], out.trip_route_id_[t]);
  }
  for (auto& rule : out.transfer_rules_.rules_) {
    remap_route(rule.src_, rule.from_route_);
    remap_route(rule.src_, rule.to_route_);
  }
  for (auto& entry : out.transfer_rules_.route_rules_) {
    remap_route(entry.qualifier_.first, entry.qualifier_.second);
  }
  for (auto l = n::location_idx_t{0U}; l != loc.preferred_transfers_.size();
       ++l) {
    for (auto& p : loc.preferred_transfers_[l]) {
      remap_route(loc.src_[l], p.from_route_);
      remap_route(loc.src_[l], p.to_route_);
    }
  }

  // Fare tables apply to a whole feed: keep them only for feeds with trips.
  for (auto src = n::source_idx_t{0U}; src != out.fares_.size(); ++src) {
    auto& f = out.fares_[src];
    if (!used_sources[to_idx(src)]) {
      f = n::fares{};
      continue;
    }
    auto networks = decltype(f.route_networks_){};
    for (auto const& [r, network] : f.route_networks_) {
      if (valid_idx(src, route_map) && valid_idx(r, route_map[to_idx(src)]) &&
          route_map[to_idx(src)][to_idx(r)] != n::route_id_idx_t::invalid()) {
        networks.emplace(route_map[to_idx(src)][to_idx(r)], network);
      }
    }
    f.route_networks_ = std::move(networks);
  }

  // Providers, attributes, and areas keep their index; unused ones are blanked.
  auto used_providers = std::vector<bool>(out.providers_.size());
  auto const use_provider = [&](n::provider_idx_t const p) {
    mark_used(used_providers, p);
  };
  auto used_combinations =
      std::vector<bool>(out.attribute_combinations_.size());
  for (auto t = n::transport_idx_t{0U}; t != out.transport_route_.size(); ++t) {
    for (auto const p : out.transport_section_providers_[t]) {
      use_provider(p);
    }
    for (auto const c : out.transport_section_attributes_[t]) {
      mark_used(used_combinations, c);
    }
  }
  for (auto const& ids : out.route_ids_) {
    for (auto const p : ids.route_id_provider_) {
      use_provider(p);
    }
  }
  for (auto const ids : out.location_ticketing_identifier_.data_) {
    for (auto const& id : ids) {
      use_provider(id.first);
    }
  }
  auto used_attributes = std::vector<bool>(out.attributes_.size());
  for (auto c = n::attribute_combination_idx_t{0U};
       c != out.attribute_combinations_.size(); ++c) {
    if (used_combinations[to_idx(c)]) {
      for (auto const a : out.attribute_combinations_[c]) {
        mark_used(used_attributes, a);
      }
    }
  }
  for (auto a = n::attribute_idx_t{0U}; a != out.attributes_.size(); ++a) {
    if (!used_attributes[to_idx(a)]) {
      out.attributes_[a].code_ = n::string{};
      out.attributes_[a].text_ = n::kEmptyTranslation;
    }
  }
  auto used_areas = std::vector<bool>(out.areas_.size());
  auto const use_area = [&](n::area_idx_t const a) {
    mark_used(used_areas, a);
  };
  for (auto const areas : out.location_areas_.data_) {
    for (auto const a : areas) {
      use_area(a);
    }
  }
  for (auto const& f : out.fares_) {
    for (auto const rules : f.fare_leg_rule_groups_) {
      for (auto const& rule : rules) {
        use_area(rule.from_area_);
        use_area(rule.to_area_);
      }
    }
    for (auto const areas : f.area_sets_) {
      for (auto const a : areas) {
        use_area(a);
      }
    }
    for (auto const a : f.concrete_from_areas_) {
      use_area(a);
    }
    for (auto const a : f.concrete_to_areas_) {
      use_area(a);
    }
  }

  auto const no_string = n::string_idx_t::invalid();
  for (auto p = n::provider_idx_t{0U}; p != out.providers_.size(); ++p) {
    if (!used_providers[to_idx(p)]) {
      auto& provider = out.providers_[p];
      provider.id_ = no_string;
      provider.name_ = provider.url_ = provider.fare_url_ =
          n::kEmptyTranslation;
    }
  }
  auto& lookup = out.provider_id_to_idx_;
  lookup.erase(std::remove_if(begin(lookup), end(lookup),
                              [&](n::provider_idx_t const p) {
                                return !valid_idx(p, used_providers) ||
                                       !used_providers[to_idx(p)];
                              }),
               end(lookup));
  for (auto a = n::area_idx_t{0U}; a != out.areas_.size(); ++a) {
    if (!used_areas[to_idx(a)]) {
      out.areas_[a].id_ = out.areas_[a].name_ = no_string;
    }
  }

  // Ticketing links: blank those no retained provider or route refers to.
  auto used_links = std::vector<bool>{};
  auto const use_link = [&](n::ticketing_link_idx_t const l) {
    if (l != n::ticketing_link_idx_t::invalid()) {
      if (used_links.size() <= to_idx(l)) {
        used_links.resize(to_idx(l) + 1U);
      }
      used_links[to_idx(l)] = true;
    }
  };
  for (auto p = n::provider_idx_t{0U}; p != out.providers_.size(); ++p) {
    if (used_providers[to_idx(p)]) {
      use_link(out.providers_[p].ticketing_link_);
    }
  }
  for (auto const& ids : out.route_ids_) {
    for (auto const l : ids.route_id_ticketing_link_) {
      use_link(l);
    }
  }
  auto const blank_links = [&](auto& links) {
    auto next = std::decay_t<decltype(links)>{};
    for (auto l = n::ticketing_link_idx_t{0U}; l != links.size(); ++l) {
      next.emplace_back(to_idx(l) < used_links.size() && used_links[to_idx(l)]
                            ? links[l].view()
                            : std::string_view{});
    }
    links = std::move(next);
  };
  blank_links(out.ticketing_links_.web_);
  blank_links(out.ticketing_links_.andoid_);
  blank_links(out.ticketing_links_.ios_);

  // Strings: compact to those still referenced. Blanked providers and areas
  // point to the empty string afterwards; other invalid indices stay invalid.
  auto used_strings = std::vector<bool>(out.strings_.size());
  for_each_string(out,
                  [&](n::string_idx_t const s) { mark_used(used_strings, s); });
  auto strings = n::string_store<n::string_idx_t>{};
  auto string_map =
      std::vector<n::string_idx_t>(out.strings_.size(), no_string);
  for (auto s = n::string_idx_t{0U}; s != out.strings_.size(); ++s) {
    if (used_strings[to_idx(s)]) {
      string_map[to_idx(s)] = strings.store(out.strings_.get(s));
    }
  }
  for_each_string(out, [&](n::string_idx_t& s) {
    if (valid_idx(s, string_map)) {
      s = string_map[to_idx(s)];
    }
  });
  auto const empty = strings.store("");
  for (auto p = n::provider_idx_t{0U}; p != out.providers_.size(); ++p) {
    if (!used_providers[to_idx(p)]) {
      out.providers_[p].id_ = empty;
    }
  }
  for (auto a = n::area_idx_t{0U}; a != out.areas_.size(); ++a) {
    if (!used_areas[to_idx(a)]) {
      out.areas_[a].id_ = out.areas_[a].name_ = empty;
    }
  }
  out.strings_ = std::move(strings);
  std::ranges::sort(
      lookup, [&](n::provider_idx_t const a, n::provider_idx_t const b) {
        return std::tie(out.providers_[a].src_, out.providers_[a].id_) <
               std::tie(out.providers_[b].src_, out.providers_[b].id_);
      });

  // Translations keep their index; unreferenced ones become empty.
  auto used_translations = std::vector<bool>(out.translations_.size());
  used_translations[to_idx(n::kEmptyTranslation)] = true;
  for_each_translation(out, [&](n::translation_idx_t const t) {
    mark_used(used_translations, t);
  });
  auto translations = decltype(out.translations_){};
  auto languages =
      decltype(out.translation_language_)::with_default({n::kDefaultLang});
  for (auto t = n::translation_idx_t{0U}; t != out.translations_.size(); ++t) {
    if (used_translations[to_idx(t)]) {
      auto texts = std::vector<std::string_view>{};
      for (auto const text : out.translations_[t]) {
        texts.push_back(text.view());
      }
      translations.emplace_back(texts);
      languages.emplace_back(out.translation_language_[t]);
    } else {
      translations.emplace_back(std::initializer_list<std::string_view>{""});
      languages.emplace_back({n::kDefaultLang});
      if (to_idx(t) < out.translation_has_international_.size()) {
        out.translation_has_international_.set(t, false);
      }
    }
  }
  out.translations_ = std::move(translations);
  out.translation_language_ = std::move(languages);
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
  auto kept_locations = in_region;
  auto const mask = traffic_mask(tt, opts);
  auto stop_times = std::uint64_t{0U};
  auto routes = n::vector_map<n::route_idx_t, route_slice>{};
  routes.resize(tt.n_routes());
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
    auto& slice = routes[r];
    for (auto const t : tt.route_transport_ranges_[r]) {
      if ((tt.bitfields_[tt.transport_traffic_days_[t]] & mask).any()) {
        if (opts.max_retained_stop_times_ &&
            (n_stops > *opts.max_retained_stop_times_ ||
             stop_times > *opts.max_retained_stop_times_ - n_stops)) {
          throw crop_budget_exceeded{
              "extract exceeds the stop time budget: use smaller boxes or a "
              "shorter time window, or raise "
              "'extract_max_retained_stop_times' in config.yml"};
        }
        stop_times += n_stops;
        slice.transports_.push_back(t);
      }
    }
    if (!slice.transports_.empty()) {
      slice.stops_ = {
          static_cast<n::stop_idx_t>(first_in_region - begin(stop_seq)),
          static_cast<n::stop_idx_t>(end_in_region - begin(stop_seq))};
      for (auto it = first_in_region; it != end_in_region; ++it) {
        kept_locations.set(n::stop{*it}.location_idx());
      }
    }
  }

  auto const no_location = n::location_idx_t::invalid();
  for (auto l = n::location_idx_t{0U}; l != tt.n_locations(); ++l) {
    if (kept_locations.test(l)) {
      for (auto p = tt.locations_.parents_[l];
           p != no_location && !kept_locations.test(p);
           p = tt.locations_.parents_[p]) {
        kept_locations.set(p);
      }
    }
  }

  auto out = n::timetable{};
  auto ctx = nl::import_context{out};
  auto result_stats = crop_stats{.stop_times_ = stop_times,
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
    result_stats.fare_join_rules_dropped_ += f.fare_leg_join_rules_.size();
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
    if (kept_locations.test(l)) {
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
  result_stats.transfer_rules_dropped_ =
      copy_transfer_rules(tt, out, locations, trips);
  drop_unreferenced_metadata(out);
  if (stats != nullptr) {
    *stats = result_stats;
  }
  return out;
}

}  // namespace motis
