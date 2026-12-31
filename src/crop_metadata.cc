#include "motis/crop_metadata.h"

#include <algorithm>
#include <initializer_list>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "utl/erase_if.h"
#include "utl/to_vec.h"

#include "nigiri/fares.h"
#include "nigiri/string_store.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace motis {
namespace n = nigiri;

namespace {

using route_id_map = std::vector<std::vector<n::route_id_idx_t>>;
constexpr auto kNoString = n::string_idx_t::invalid();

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

template <typename Fn>
void for_each_route_id(n::timetable& out, Fn&& fn) {
  for (auto t = n::trip_idx_t{0U}; t != out.n_trips(); ++t) {
    fn(out.trip_id_src_[t], out.trip_route_id_[t]);
  }
  for (auto& rule : out.transfer_rules_.rules_) {
    fn(rule.src_, rule.from_route_);
    fn(rule.src_, rule.to_route_);
  }
  for (auto& entry : out.transfer_rules_.route_rules_) {
    fn(entry.qualifier_.first, entry.qualifier_.second);
  }
  auto& loc = out.locations_;
  for (auto l = n::location_idx_t{0U}; l != loc.preferred_transfers_.size();
       ++l) {
    for (auto& p : loc.preferred_transfers_[l]) {
      fn(loc.src_[l], p.from_route_);
      fn(loc.src_[l], p.to_route_);
    }
  }
}

route_id_map compact_route_ids(n::timetable& out) {
  auto used_routes = std::vector<std::vector<bool>>{};
  for (auto const& ids : out.route_ids_) {
    used_routes.emplace_back(ids.ids_.size(), false);
  }
  for_each_route_id(out, [&](n::source_idx_t const src,
                             n::route_id_idx_t const r) {
    if (valid_idx(src, used_routes) && valid_idx(r, used_routes[to_idx(src)])) {
      used_routes[to_idx(src)][to_idx(r)] = true;
    }
  });

  auto route_map = route_id_map{};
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
  for_each_route_id(out, [&](n::source_idx_t const src, n::route_id_idx_t& r) {
    if (valid_idx(src, route_map) && valid_idx(r, route_map[to_idx(src)])) {
      r = route_map[to_idx(src)][to_idx(r)];
    }
  });
  return route_map;
}

void prune_fares(n::timetable& out, route_id_map const& route_map) {
  // Fare tables apply to a whole feed: keep them only for feeds with trips.
  auto used_sources = std::vector<bool>(out.fares_.size());
  for (auto const src : out.trip_id_src_) {
    mark_used(used_sources, src);
  }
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
}

void prune_attributes(n::timetable& out) {
  auto used_combinations =
      std::vector<bool>(out.attribute_combinations_.size());
  for (auto t = n::transport_idx_t{0U}; t != out.transport_route_.size(); ++t) {
    for (auto const c : out.transport_section_attributes_[t]) {
      mark_used(used_combinations, c);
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
}

std::vector<bool> prune_providers(n::timetable& out) {
  auto used_providers = std::vector<bool>(out.providers_.size());
  auto const use_provider = [&](n::provider_idx_t const p) {
    mark_used(used_providers, p);
  };
  for (auto t = n::transport_idx_t{0U}; t != out.transport_route_.size(); ++t) {
    for (auto const p : out.transport_section_providers_[t]) {
      use_provider(p);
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
  for (auto p = n::provider_idx_t{0U}; p != out.providers_.size(); ++p) {
    if (!used_providers[to_idx(p)]) {
      auto& provider = out.providers_[p];
      provider.id_ = kNoString;
      provider.name_ = provider.url_ = provider.fare_url_ =
          n::kEmptyTranslation;
    }
  }
  utl::erase_if(out.provider_id_to_idx_, [&](n::provider_idx_t const p) {
    return !valid_idx(p, used_providers) || !used_providers[to_idx(p)];
  });
  return used_providers;
}

std::vector<bool> prune_areas(n::timetable& out) {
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
  for (auto a = n::area_idx_t{0U}; a != out.areas_.size(); ++a) {
    if (!used_areas[to_idx(a)]) {
      out.areas_[a].id_ = out.areas_[a].name_ = kNoString;
    }
  }
  return used_areas;
}

void prune_ticketing_links(n::timetable& out,
                           std::vector<bool> const& used_providers) {
  auto used_links = std::vector<bool>(out.ticketing_links_.web_.size());
  for (auto p = n::provider_idx_t{0U}; p != out.providers_.size(); ++p) {
    if (used_providers[to_idx(p)]) {
      mark_used(used_links, out.providers_[p].ticketing_link_);
    }
  }
  for (auto const& ids : out.route_ids_) {
    for (auto const link : ids.route_id_ticketing_link_) {
      mark_used(used_links, link);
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
        fn(p.price_.currency_);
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

void compact_strings(n::timetable& out,
                     std::vector<bool> const& used_providers,
                     std::vector<bool> const& used_areas) {
  auto used_strings = std::vector<bool>(out.strings_.size());
  for_each_string(out,
                  [&](n::string_idx_t const s) { mark_used(used_strings, s); });
  auto strings = n::string_store<n::string_idx_t>{};
  auto string_map =
      std::vector<n::string_idx_t>(out.strings_.size(), kNoString);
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
  // Use the empty string for blanked records and preserve other invalid
  // indices.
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
  std::ranges::sort(out.provider_id_to_idx_, [&](n::provider_idx_t const a,
                                                 n::provider_idx_t const b) {
    return std::tie(out.providers_[a].src_, out.providers_[a].id_) <
           std::tie(out.providers_[b].src_, out.providers_[b].id_);
  });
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

void prune_translations(n::timetable& out) {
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
      translations.emplace_back(utl::to_vec(
          out.translations_[t], [](auto const text) { return text.view(); }));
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

// Strip feed metadata that no retained trip, stop, or rule refers to, so an
// extract does not republish every route, agency, and fare table of the feed.
// Route ids and strings are compacted in order (lookups stay sorted); other
// records keep their index and lose their text.
void drop_unreferenced_metadata(n::timetable& out) {
  auto const route_map = compact_route_ids(out);
  prune_fares(out, route_map);
  prune_attributes(out);
  auto const used_providers = prune_providers(out);
  auto const used_areas = prune_areas(out);
  prune_ticketing_links(out, used_providers);
  compact_strings(out, used_providers, used_areas);
  prune_translations(out);
}

}  // namespace motis
