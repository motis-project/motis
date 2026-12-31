#include "motis/crop_transfer_rules.h"

#include <algorithm>
#include <array>

#include "utl/erase_duplicates.h"

#include "nigiri/timetable.h"
#include "nigiri/transfer_rules.h"

namespace motis {
namespace n = nigiri;

namespace {

using location_map = n::vector_map<n::location_idx_t, n::location_idx_t>;
using trip_map = n::vector_map<n::trip_idx_t, n::trip_idx_t>;

constexpr auto kNoTrip = n::trip_idx_t::invalid();
constexpr auto kNoLocation = n::location_idx_t::invalid();
constexpr auto kNoRule = n::transfer_rule_idx_t::invalid();

auto find_representatives(n::transfer_rules const& src, trip_map const& trips) {
  // Duplicate merging can attach a rule side to surviving trips in addition
  // to the trip named in the rule. Use one of those if that trip is cropped.
  auto representatives =
      n::vector_map<n::transfer_rule_idx_t, std::array<n::trip_idx_t, 2>>(
          src.rules_.size(), {kNoTrip, kNoTrip});
  auto const side_index = [](n::event_type const ev) {
    return ev == n::event_type::kArr ? 0U : 1U;
  };
  for (auto const& entry : src.trip_rules_) {
    auto& representative =
        representatives[entry.side_.rule()][side_index(entry.side_.ev_type())];
    if (auto const trip = trips[entry.qualifier_]; trip != kNoTrip) {
      representative = trip;
    }
  }
  return representatives;
}

auto remap_rules(n::transfer_rules const& src,
                 n::transfer_rules& dst,
                 location_map const& locations,
                 trip_map const& trips) {
  auto const representatives = find_representatives(src, trips);
  auto const map_trip = [&](n::trip_idx_t const trip,
                            n::trip_idx_t const fallback) {
    if (trip == kNoTrip) {
      return kNoTrip;
    }
    auto const mapped = trips[trip];
    return mapped == kNoTrip ? fallback : mapped;
  };
  auto remapped = n::vector_map<n::transfer_rule_idx_t, n::transfer_rule_idx_t>(
      src.rules_.size(), kNoRule);
  for (auto i = n::transfer_rule_idx_t{0U}; i != src.rules_.size(); ++i) {
    auto rule = src.rules_[i];
    rule.from_stop_ = locations[rule.from_stop_];
    rule.to_stop_ = locations[rule.to_stop_];
    auto const [from, to] = representatives[i];
    rule.from_trip_ = map_trip(rule.from_trip_, from);
    rule.to_trip_ = map_trip(rule.to_trip_, to);
    if (rule.from_stop_ == kNoLocation || rule.to_stop_ == kNoLocation ||
        (rule.from_trip_ == kNoTrip && src.rules_[i].from_trip_ != kNoTrip) ||
        (rule.to_trip_ == kNoTrip && src.rules_[i].to_trip_ != kNoTrip)) {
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
  return remapped;
}

}  // namespace

unsigned copy_transfer_rules(n::timetable const& tt,
                             n::timetable& out,
                             location_map const& locations,
                             trip_map const& trips) {
  auto const& src = tt.transfer_rules_;
  auto& dst = out.transfer_rules_;
  dst.is_rule_location_.resize(out.n_locations());
  dst.max_rule_duration_.resize(out.n_locations(), n::duration_t{0});
  dst.trip_has_rule_.resize(out.n_trips());

  // Keep the location metadata for the virtual stops and footpaths that were
  // already compiled during import, even if a rule is no longer applicable.
  for (auto l = n::location_idx_t{0U}; l != locations.size(); ++l) {
    if (auto const mapped = locations[l]; mapped != kNoLocation) {
      if (to_idx(l) < src.is_rule_location_.size()) {
        dst.is_rule_location_.set(mapped, src.is_rule_location_.test(l));
      }
      if (to_idx(l) < src.max_rule_duration_.size()) {
        dst.max_rule_duration_[mapped] = src.max_rule_duration_[l];
      }
    }
  }

  auto const remapped = remap_rules(src, dst, locations, trips);
  for (auto const& entry : src.trip_rules_) {
    auto const trip = trips[entry.qualifier_];
    auto const rule = remapped[entry.side_.rule()];
    if (trip != kNoTrip && rule != kNoRule) {
      dst.trip_rules_.push_back(
          {trip, locations[entry.root_], {rule, entry.side_.ev_type()}});
      dst.trip_has_rule_.set(trip);
    }
  }
  std::ranges::sort(dst.trip_rules_);
  for (auto const& entry : src.route_rules_) {
    if (auto const rule = remapped[entry.side_.rule()]; rule != kNoRule) {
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
    if (auto const rule = remapped[side.rule()]; rule != kNoRule) {
      dst.stop_rules_.push_back({locations[stop], {rule, side.ev_type()}});
    }
  }
  utl::erase_duplicates(dst.from_stops_);
  utl::erase_duplicates(dst.to_stops_);
  return src.rules_.size() - dst.rules_.size();
}

}  // namespace motis
