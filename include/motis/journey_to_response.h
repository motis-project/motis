#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

#include "nigiri/fares.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/leg_alternatives.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/service_alert.h"
#include "nigiri/types.h"

#include "osr/location.h"
#include "osr/routing/route.h"
#include "osr/types.h"

#include "motis-api/motis-api.h"
#include "motis/elevators/elevators.h"
#include "motis/fwd.h"
#include "motis/match_platforms.h"
#include "motis/osr/one_to_many_searches.h"
#include "motis/osr/parameters.h"
#include "motis/osr/street_routing.h"
#include "motis/place.h"
#include "motis/types.h"

namespace motis {

std::optional<double> get_level(osr::ways const*,
                                osr::platforms const*,
                                platform_matches_t const*,
                                nigiri::location_idx_t);

std::optional<std::vector<api::Alert>> get_alerts(
    nigiri::rt::frun const&,
    nigiri::alert_stop_match,
    std::optional<std::vector<std::string>> const& language);

struct fare_indices {
  std::int64_t fare_transfer_idx_;
  std::int64_t effective_fare_leg_idx_;
  std::int64_t feed_fares_idx_;
  std::int64_t feed_fare_leg_idx_;
};

std::optional<fare_indices> get_fare_indices(
    std::vector<nigiri::feed_fares> const&,
    nigiri::routing::journey::leg const&);

struct fares_response {
  std::vector<nigiri::feed_fares> feed_fares_;
  std::vector<api::FeedFares> api_feed_fares_;
  std::vector<api::FareTransfer> api_fare_transfers_;
};

fares_response get_fares(nigiri::timetable const&,
                         nigiri::rt_timetable const*,
                         nigiri::routing::journey const&);

struct query_alternatives {
  nigiri::routing::query const& query_;
  std::size_t num_alternatives_;
  bool arrive_by_;
  nigiri::routing::direct_cache& direct_cache_;
};
using alternatives_context = std::variant<
    // no alternatives
    std::monostate,
    // compute alternatives from the query+journey context
    query_alternatives,
    // precomputed
    std::vector<nigiri::routing::journey>>;

api::Itinerary journey_to_response(
    osr::ways const*,
    osr::lookup const*,
    osr::platforms const*,
    nigiri::timetable const&,
    tag_lookup const&,
    flex::flex_areas const*,
    elevators const* e,
    nigiri::rt_timetable const*,
    platform_matches_t const* matches,
    osr::elevation_storage const*,
    nigiri::shapes_storage const*,
    gbfs::gbfs_routing_data&,
    adr_ext const*,
    tz_map_t const*,
    nigiri::routing::journey const&,
    place_t const& start,
    place_t const& dest,
    street_routing_cache_t&,
    osr::bitvec<osr::node_idx_t>* blocked_mem,
    bool car_transfers,
    osr_parameters const&,
    api::PedestrianProfileEnum,
    api::ElevationCostsEnum,
    bool join_interlined_legs,
    bool detailed_transfers,
    bool detailed_legs,
    bool with_fares,
    bool with_scheduled_skipped_stops,
    double timetable_max_matching_distance,
    double max_matching_distance,
    unsigned api_version,
    bool ignore_start_rental_return_constraints,
    bool ignore_dest_rental_return_constraints,
    std::optional<std::vector<std::string>> const& language,
    bool const set_itinerary_id_field = true,
    alternatives_context const& alternatives = {},
    std::chrono::nanoseconds* fares_time = nullptr,
    one_to_many_view states = {});

}  // namespace motis
