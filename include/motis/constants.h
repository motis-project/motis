#pragma once

#include <cstddef>

namespace motis {

// Current /plan API version for query generation.
constexpr auto const kPlanPath = "/api/v6/plan";

// search radius for neighbors to route to [meters]
constexpr auto const kMaxDistance = 2000;

// max distance from start/destination coordinate to way segment [meters]
constexpr auto const kMaxMatchingDistance = 25.0;

constexpr auto const kMaxWheelchairMatchingDistance = 8.0;

// max distance from gbfs vehicle/station to way segment [meters]
constexpr auto const kMaxGbfsMatchingDistance = 100.0;

// multiplier for transfer times
constexpr auto const kTransferTimeMultiplier = 1.5F;

// footpaths of public transport locations around this distance
// are updated on elevator status changes [meters]
constexpr auto const kElevatorUpdateRadius = 1000.;

constexpr auto const kGpuRtReserve = std::size_t{1U} << 30U;
constexpr auto const kGpuQueryReserve = std::size_t{100U} << 20U;

}  // namespace motis
