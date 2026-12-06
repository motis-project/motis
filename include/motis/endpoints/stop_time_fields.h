#pragma once

#include <array>
#include <string_view>

namespace motis::ep {

// Keep in sync with the StopTime schema in openapi.yaml.
inline constexpr auto kStopTimeFields =
    std::array<std::string_view, 30>{"place",
                                     "mode",
                                     "realTime",
                                     "headsign",
                                     "tripFrom",
                                     "tripTo",
                                     "agencyId",
                                     "agencyName",
                                     "agencyUrl",
                                     "routeId",
                                     "routeUrl",
                                     "directionId",
                                     "routeColor",
                                     "routeTextColor",
                                     "tripId",
                                     "routeType",
                                     "routeShortName",
                                     "routeLongName",
                                     "tripShortName",
                                     "displayName",
                                     "previousStops",
                                     "nextStops",
                                     "pickupDropoffType",
                                     "cancelled",
                                     "tripCancelled",
                                     "loopedCalendarSince",
                                     "bikesAllowed",
                                     "wheelchairAccessible",
                                     "reservation",
                                     "source"};

inline constexpr auto kOmittableStopTimeFields =
    std::array<std::string_view, 9>{
        "tripFrom",      "tripTo",         "routeUrl",
        "routeColor",    "routeTextColor", "routeType",
        "previousStops", "nextStops",      "loopedCalendarSince"};

}  // namespace motis::ep
