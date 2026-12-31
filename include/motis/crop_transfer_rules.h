#pragma once

#include "nigiri/types.h"

#include "motis/fwd.h"

namespace motis {

unsigned copy_transfer_rules(
    nigiri::timetable const&,
    nigiri::timetable&,
    nigiri::vector_map<nigiri::location_idx_t, nigiri::location_idx_t> const&,
    nigiri::vector_map<nigiri::trip_idx_t, nigiri::trip_idx_t> const&);

}  // namespace motis
