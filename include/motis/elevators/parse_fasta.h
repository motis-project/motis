#pragma once

#include <string_view>

#include "glaze/json/value.hpp"

#include "motis/types.h"

namespace motis {

std::vector<nigiri::interval<nigiri::unixtime_t>> parse_out_of_service(
    glz::json::object const&);
vector_map<elevator_idx_t, elevator> parse_fasta(std::string_view);

}  // namespace motis