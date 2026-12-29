#pragma once

#include <memory>
#include <string>
#include <vector>

#include "motis/elevators/elevators.h"
#include "motis/fwd.h"

namespace motis {

std::string read_inline_or_file(std::string const&);

std::unique_ptr<elevators> update_elevators(
    config const&,
    data const&,
    std::vector<std::string> const& feed_bodies,
    nigiri::rt_timetable&);

}  // namespace motis