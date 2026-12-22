#pragma once

#include <filesystem>
#include <functional>
#include <string_view>

#include "motis/fwd.h"

namespace motis {

bool has_crop_geocoding(std::filesystem::path const& data_path);

void emit_crop_metadata_and_geocoding(
    nigiri::timetable const&,
    std::filesystem::path const& data_path,
    std::function<void(char const*, std::string_view)> const& emit);

}  // namespace motis
