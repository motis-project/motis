#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string_view>

#include "motis/fwd.h"
#include "motis/tag_lookup.h"

namespace motis {

bool has_crop_geocoding(std::filesystem::path const& data_path);

// Keeps only the tags of feeds that still have stops or trips in the extract.
tag_lookup crop_tags(tag_lookup const&, nigiri::timetable const&);

void emit_crop_output(
    nigiri::timetable const&,
    tag_lookup const&,
    std::optional<std::filesystem::path> const& base_geocoding_dir,
    std::function<void(char const*, std::string_view)> const& emit);

}  // namespace motis
