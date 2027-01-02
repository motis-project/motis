#pragma once

#include <chrono>
#include <optional>
#include <string>

#include "glaze/json/value.hpp"

#include "motis/gbfs/data.h"
#include "motis/types.h"

namespace motis::gbfs {

hash_map<std::string, std::string> parse_discovery(
    glz::json::value const& root);

std::optional<std::chrono::system_clock::time_point> parse_timestamp(
    glz::json::value const& val);

std::optional<std::string> as_string(glz::json::value const&);

std::string optional_str(glz::json::object const&, std::string_view);

std::optional<double> as_double(glz::json::value const&);

std::optional<return_constraint> parse_return_constraint(std::string_view s);

void load_system_information(gbfs_provider&, glz::json::value const& root);
void load_station_information(gbfs_provider&, glz::json::value const& root);
void load_station_status(gbfs_provider&, glz::json::value const& root);
void load_vehicle_types(gbfs_provider&, glz::json::value const& root);
void load_vehicle_status(gbfs_provider&, glz::json::value const& root);
void load_geofencing_zones(gbfs_provider&, glz::json::value const& root);

}  // namespace motis::gbfs
