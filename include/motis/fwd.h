#pragma once

#include <cstdint>

namespace adr {
struct formatter;
struct guess_context;
struct reverse;
struct area_database;
struct typeahead;
}  // namespace adr

namespace osr {

struct location;
struct sharing_data;
struct ways;
struct platforms;
struct lookup;
struct elevation_storage;

}  // namespace osr

namespace nigiri {

struct timetable;
struct rt_timetable;
struct shapes_storage;
enum class rt_data_state : std::uint8_t;

namespace rt {
struct run;
struct run_stop;
}  // namespace rt

namespace routing {
struct td_offset;
struct offset;
struct query;
struct raptor_state;

namespace gpu {
struct gpu_limits;
struct gpu_timetable;
struct gpu_raptor_state;
}  // namespace gpu

}  // namespace routing

}  // namespace nigiri

namespace motis {

struct tiles_data;
struct rt;
struct tag_lookup;
struct config;
struct railviz_static_index;
struct railviz_rt_index;
struct elevators;
struct metrics_registry;
struct http_cache;
struct way_matches_storage;
struct data;
struct adr_ext;
struct raptor_pools;

template <typename T>
struct resource_pool;

namespace odm {
struct bounds;
struct ride_sharing_bounds;
}  // namespace odm

namespace gbfs {
struct gbfs_data;
struct gbfs_routing_data;
}  // namespace gbfs

namespace flex {
struct flex_routing_data;
struct flex_areas;
}  // namespace flex

}  // namespace motis
