#include "gtest/gtest.h"

#include <filesystem>
#include <optional>
#include <string_view>

#include "nigiri/shapes_storage.h"
#include "nigiri/timetable.h"

#include "motis/config.h"
#include "motis/data.h"
#include "motis/import.h"

using namespace motis;
namespace n = nigiri;

namespace motis {

// Two trips of the same route (same stops): only the trip of its first
// transport has a shape in the timetable (shapes.txt).
constexpr auto const kGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
Test,Test,https://example.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
DA_Tram_1,DA Hbf,49.8742551,8.6321063
DA_Tram_2,DA Hbf,49.8731133,8.6313674
DA_Tram_3,DA Hbf,49.872435,8.632164

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
T1,Test,T1,,0

# trips.txt
route_id,service_id,trip_id,trip_headsign,shape_id
T1,S1,T1_WITH_SHAPE,Tram 1,SHP
T1,S1,T1_WITHOUT_SHAPE,Tram 1,

# shapes.txt
shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence
SHP,49.8742551,8.6321063,1
SHP,49.8731133,8.6313674,2
SHP,49.872435,8.632164,3

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
T1_WITH_SHAPE,02:05:00,02:05:00,DA_Tram_1,1
T1_WITH_SHAPE,02:15:00,02:15:00,DA_Tram_2,2
T1_WITH_SHAPE,02:20:00,02:20:00,DA_Tram_3,3
T1_WITHOUT_SHAPE,01:05:00,01:05:00,DA_Tram_1,1
T1_WITHOUT_SHAPE,01:15:00,01:15:00,DA_Tram_2,2
T1_WITHOUT_SHAPE,01:20:00,01:20:00,DA_Tram_3,3

# calendar_dates.txt
service_id,date,exception_type
S1,20190501,1
)";

// No shapes.txt. N1 (stop 1 -> 2) runs on both days, N2 (stop 2 -> 3) only on
// the first day, both in block B: on the first day N1 and N2 run as one
// transport (stops 1, 2, 3), on the second day N1 runs alone (stops 1, 2). So
// N1 belongs to two routes.
constexpr auto const kWithoutShapes = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
Test,Test,https://example.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
DA_Tram_1,DA Hbf,49.8742551,8.6321063
DA_Tram_2,DA Hbf,49.8731133,8.6313674
DA_Tram_3,DA Hbf,49.872435,8.632164

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
N,Test,N,,0

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
N,S_BOTH,N1,N,B
N,S_FIRST,N2,N,B

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
N1,10:00:00,10:00:00,DA_Tram_1,1
N1,10:10:00,10:10:00,DA_Tram_2,2
N2,10:15:00,10:15:00,DA_Tram_2,1
N2,10:25:00,10:25:00,DA_Tram_3,2

# calendar_dates.txt
service_id,date,exception_type
S_BOTH,20190501,1
S_BOTH,20190502,1
S_FIRST,20190501,1
)";

config route_shapes_config(config::timetable::route_shapes::mode const mode,
                           char const* gtfs) {
  return config{
      .osm_ = {"test/resources/test_case.osm.pbf"},
      .timetable_ =
          config::timetable{
              .first_day_ = "2019-05-01",
              .num_days_ = 2,
              .with_shapes_ = true,
              .datasets_ = {{"test", {.path_ = gtfs}}},
              .route_shapes_ = {{.mode_ = mode,
                                 .cache_db_size_ = 1024U * 1024U * 5U}}},
      .street_routing_ = true};
}

n::trip_idx_t trip_idx(data const& d, std::string_view const id) {
  for (auto i = n::trip_idx_t{0U}; i != d.tt_->n_trips(); ++i) {
    if (d.tt_->trip_id_strings_[i].view() == id) {
      return i;
    }
  }
  ADD_FAILURE() << "trip not found: " << id;
  return n::trip_idx_t::invalid();
}

std::optional<n::shape_source> trip_shape_source(data const& d,
                                                 std::string_view const id) {
  auto const shape_idx = d.shapes_->get_shape_idx(trip_idx(d, id));
  if (shape_idx == n::scoped_shape_idx_t::invalid()) {
    return std::nullopt;
  }
  return n::get_shape_source(shape_idx);
}

}  // namespace motis

TEST(motis, route_shapes_missing_routes_trips_without_shape) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_route_shapes_missing", ec);

  // First an import with mode "all" into the same data directory: every trip
  // gets a routed shape, also the trip with a timetable shape.
  {
    auto const c =
        route_shapes_config(config::timetable::route_shapes::mode::all, kGTFS);
    import(c, "test/data_route_shapes_missing");
    auto const d = data{"test/data_route_shapes_missing", c};
    EXPECT_EQ(trip_shape_source(d, "T1_WITH_SHAPE"), n::shape_source::kRouted);
    EXPECT_EQ(trip_shape_source(d, "T1_WITHOUT_SHAPE"),
              n::shape_source::kRouted);
  }

  // Then mode "missing": the timetable is imported again, the route shapes
  // start from the timetable shapes, not from the routed shapes above.
  auto const c = route_shapes_config(
      config::timetable::route_shapes::mode::missing, kGTFS);
  import(c, "test/data_route_shapes_missing");
  auto const d = data{"test/data_route_shapes_missing", c};

  // the first transport of the route is the trip with a shape
  auto const with_shape = trip_idx(d, "T1_WITH_SHAPE");
  auto const without_shape = trip_idx(d, "T1_WITHOUT_SHAPE");
  auto const first_transport =
      d.tt_->trip_transport_ranges_[with_shape].front().first;
  auto const r = d.tt_->transport_route_[first_transport];
  ASSERT_EQ(d.tt_->route_transport_ranges_[r].from_, first_transport);
  ASSERT_EQ(d.tt_->transport_route_
                [d.tt_->trip_transport_ranges_[without_shape].front().first],
            r);

  // the route is routed for its trip without shape, though its first trip has
  // one
  EXPECT_EQ(trip_shape_source(d, "T1_WITHOUT_SHAPE"), n::shape_source::kRouted);

  // the trip with a timetable shape keeps it (has it again after the import
  // with mode "all")
  EXPECT_EQ(trip_shape_source(d, "T1_WITH_SHAPE"), n::shape_source::kTimetable);
}

TEST(motis, route_shapes_missing_shared_trip) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_route_shapes_shared_trip", ec);

  auto const c = route_shapes_config(
      config::timetable::route_shapes::mode::missing, kWithoutShapes);
  import(c, "test/data_route_shapes_shared_trip");
  auto const d = data{"test/data_route_shapes_shared_trip", c};

  // N1 is in the transport N1+N2 and in the transport N1, of two routes.
  auto const n1_transports = d.tt_->trip_transport_ranges_[trip_idx(d, "N1")];
  ASSERT_EQ(n1_transports.size(), 2U);
  ASSERT_NE(d.tt_->transport_route_[n1_transports[0].first],
            d.tt_->transport_route_[n1_transports[1].first]);

  EXPECT_EQ(trip_shape_source(d, "N1"), n::shape_source::kRouted);
  EXPECT_EQ(trip_shape_source(d, "N2"), n::shape_source::kRouted);

  // Both routes are routed (one routed shape each), also the one whose only
  // trip N1 already gets a shape from the other route.
  EXPECT_EQ(d.shapes_->routed_data_.size(), 2U);
}
