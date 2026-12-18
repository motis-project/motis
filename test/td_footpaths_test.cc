#include "gtest/gtest.h"

#include <chrono>
#include <filesystem>
#include <utility>
#include <vector>

#include "date/date.h"

#include "nigiri/footpath.h"
#include "nigiri/timetable.h"

#include "motis/config.h"
#include "motis/constants.h"
#include "motis/data.h"
#include "motis/elevators/elevators.h"
#include "motis/elevators/parse_fasta.h"
#include "motis/get_loc.h"
#include "motis/import.h"
#include "motis/update_rtt_td_footpaths.h"

using namespace motis;
using namespace date;
using namespace std::chrono_literals;
namespace n = nigiri;

namespace {

constexpr auto const kBernGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
A,A,https://example.org,Europe/Zurich

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,platform_code,wheelchair_boarding
E,Bern Bahnhof (E),46.9480676,7.4401442,0,,E,1
OG,Obergericht,46.9499842,7.4362335,0,,,1

# calendar_dates.txt
service_id,date,exception_type
S,20190501,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R,A,R,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R,S,T,R,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T,01:00:00,01:00:00,E,1,0,0
T,01:10:00,01:10:00,OG,2,0,0
)";

constexpr auto const kBernFasta = R"([
  {
    "description": "Bern Bahnhof",
    "equipmentnumber": 818838690,
    "geocoordX": 7.4381907,
    "geocoordY": 46.9496105,
    "operatorname": "test",
    "state": "ACTIVE",
    "stateExplanation": "available",
    "stationnumber": 1,
    "type": "ELEVATOR",
    "outOfService": [["2019-05-01T01:30:00Z", "2019-05-01T02:30:00Z"]]
  }
])";

}  // namespace

TEST(motis, td_footpaths_fifo_detour) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_td_footpaths_fifo", ec);

  auto const c = config{
      .osm_ = {"test/resources/bern.osm.pbf"},
      .timetable_ =
          config::timetable{
              .first_day_ = "2019-05-01",
              .num_days_ = 2,
              .extend_missing_footpaths_ = false,
              .datasets_ = {{"test", {.path_ = std::string{kBernGTFS}}}}},
      .street_routing_ = true,
      .osr_footpath_ = true};
  import(c, "test/data_td_footpaths_fifo");
  auto d = data{"test/data_td_footpaths_fifo", c};
  d.init_rtt(date::sys_days{2019_y / May / 1});

  auto const e = elevators{*d.w_, nullptr, *d.elevator_nodes_,
                           parse_fasta(std::string_view{kBernFasta})};
  auto const from = d.tt_->find(n::location_id{"E", n::source_idx_t{0}});
  ASSERT_TRUE(from.has_value());

  auto blocked = osr::bitvec<osr::node_idx_t>{};
  auto windows = std::vector<std::pair<n::unixtime_t, n::duration_t>>{};
  for (auto const& fp : get_td_footpaths(
           *d.w_, *d.l_, *d.pl_, *d.tt_, d.rt_->rtt_.get(), *d.location_rtree_,
           e, *d.matches_, *from,
           get_loc(*d.tt_, *d.w_, *d.pl_, *d.matches_, *from),
           osr::direction::kForward, osr::search_profile::kWheelchair, 1h,
           kMaxWheelchairMatchingDistance, osr_parameters{}, blocked)) {
    if (d.tt_->locations_.ids_[fp.target_].view() == "OG") {
      windows.emplace_back(fp.valid_from_, fp.duration_);
    }
  }

  auto const day = date::sys_days{2019_y / May / 1};
  EXPECT_EQ((std::vector<std::pair<n::unixtime_t, n::duration_t>>{
                {n::unixtime_t{}, 12min},
                {day + 1h + 30min, 17min},
                {day + 2h + 25min, n::kTdFootpathBan},
                {day + 2h + 30min, 12min}}),
            windows);
}
