#include "gtest/gtest.h"

#include <filesystem>
#include <string>
#include <vector>

#include "osr/ways.h"

#include "motis/config.h"
#include "motis/data.h"
#include "motis/elevators/elevators.h"
#include "motis/import.h"

using namespace motis;

// test_case.osm.pbf elevators:
// - node 3945358489 (FFM Hbf U-Bahn): elevator node, tagged
//   ref:DIID=02b2be0f-c1da-1eef-a490-0123456789ab; the CSV maps it to another
//   DIID (...d5f7573837ae).
// - way 295817802: closed highway=elevator way (nodes 5178232702, 5178232703,
//   5178232704, 5178232701, 5178232702); osr makes its first node the
//   elevator node.
// The CSV also maps node 5178232703, which is no osr elevator node.
TEST(motis, elevator_id_to_nodes) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data", ec);

  auto const c = config{.osm_ = {"test/resources/test_case.osm.pbf"},
                        .street_routing_ = true};
  import(c, "test/data");
  auto const d = data{"test/data", c};

  auto const id_to_nodes = get_elevator_id_to_nodes(
      *d.w_, *d.elevator_nodes_, {R"__(dhid,diid,osm_kind,osm_id
de:06412:10,diid:02b2be0f-c1da-1eef-a490-d5f7573837ae,node,3945358489
de:06412:10,diid:02b2be0f-c1da-1eef-a490-0000000000aa,way,295817802
de:06412:10,diid:02b2be0f-c1da-1eef-a490-0000000000bb,node,5178232703
)__"});

  auto const get_node = [&](std::uint64_t const osm_node) {
    auto const n = d.w_->find_node_idx(osr::osm_node_idx_t{osm_node});
    EXPECT_TRUE(n.has_value());
    return n.value_or(osr::node_idx_t::invalid());
  };
  auto const ffm_u_bahn_elevator = get_node(3945358489U);
  auto const way_elevator = get_node(5178232702U);

  // Both DIIDs of the FFM Hbf elevator (CSV and OSM tag) point to its node,
  // keys without the "diid:" prefix.
  EXPECT_EQ(
      std::vector{ffm_u_bahn_elevator},
      id_to_nodes.at(std::string{"02b2be0f-c1da-1eef-a490-d5f7573837ae"}));
  EXPECT_EQ(
      std::vector{ffm_u_bahn_elevator},
      id_to_nodes.at(std::string{"02b2be0f-c1da-1eef-a490-0123456789ab"}));

  // The CSV way row points to the elevator node of that way.
  EXPECT_EQ(
      std::vector{way_elevator},
      id_to_nodes.at(std::string{"02b2be0f-c1da-1eef-a490-0000000000aa"}));

  // Rows for nodes that are no elevator nodes are dropped.
  EXPECT_FALSE(id_to_nodes.contains(
      std::string{"02b2be0f-c1da-1eef-a490-0000000000bb"}));
}
