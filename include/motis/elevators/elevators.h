#pragma once

#include <string>
#include <vector>

#include "osr/types.h"

#include "motis/fwd.h"
#include "motis/point_rtree.h"
#include "motis/types.h"

namespace motis {

using elevator_id_to_nodes_t =
    hash_map<std::string, std::vector<osr::node_idx_t>>;

osr::hash_set<osr::node_idx_t> get_elevator_nodes(osr::ways const&);

elevator_id_to_nodes_t get_elevator_id_to_nodes(
    osr::ways const&,
    hash_set<osr::node_idx_t> const&,
    std::vector<std::string> const& osm_mappings);

struct elevators {
  elevators(osr::ways const&,
            elevator_id_to_nodes_t const*,
            hash_set<osr::node_idx_t> const&,
            vector_map<elevator_idx_t, elevator>&&);

  vector_map<elevator_idx_t, elevator> elevators_;
  hash_map<osr::node_idx_t, elevator_idx_t> node_to_elevator_;
  point_rtree<elevator_idx_t> elevators_rtree_;
  osr::bitvec<osr::node_idx_t> blocked_;
};

}  // namespace motis