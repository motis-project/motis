#include "motis/elevators/elevators.h"

#include "osr/ways.h"

namespace motis {

vector_map<elevator_idx_t, elevator> update_elevator_coordinates(
    osr::ways const& w,
    elevator_id_osm_mapping_t const* ids,
    hash_set<osr::node_idx_t> const& elevator_nodes,
    vector_map<elevator_idx_t, elevator>&& elevators) {
  auto const id_to_elevator = get_id_to_elevator(elevators);
  for (auto const n : elevator_nodes) {
    auto const e = match_elevator_id(w, ids, id_to_elevator, n);
    if (e != elevator_idx_t::invalid()) {
      elevators[e].pos_ = w.get_node_pos(n).as_latlng();
    }
  }
  return elevators;
}

elevators::elevators(osr::ways const& w,
                     elevator_id_osm_mapping_t const* ids,
                     hash_set<osr::node_idx_t> const& elevator_nodes,
                     vector_map<elevator_idx_t, elevator>&& elevators)
    : elevators_{update_elevator_coordinates(
          w, ids, elevator_nodes, std::move(elevators))},
      elevators_rtree_{create_elevator_rtree(elevators_)},
      blocked_{get_blocked_elevators(
          w, ids, elevators_, elevators_rtree_, elevator_nodes)} {}

}  // namespace motis