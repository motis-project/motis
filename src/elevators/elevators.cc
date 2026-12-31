#include "motis/elevators/elevators.h"

#include "utl/enumerate.h"
#include "utl/parser/csv_range.h"

#include "osr/ways.h"

namespace motis {

point_rtree<elevator_idx_t> create_elevator_rtree(
    vector_map<elevator_idx_t, elevator> const& elevators) {
  auto t = point_rtree<elevator_idx_t>{};
  for (auto const [i, e] : utl::enumerate(elevators)) {
    t.add(e.pos_, elevator_idx_t{i});
  }
  return t;
}

osr::hash_set<osr::node_idx_t> get_elevator_nodes(osr::ways const& w) {
  auto nodes = osr::hash_set<osr::node_idx_t>{};
  for (auto way = osr::way_idx_t{0U}; way != w.n_ways(); ++way) {
    for (auto const n : w.r_->way_nodes_[way]) {
      if (w.r_->node_properties_[n].is_elevator()) {
        nodes.emplace(n);
      }
    }
  }
  return nodes;
}

elevator_idx_t match_elevator(
    point_rtree<elevator_idx_t> const& rtree,
    vector_map<elevator_idx_t, elevator> const& elevators,
    osr::ways const& w,
    osr::node_idx_t const n) {
  auto const pos = w.get_node_pos(n).as_latlng();
  auto closest = elevator_idx_t::invalid();
  auto closest_dist = std::numeric_limits<double>::max();
  rtree.find(geo::box{pos, 20.0}, [&](elevator_idx_t const e) {
    auto const dist = geo::distance(elevators[e].pos_, pos);
    if (dist < 20 && dist < closest_dist) {
      closest_dist = dist;
      closest = e;
    }
  });
  return closest;
}

std::string_view strip_diid_prefix(std::string_view const id) {
  constexpr auto const kDiidPrefix = std::string_view{"diid:"};
  return id.starts_with(kDiidPrefix) ? id.substr(kDiidPrefix.size()) : id;
}

elevator_id_to_nodes_t get_elevator_id_to_nodes(
    osr::ways const& w,
    hash_set<osr::node_idx_t> const& elevator_nodes,
    std::vector<std::string> const& osm_mappings) {
  struct row {
    utl::csv_col<utl::cstr, UTL_NAME("diid")> diid_;
    utl::csv_col<utl::cstr, UTL_NAME("osm_kind")> osm_kind_;
    utl::csv_col<std::uint64_t, UTL_NAME("osm_id")> osm_id_;
  };

  auto id_to_nodes = elevator_id_to_nodes_t{};
  auto const add = [&](std::string_view const id,
                       std::optional<osr::node_idx_t> const n) {
    if (n.has_value() && elevator_nodes.contains(*n)) {
      id_to_nodes[std::string{strip_diid_prefix(id)}].emplace_back(*n);
    }
  };

  for (auto const n : elevator_nodes) {
    if (auto const elevator_ref = w.get_elevator_ref(n)) {
      add(*elevator_ref, n);
    }
  }

  for (auto const& osm_mapping : osm_mappings) {
    utl::for_each_row<row>(osm_mapping, [&](row const& r) {
      if (r.osm_kind_->view() == "node") {
        add(r.diid_->view(), w.find_node_idx(osr::osm_node_idx_t{*r.osm_id_}));
      } else if (r.osm_kind_->view() == "way") {
        add(r.diid_->view(), w.find_way(osr::osm_way_idx_t{*r.osm_id_})
                                 .and_then([&](osr::way_idx_t const way) {
                                   auto const nodes = w.r_->way_nodes_[way];
                                   return nodes.empty()
                                              ? std::nullopt
                                              : std::optional{nodes.front()};
                                 }));
      }
    });
  }

  return id_to_nodes;
}

hash_map<osr::node_idx_t, elevator_idx_t> get_node_to_elevator(
    osr::ways const& w,
    elevator_id_to_nodes_t const* ids,
    hash_set<osr::node_idx_t> const& elevator_nodes,
    vector_map<elevator_idx_t, elevator>& elevators) {
  auto node_to_elevator = hash_map<osr::node_idx_t, elevator_idx_t>{};
  auto rtree = point_rtree<elevator_idx_t>{};
  for (auto&& [i, e] : utl::enumerate(elevators)) {
    auto const it = ids == nullptr
                        ? elevator_id_to_nodes_t::const_iterator{}
                        : ids->find(std::string{strip_diid_prefix(e.id_)});
    if (ids == nullptr || it == end(*ids)) {
      rtree.add(e.pos_, elevator_idx_t{i});
      continue;
    }
    for (auto const n : it->second) {
      node_to_elevator.emplace(n, elevator_idx_t{i});
      e.pos_ = w.get_node_pos(n).as_latlng();
    }
  }

  // DB FaSta API: geomatching
  for (auto const n : elevator_nodes) {
    if (!node_to_elevator.contains(n)) {
      if (auto const e = match_elevator(rtree, elevators, w, n);
          e != elevator_idx_t::invalid()) {
        node_to_elevator.emplace(n, e);
      }
    }
  }

  return node_to_elevator;
}

osr::bitvec<osr::node_idx_t> get_blocked_elevators(
    osr::ways const& w,
    vector_map<elevator_idx_t, elevator> const& elevators,
    hash_map<osr::node_idx_t, elevator_idx_t> const& node_to_elevator) {
  auto blocked = osr::bitvec<osr::node_idx_t>{};
  blocked.resize(w.n_nodes());
  for (auto const& [n, e] : node_to_elevator) {
    if (!elevators[e].status_) {
      blocked.set(n, true);
    }
  }
  return blocked;
}

elevators::elevators(osr::ways const& w,
                     elevator_id_to_nodes_t const* ids,
                     hash_set<osr::node_idx_t> const& elevator_nodes,
                     vector_map<elevator_idx_t, elevator>&& elevators)
    : elevators_{std::move(elevators)},
      node_to_elevator_{
          get_node_to_elevator(w, ids, elevator_nodes, elevators_)},
      elevators_rtree_{create_elevator_rtree(elevators_)},
      blocked_{get_blocked_elevators(w, elevators_, node_to_elevator_)} {}

}  // namespace motis