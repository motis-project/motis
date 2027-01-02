#include "motis/endpoints/update_elevator.h"

#include "net/not_found_exception.h"

#include "geo/rtree.h"

#include "nigiri/rt/create_rt_timetable.h"

#include "motis/constants.h"
#include "motis/elevators/elevators.h"
#include "motis/elevators/parse_fasta.h"
#include "motis/get_loc.h"
#include "motis/railviz.h"
#include "motis/rt_update.h"
#include "motis/update_rtt_td_footpaths.h"

namespace json = boost::json;
namespace n = nigiri;

namespace motis::ep {

json::value update_elevator::operator()(json::value const& query) const {
  auto const& q = query.as_object();
  auto const id = std::string_view{q.at("id").as_string()};
  auto const new_status = q.at("status").as_string() != "INACTIVE";
  auto const new_out_of_service = parse_out_of_service(q);

  auto const rt_copy = std::atomic_load(&rt_);
  auto const e = rt_copy->e_.get();
  utl::verify<net::not_found_exception>(e != nullptr,
                                        "elevators not available");

  auto const rtt = rt_copy->rtt_.get();
  auto elevators_copy = e->elevators_;
  auto const it =
      utl::find_if(elevators_copy, [&](auto&& x) { return x.id_ == id; });
  utl::verify<net::not_found_exception>(it != end(elevators_copy),
                                        "id {} not found", id);

  it->status_ = new_status;
  it->out_of_service_ = new_out_of_service;
  it->state_changes_ =
      intervals_to_state_changes(it->out_of_service_, it->status_);

  auto tasks = hash_set<n::location_idx_t>{};
  geo::in_radius(tt_.locations_.rtree_, it->pos_, kElevatorUpdateRadius,
                 [&](n::location_idx_t const l) { tasks.emplace(l); });

  auto new_e =
      elevators{w_, elevator_ids_, elevator_nodes_, std::move(elevators_copy)};
  // keep the real-time data, only the walks change
  auto new_rtt = n::rt_timetable{*rtt};
  update_rtt_td_footpaths(
      w_, l_, pl_, tt_, new_e, matches_, tasks, rtt, new_rtt,
      std::chrono::seconds{c_.timetable_.value().max_footpath_length_ * 60});

  finalize_rtt(c_, tt_, new_rtt);

  auto new_rt = std::make_shared<rt>(
      std::make_unique<n::rt_timetable>(std::move(new_rtt)),
      std::make_unique<elevators>(std::move(new_e)),
      std::move(rt_copy->railviz_rt_));
  std::atomic_store(&rt_, std::move(new_rt));

  return json::string{{"success", true}};
}

}  // namespace motis::ep
