#include "motis/raptor_features.h"

#include <algorithm>

#include "utl/helpers/algorithm.h"

#include "nigiri/constants.h"
#include "nigiri/routing/gpu/raptor.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/raptor_state.h"
#include "nigiri/timetable.h"

namespace n = nigiri;

namespace motis {

std::vector<unsigned> get_raptor_features(config::raptor_states const& s) {
  auto features = std::vector<unsigned>(s.total_, 0U);
  auto const first_via = s.total_ - s.via_;
  auto const first_mc = first_via - std::min(first_via, s.mc_);
  for (auto i = 0U; i != s.mc_; ++i) {
    features[first_mc + i] |= kRaptorMc;
  }
  for (auto i = first_via; i != s.total_; ++i) {
    features[i] |= kRaptorVias;
  }
  return features;
}

unsigned get_needed_raptor_features(n::routing::query const& q,
                                    bool const is_mc) {
  return (is_mc ? kRaptorMc : 0U) | (q.via_stops_.empty() ? 0U : kRaptorVias);
}

std::vector<gpu_state> get_gpu_states(
    std::vector<config::states::gpu> const& gpus) {
  auto states = std::vector<gpu_state>{};
  for (auto device = 0U; device != gpus.size(); ++device) {
    auto const& g = gpus[device];
    auto const features =
        get_raptor_features({.total_ = g.raptor_,
                             .mc_ = std::min(g.raptor_, g.raptor_mc_),
                             .via_ = 0U});
    for (auto i = 0U; i != features.size(); ++i) {
      states.push_back(
          {.features_ = features[i], .idx_ = i, .device_ = device});
    }
  }
  utl::sort(states);
  return states;
}

n::routing::gpu::gpu_limits get_gpu_limits(config::limits const& l) {
  auto limits = n::routing::gpu::gpu_limits{};
  limits.rt_locations_ = l.gpu_rt_locations_.value_or(limits.rt_locations_);
  limits.rt_transports_ = l.gpu_rt_transports_.value_or(limits.rt_transports_);
  limits.mc_bag_pool_blocks_ = l.gpu_mc_bag_pool_blocks_;
  limits.mc_breadcrumbs_ = l.gpu_mc_breadcrumbs_;
  return limits;
}

void init_raptor_state(n::timetable const& tt,
                       unsigned const features,
                       n::routing::raptor_state& s) {
  auto const n_locations = tt.n_locations() + n::kRtLocationCapacity;
  s.resize(n_locations, tt.n_routes(), 0U,
           (features & kRaptorVias) != 0U ? n::routing::kMaxVias : 0U);
  if ((features & kRaptorMc) != 0U) {
    s.resize_mc(n_locations, tt.n_routes(), 0U);
  }
}

}  // namespace motis
