#pragma once

#include <memory>
#include <vector>

#include "motis/config.h"
#include "motis/fwd.h"
#include "motis/resource_pool.h"

namespace motis {

constexpr auto const kRaptorMc = 1U;
constexpr auto const kRaptorVias = 2U;

struct raptor_pools {
  resource_pool<nigiri::routing::raptor_state> cpu_;
#if defined(NIGIRI_CUDA)
  std::vector<std::unique_ptr<nigiri::routing::gpu::gpu_timetable>>
      gpu_timetables_;
  resource_pool<std::unique_ptr<nigiri::routing::gpu::gpu_raptor_state>> gpu_;
#endif
};

std::vector<unsigned> get_raptor_features(config::raptor_states const&);

unsigned get_needed_raptor_features(nigiri::routing::query const&, bool is_mc);

nigiri::routing::gpu::gpu_limits get_gpu_limits(config::limits const&);

void init_raptor_state(nigiri::timetable const&,
                       unsigned features,
                       nigiri::routing::raptor_state&);

}  // namespace motis
