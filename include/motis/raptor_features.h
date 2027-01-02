#pragma once

#include <vector>

#include "motis/config.h"
#include "motis/fwd.h"

namespace motis {

constexpr auto const kRaptorMc = 1U;
constexpr auto const kRaptorVias = 2U;

std::vector<unsigned> get_raptor_features(config::raptor_states const&);

unsigned get_needed_raptor_features(nigiri::routing::query const&, bool is_mc);

nigiri::routing::gpu::gpu_limits get_gpu_limits(config::limits const&);

void init_raptor_state(nigiri::timetable const&,
                       unsigned features,
                       nigiri::routing::raptor_state&);

}  // namespace motis
