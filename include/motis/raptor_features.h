#pragma once

#include <compare>
#include <vector>

#include "motis/config.h"
#include "motis/fwd.h"

namespace motis {

constexpr auto const kRaptorMc = 1U;
constexpr auto const kRaptorVias = 2U;

std::vector<unsigned> get_raptor_features(config::raptor_states const&);

unsigned get_needed_raptor_features(nigiri::routing::query const&, bool is_mc);

struct gpu_state {
  auto operator<=>(gpu_state const&) const = default;
  unsigned features_;
  unsigned idx_;
  unsigned device_;
};

std::vector<gpu_state> get_gpu_states(
    std::vector<config::raptor_states> const&);

nigiri::routing::gpu::gpu_limits get_gpu_limits(config::limits const&);

void init_raptor_state(nigiri::timetable const&,
                       unsigned features,
                       nigiri::routing::raptor_state&);

}  // namespace motis
