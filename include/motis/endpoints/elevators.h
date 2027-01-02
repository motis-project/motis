#pragma once

#include "glaze/json/value.hpp"

#include "nigiri/types.h"

#include "motis/elevators/elevators.h"
#include "motis/fwd.h"

namespace motis::ep {

struct elevators {
  glz::json::value operator()(glz::json::value const&) const;

  std::shared_ptr<rt> const& rt_;
  osr::ways const& w_;
  osr::lookup const& l_;
};

}  // namespace motis::ep