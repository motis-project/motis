#pragma once

#include "glaze/json/value.hpp"

#include "motis/elevators/elevators.h"
#include "motis/fwd.h"

namespace motis::ep {

struct osr_routing {
  glz::json::value operator()(glz::json::value const&) const;

  config const& config_;
  osr::ways const& w_;
  osr::lookup const& l_;
  std::shared_ptr<rt> const& rt_;
};

}  // namespace motis::ep