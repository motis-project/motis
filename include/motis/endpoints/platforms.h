#pragma once

#include "glaze/json/value.hpp"

#include "motis/fwd.h"

namespace motis::ep {

struct platforms {
  glz::json::value operator()(glz::json::value const&) const;

  osr::ways const& w_;
  osr::lookup const& l_;
  osr::platforms const& pl_;
};

}  // namespace motis::ep