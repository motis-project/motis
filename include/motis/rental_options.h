#pragma once

#include <span>
#include <string>

#include "motis-api/motis-api.h"

namespace motis {

struct rental_options {
  std::span<api::RentalFormFactorEnum const> form_factors_{};
  std::span<api::RentalPropulsionTypeEnum const> propulsion_types_{};
  std::span<std::string const> providers_{};
  std::span<std::string const> provider_groups_{};
  bool ignore_return_constraints_{false};
};

}  // namespace motis
