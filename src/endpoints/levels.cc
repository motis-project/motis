#include "motis/endpoints/levels.h"

#include "net/bad_request_exception.h"

#include "utl/pipes/all.h"
#include "utl/pipes/vec.h"
#include "utl/to_vec.h"

#include "geo/latlng.h"

#include "osr/lookup.h"

#include "motis/config.h"
#include "motis/parse_location.h"
#include "motis/types.h"

namespace json = boost::json;

namespace motis::ep {

api::levels_response levels::operator()(
    boost::urls::url_view const& url) const {
  auto const query = api::levels_params{url.params()};
  auto const min = parse_location(query.min_);
  auto const max = parse_location(query.max_);
  utl::verify<net::bad_request_exception>(
      min.has_value(), "min not a coordinate: {}", query.min_);
  utl::verify<net::bad_request_exception>(
      max.has_value(), "max not a coordinate: {}", query.max_);
  auto const max_diagonal =
      config_.get_limits().levels_max_box_diagonal_meters_;
  utl::verify<net::bad_request_exception>(
      geo::distance(min->pos_, max->pos_) <= max_diagonal,
      "bounding box too large (diagonal > {}m). The server admin can change "
      "this limit in config.yml with 'levels_max_box_diagonal_meters'. See "
      "documentation for details.",
      max_diagonal);
  auto levels = hash_set<float>{};
  l_.find({min->pos_, max->pos_}, [&](osr::way_idx_t const x) {
    auto const p = w_.r_->way_properties_[x];
    levels.emplace(p.from_level().to_float());
    levels.emplace(p.to_level().to_float());
  });
  auto levels_sorted =
      utl::to_vec(levels, [](float const l) { return static_cast<double>(l); });
  utl::sort(levels_sorted, [](auto&& a, auto&& b) { return a > b; });
  return levels_sorted;
}

}  // namespace motis::ep