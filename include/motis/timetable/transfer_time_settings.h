#pragma once

#include <algorithm>

#include "utl/verify.h"

#include "net/bad_request_exception.h"

#include "motis-api/motis-api.h"

#include "motis/osr/parameters.h"

#include "nigiri/routing/filter_mask.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/transfer_time_settings.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace motis {

constexpr auto const kMinFootTransferTimeFactor =
    osr_parameters::kFootSpeed / osr_parameters::kMaxFootSpeed;

inline float min_transfer_time_factor(nigiri::profile_idx_t const prf_idx) {
  return prf_idx == nigiri::kFootProfile ? kMinFootTransferTimeFactor : 1.0F;
}

template <typename Query>
bool use_routed_transfers(Query const& query) {
  return query.useRoutedTransfers_ || query.transferTimeFactor_ != 1.0 ||
         query.additionalTransferTime_ != 0;
}

inline nigiri::profile_idx_t get_profile_idx(
    bool const use_routed_transfers,
    bool const require_car_transport,
    api::PedestrianProfileEnum const pedestrian_profile) {
  if (!use_routed_transfers) {
    return nigiri::kDefaultProfile;
  }
  if (require_car_transport) {
    return nigiri::kCarProfile;
  }
  return pedestrian_profile == api::PedestrianProfileEnum::WHEELCHAIR
             ? nigiri::kWheelchairProfile
             : nigiri::kFootProfile;
}

template <typename Query>
nigiri::profile_idx_t get_profile_idx(Query const& query) {
  return get_profile_idx(use_routed_transfers(query),
                         query.requireCarTransport_, query.pedestrianProfile_);
}

inline nigiri::profile_idx_t get_available_profile(
    nigiri::timetable const& tt, nigiri::profile_idx_t const prf_idx) {
  return tt.locations_.footpaths_out_.at(prf_idx).empty()
             ? nigiri::kDefaultProfile
             : prf_idx;
}

template <typename Query>
nigiri::profile_idx_t get_profile_idx(nigiri::timetable const& tt,
                                      Query const& query) {
  return get_available_profile(tt, get_profile_idx(query));
}

template <typename Query>
nigiri::routing::filter_mask_t get_required_filters(Query const& query) {
  namespace r = nigiri::routing;
  return static_cast<r::filter_mask_t>(
      (query.requireBikeTransport_ ? r::kBikeSections : 0U) |
      (query.requireCarTransport_ ? r::kCarSections : 0U) |
      (query.noCompulsoryReservation_ ? r::kNoCompulsoryReservationSections
                                      : 0U));
}

template <typename Query>
nigiri::routing::transfer_time_settings get_transfer_time_settings(
    nigiri::timetable const& tt, Query const& query) {
  constexpr auto const kMax =
      nigiri::duration_t{nigiri::routing::kMaxTravelTime}.count();
  constexpr auto const kMaxFactor = 100.0;
  utl::verify<net::bad_request_exception>(
      query.minTransferTime_ >= 0 && query.minTransferTime_ <= kMax,
      "minTransferTime={} must be between 0 and {}", query.minTransferTime_,
      kMax);
  utl::verify<net::bad_request_exception>(
      query.additionalTransferTime_ >= 0 &&
          query.additionalTransferTime_ <= kMax,
      "additionalTransferTime={} must be between 0 and {}",
      query.additionalTransferTime_, kMax);
  utl::verify<net::bad_request_exception>(
      query.transferTimeFactor_ <= kMaxFactor,
      "transferTimeFactor={} must not be greater than {}",
      query.transferTimeFactor_, kMaxFactor);
  auto const factor =
      std::max(static_cast<float>(query.transferTimeFactor_),
               min_transfer_time_factor(get_profile_idx(tt, query)));
  return {.default_ = (query.minTransferTime_ == 0 &&
                       query.additionalTransferTime_ == 0 && factor == 1.0F),
          .min_transfer_time_ = nigiri::duration_t{query.minTransferTime_},
          .additional_time_ = nigiri::duration_t{query.additionalTransferTime_},
          .factor_ = factor};
}

}  // namespace motis
