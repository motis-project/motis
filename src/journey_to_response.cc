#include "motis/journey_to_response.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <span>
#include <tuple>
#include <variant>

#include "boost/url/url.hpp"

#include "fmt/chrono.h"

#include "utl/enumerate.h"
#include "utl/helpers/algorithm.h"
#include "utl/lookup.h"
#include "utl/verify.h"
#include "utl/visit.h"

#include "adr/typeahead.h"

#include "geo/polyline_format.h"

#include "nigiri/loader/gtfs/stop_seq_number_encoding.h"
#include "nigiri/common/split_duration.h"
#include "nigiri/fares.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/leg_alternatives.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_resolve_run.h"
#include "nigiri/rt/service_alert.h"
#include "nigiri/special_stations.h"
#include "nigiri/types.h"

#include "motis-api/motis-api.h"
#include "motis/constants.h"
#include "motis/flex/flex_output.h"
#include "motis/gbfs/gbfs_output.h"
#include "motis/gbfs/routing_data.h"
#include "motis/itinerary_id.h"
#include "motis/odm/odm.h"
#include "motis/osr/default_output.h"
#include "motis/osr/mode_to_profile.h"
#include "motis/osr/one_to_many_searches.h"
#include "motis/osr/street_routing.h"
#include "motis/place.h"
#include "motis/polyline.h"
#include "motis/tag_lookup.h"
#include "motis/timetable/clasz_to_mode.h"
#include "motis/timetable/time_conv.h"
#include "motis/to_alert.h"
#include "motis/transport_mode.h"

namespace n = nigiri;

namespace motis {

void cleanup_intermodal(api::Itinerary& i) {
  if (i.legs_.front().from_.name_ == "END") {
    i.legs_.front().from_.name_ = "START";
  }
  if (i.legs_.back().to_.name_ == "START") {
    i.legs_.back().to_.name_ = "END";
  }
}

struct fare_indices {
  std::int64_t fare_transfer_idx_;
  std::int64_t effective_fare_leg_idx_;
  std::int64_t feed_fares_idx_;
  std::int64_t feed_fare_leg_idx_;
};

std::optional<fare_indices> get_fare_indices(
    std::vector<n::feed_fares> const& feed_fares,
    n::routing::journey::leg const& l) {
  auto fare_transfer_idx = std::int64_t{0};
  for (auto const [feed_fares_idx, s] : utl::enumerate(feed_fares)) {
    auto const& transfers = s.options_.front().transfers_;
    for (auto i = n::effective_fare_leg_idx_t{0U}; i != s.legs_.size(); ++i) {
      if (utl::any_of(s.legs_[i], [&](auto const& x) { return &x == &l; })) {
        auto const t = utl::find_if(transfers, [&](n::fare_transfer const& x) {
          return x.legs_.contains(i);
        });
        return fare_indices{
            .fare_transfer_idx_ =
                fare_transfer_idx + std::distance(begin(transfers), t),
            .effective_fare_leg_idx_ =
                static_cast<std::int64_t>(to_idx(i - t->legs_.from_)),
            .feed_fares_idx_ = static_cast<std::int64_t>(feed_fares_idx),
            .feed_fare_leg_idx_ = static_cast<std::int64_t>(to_idx(i))};
      }
    }
    fare_transfer_idx += static_cast<std::int64_t>(transfers.size());
  }

  return std::nullopt;
}

struct fares_response {
  std::vector<n::feed_fares> feed_fares_;
  std::vector<api::FeedFares> api_feed_fares_;
  std::vector<api::FareTransfer> api_fare_transfers_;
};

fares_response get_fares(n::timetable const& tt,
                         n::rt_timetable const* rtt,
                         n::routing::journey const& j) {
  auto const to_fare_media_type =
      [](n::fares::fare_media::fare_media_type const t) {
        using fare_media_type = n::fares::fare_media::fare_media_type;
        switch (t) {
          case fare_media_type::kNone: return api::FareMediaTypeEnum::NONE;
          case fare_media_type::kPaper:
            return api::FareMediaTypeEnum::PAPER_TICKET;
          case fare_media_type::kCard:
            return api::FareMediaTypeEnum::TRANSIT_CARD;
          case fare_media_type::kContactless:
            return api::FareMediaTypeEnum::CONTACTLESS_EMV;
          case fare_media_type::kApp: return api::FareMediaTypeEnum::MOBILE_APP;
        }
        std::unreachable();
      };
  auto const to_media = [&](n::fares::fare_media const& m) -> api::FareMedia {
    return {.fareMediaName_ =
                m.name_ == n::string_idx_t::invalid()
                    ? std::nullopt
                    : std::optional{std::string{tt.strings_.get(m.name_)}},
            .fareMediaType_ = to_fare_media_type(m.type_)};
  };
  auto const to_rider_category =
      [&](n::fares::rider_category const& r) -> api::RiderCategory {
    return {.riderCategoryName_ = std::string{tt.strings_.get(r.name_)},
            .isDefaultFareCategory_ = r.is_default_fare_category_,
            .eligibilityUrl_ = tt.strings_.try_get(r.eligibility_url_)
                                   .transform([](std::string_view s) {
                                     return std::string{s};
                                   })};
  };
  auto const to_amount = [](n::cost_t const x) {
    return static_cast<double>(x) / 1000.0;
  };
  auto const to_product =
      [&](n::fares const& f, n::fare_product_idx_t const x,
          n::fares::fare_product const& p) -> api::FareProduct {
    return {.id_ = std::string{tt.strings_.get(f.fare_product_id_[x])},
            .name_ = std::string{tt.strings_.get(p.name_)},
            .amount_ = to_amount(p.price_.amount_),
            .currency_ = std::string{tt.strings_.get(p.price_.currency_)},
            .riderCategory_ =
                p.rider_category_ == n::rider_category_idx_t::invalid()
                    ? std::nullopt
                    : std::optional{to_rider_category(
                          f.rider_categories_[p.rider_category_])},
            .media_ = p.media_ == n::fare_media_idx_t::invalid()
                          ? std::nullopt
                          : std::optional{to_media(f.fare_media_[p.media_])}};
  };
  auto const to_products =
      [&](n::fares const& f,
          n::fare_product_idx_t const x) -> std::vector<api::FareProduct> {
    if (x == n::fare_product_idx_t::invalid()) {
      return {};
    }
    return utl::to_vec(
        f.fare_products_[x],
        [&](n::fares::fare_product const& p) { return to_product(f, x, p); });
  };
  auto const to_rule = [](n::fares::fare_transfer_rule const& x) {
    switch (x.fare_transfer_type_) {
      case nigiri::fares::fare_transfer_rule::fare_transfer_type::kAB:
        return api::FareTransferRuleEnum::AB;
      case nigiri::fares::fare_transfer_rule::fare_transfer_type::kAPlusAB:
        return api::FareTransferRuleEnum::A_AB;
      case nigiri::fares::fare_transfer_rule::fare_transfer_type::kAPlusABPlusB:
        return api::FareTransferRuleEnum::A_AB_B;
    }
    std::unreachable();
  };
  auto const to_leg_idx = [](n::effective_fare_leg_idx_t const l) {
    return static_cast<std::int64_t>(to_idx(l));
  };
  auto const to_leg_products = [&](n::fares const& f,
                                   n::leg_rules_t::const_bucket const& rules) {
    return utl::to_vec(rules, [&](n::fares::fare_leg_rule const& x) {
      return to_products(f, x.fare_product_);
    });
  };
  auto const to_legacy_fare_transfer =
      [&](n::fares const& f, n::fare_option const& o,
          n::fare_transfer const& t) -> api::FareTransfer {
    return {
        .rule_ = t.rules_.empty() ? std::nullopt
                                  : std::optional{to_rule(t.rules_.front())},
        .transferProducts_ =
            t.rules_.empty()
                ? std::nullopt
                : std::optional{to_products(f, t.rules_.front().fare_product_)},
        .effectiveFareLegProducts_ =
            utl::to_vec(t.legs_, [&](n::effective_fare_leg_idx_t const l) {
              return to_leg_products(f, o.leg_rules_[l]);
            })};
  };

  auto const covered_legs = [&](n::fare_option const& o) {
    auto covered = std::vector<std::int64_t>{};
    for (auto const& t : o.transfers_) {
      for (auto const l : t.legs_) {
        if (n::covered_by_transfer(t, l)) {
          covered.push_back(to_leg_idx(l));
        }
      }
    }
    return covered;
  };

  auto const to_feed_fares = [&](n::feed_fares const& s) -> api::FeedFares {
    auto const& f = tt.fares_[s.src_];
    auto products = std::vector<api::FareProduct>{};
    auto product_keys =
        std::vector<std::tuple<n::fare_product_idx_t, n::rider_category_idx_t,
                               n::fare_media_idx_t>>{};
    auto const to_product_idx = [&](n::fare_product_idx_t const x,
                                    n::fares::fare_product const& p) {
      auto const key = std::tuple{x, p.rider_category_, p.media_};
      auto const it = utl::find(product_keys, key);
      if (it != end(product_keys)) {
        return static_cast<std::int64_t>(
            std::distance(begin(product_keys), it));
      }
      product_keys.push_back(key);
      products.push_back(to_product(f, x, p));
      return static_cast<std::int64_t>(products.size() - 1U);
    };
    auto const to_product_indices = [&](n::fare_product_idx_t const x) {
      auto indices = std::vector<std::int64_t>{};
      if (x != n::fare_product_idx_t::invalid()) {
        for (auto const& p : f.fare_products_[x]) {
          indices.push_back(to_product_idx(x, p));
        }
      }
      return indices;
    };
    auto const to_leg_product_indices =
        [&](n::leg_rules_t::const_bucket const& rules) {
          auto indices = std::vector<std::int64_t>{};
          for (auto const& r : rules) {
            for (auto const i : to_product_indices(r.fare_product_)) {
              if (utl::find(indices, i) == end(indices)) {
                indices.push_back(i);
              }
            }
          }
          return indices;
        };
    auto const to_picked_product_idx =
        [&](std::optional<n::picked_product> const& x) {
          return x.transform([&](n::picked_product const& picked) {
            return to_product_idx(picked.product_idx_, *picked.product_);
          });
        };
    auto const to_picked_products = [&](n::fare_profile const& p) {
      auto picked = std::vector<api::PickedProducts>{};
      for (auto l = n::effective_fare_leg_idx_t{0U};
           l != p.picked_leg_products_.size(); ++l) {
        picked.push_back(
            {.legProduct_ = to_picked_product_idx(p.picked_leg_products_[l]),
             .transferProduct_ =
                 to_picked_product_idx(p.picked_transfer_products_[l]),
             .unpriced_ =
                 utl::find(p.unpriced_legs_, l) != end(p.unpriced_legs_)});
      }
      return picked;
    };
    auto const to_fare_profile =
        [&](n::fare_profile const& p) -> api::FareProfile {
      return {.riderCategory_ =
                  p.rider_category_ == n::rider_category_idx_t::invalid()
                      ? std::nullopt
                      : std::optional{to_rider_category(
                            f.rider_categories_[p.rider_category_])},
              .media_ = p.media_ == n::fare_media_idx_t::invalid()
                            ? std::nullopt
                            : std::optional{to_media(f.fare_media_[p.media_])},
              .totalAmount_ = p.total_.transform(
                  [&](n::price const& x) { return to_amount(x.amount_); }),
              .currency_ = p.total_
                               .and_then([&](n::price const& x) {
                                 return tt.strings_.try_get(x.currency_);
                               })
                               .transform([](std::string_view currency) {
                                 return std::string{currency};
                               }),
              .pickedProducts_ = to_picked_products(p)};
    };
    auto const to_fare_transfer =
        [&](n::fare_transfer const& t) -> api::FeedFareTransfer {
      return {.transferProducts_ =
                  utl::to_vec(t.rules_,
                              [&](n::fares::fare_transfer_rule const& r) {
                                return to_product_indices(r.fare_product_);
                              }),
              .effectiveFareLegIndices_ = utl::to_vec(t.legs_, to_leg_idx)};
    };
    auto options = utl::to_vec(
        s.options_, [&](n::fare_option const& o) -> api::FareOption {
          return {.profiles_ = utl::to_vec(o.profiles_, to_fare_profile),
                  .fareTransfers_ = utl::to_vec(o.transfers_, to_fare_transfer),
                  .effectiveFareLegProducts_ =
                      utl::to_vec(o.leg_rules_, to_leg_product_indices),
                  .coveredFareLegs_ = covered_legs(o)};
        });
    return {.options_ = std::move(options), .products_ = std::move(products)};
  };

  auto feed_fares = n::get_feed_fares(tt, rtt, j);
  auto api_feed_fares = utl::to_vec(feed_fares, to_feed_fares);
  auto api_fare_transfers = std::vector<api::FareTransfer>{};
  for (auto const& s : feed_fares) {
    auto const& o = s.options_.front();
    for (auto const& t : o.transfers_) {
      api_fare_transfers.push_back(
          to_legacy_fare_transfer(tt.fares_[s.src_], o, t));
    }
  }
  return {std::move(feed_fares), std::move(api_feed_fares),
          std::move(api_fare_transfers)};
}

std::optional<std::vector<api::Alert>> get_alerts(
    n::rt::frun const& fr,
    n::alert_stop_match const match,
    std::optional<std::vector<std::string>> const& language) {
  if (fr.rtt_ == nullptr || !fr.is_scheduled()) {  // TODO added
    return std::nullopt;
  }

  auto const& tt = *fr.tt_;
  auto const* rtt = fr.rtt_;

  auto const call_to_alert = [&](n::alert_idx_t const x) -> api::Alert {
    return to_alert(rtt->alerts_, x, language);
  };

  auto alerts = std::vector<api::Alert>{};
  for (auto const& a : rtt->alerts_.get_alerts(tt, *rtt, fr, match)) {
    alerts.emplace_back(call_to_alert(a));
  }

  return alerts.empty() ? std::nullopt : std::optional{std::move(alerts)};
}

struct parent_name_hash {
  bool operator()(n::location_idx_t const l) const {
    return cista::hash(tt_->get_default_name(tt_->locations_.get_root_idx(l)));
  }
  n::timetable const* tt_{nullptr};
};

struct parent_name_eq {
  bool operator()(n::location_idx_t const a, n::location_idx_t const b) const {
    return tt_->get_default_name(tt_->locations_.get_root_idx(a)) ==
           tt_->get_default_name(tt_->locations_.get_root_idx(b));
  }
  n::timetable const* tt_{nullptr};
};

using unique_stop_map_t =
    hash_map<n::location_idx_t, bool, parent_name_hash, parent_name_eq>;

void get_is_unique_stop_name(n::rt::frun const& fr,
                             n::interval<n::stop_idx_t> const& stops,
                             unique_stop_map_t& is_unique) {
  is_unique.clear();
  for (auto const i : stops) {
    auto const [it, is_new] = is_unique.emplace(fr[i].get_location_idx(), true);
    if (!is_new) {
      it->second = false;
    }
  }
}

std::optional<api::TicketUrls> get_ticketing_urls(
    n::timetable const& tt,
    n::source_idx_t src,
    tag_lookup const& tags,
    n::rt::run_stop const& enter_stop,
    n::rt::run_stop const& exit_stop) {
  if (!enter_stop.fr_->is_scheduled()) {
    return std::nullopt;
  }

  if (tt.trip_ticketing_unavailable_.test(
          enter_stop.get_trip_idx(n::event_type::kDep))) {
    return std::nullopt;
  }

  if (tt.locations_.ticketing_unavailable_.test(
          enter_stop.get_location_idx()) ||
      tt.locations_.ticketing_unavailable_.test(exit_stop.get_location_idx())) {
    return std::nullopt;
  }

  auto const provider_idx = enter_stop.get_provider_idx(n::event_type::kDep);
  auto const route_id_idx = enter_stop.get_route_id_idx(n::event_type::kDep);

  auto ticketing_idx = n::ticketing_link_idx_t::invalid();
  auto const route_ticket_link =
      tt.route_ids_[src].route_id_ticketing_link_[route_id_idx];
  if (route_ticket_link != n::ticketing_link_idx_t::invalid()) {
    ticketing_idx = route_ticket_link;
  } else {
    auto provider = tt.providers_[provider_idx];
    if (provider.ticketing_link_ != n::ticketing_link_idx_t::invalid()) {
      ticketing_idx = provider.ticketing_link_;
    }
  }

  if (ticketing_idx == n::ticketing_link_idx_t::invalid()) {
    return std::nullopt;
  }

  auto const add_url_ticket_params = [&](std::string_view url) -> std::string {
    auto const service_date =
        tags.id_fragments(tt, enter_stop, n::event_type::kDep).start_date_;

    auto const location_ticketing_id =
        [&](n::rt::run_stop stop) -> std::optional<std::string_view> {
      auto const provider_ids =
          tt.location_ticketing_identifier_[stop.get_location_idx()];
      auto const provider_idx = exit_stop.get_provider_idx(n::event_type::kArr);

      auto const it = std::lower_bound(
          provider_ids.begin(), provider_ids.end(), provider_idx,
          [](auto const& a, n::provider_idx_t const p) { return a.first < p; });

      if (it != provider_ids.end() && it->first == provider_idx) {
        return tt.strings_.get(it->second);
      } else {
        return std::nullopt;
      }
    };

    auto const from_id = location_ticketing_id(enter_stop);
    auto const to_id = location_ticketing_id(exit_stop);

    auto const seq_num = [&](n::rt::run_stop const& s,
                             n::event_type const ev) -> std::string {
      auto const trip = s.get_trip_idx(ev);
      auto const trip_stops = [&]() {
        for (auto const& [t, stops] : tt.trip_transport_ranges_[trip]) {
          if (t == s.fr_->t_.t_idx_) {
            return stops;
          }
        }
        throw utl::fail("trip not part of transport");
      }();
      auto const seq_nums = nigiri::loader::gtfs::stop_seq_number_range{
          {tt.trip_stop_seq_numbers_[trip]},
          static_cast<n::stop_idx_t>(trip_stops.size())};
      return std::to_string(
          *(seq_nums.begin() +
            static_cast<unsigned>(s.stop_idx_ - trip_stops.from_)));
    };

    auto const from = from_id.has_value()
                          ? std::string{*from_id}
                          : seq_num(enter_stop, n::event_type::kDep);

    auto const to = to_id.has_value() ? std::string{*to_id}
                                      : seq_num(exit_stop, n::event_type::kArr);

    auto const to_json_array = [](std::string elem) -> std::string {
      auto array = boost::json::array{};
      array.push_back(boost::json::value{elem});
      return boost::json::serialize(array);
    };

    auto trip_ticketing_identifier_bucket =
        tt.trip_ticketing_identifier_[enter_stop.get_trip_idx(
            n::event_type::kDep)];
    auto const trip_id = std::string{
        trip_ticketing_identifier_bucket.empty()
            ? tags.get_trip_id(tt, enter_stop, n::event_type::kDep)
            : (tt.strings_.get(trip_ticketing_identifier_bucket.front()))};

    return std::string{
        (boost::url{boost::urls::parse_uri(url).value()}.params() =
             {
                 {"service_date", to_json_array(service_date)},
                 {"ticketing_trip_id", to_json_array(trip_id)},
                 {"from_ticketing_stop_time_id", to_json_array(from)},
                 {"to_ticketing_stop_time_id", to_json_array(to)},
                 {"boarding_time",
                  to_json_array(std::format(
                      "{:%FT%T+00:00}",
                      enter_stop.scheduled_time(n::event_type::kDep)))},
                 {"arrival_time",
                  to_json_array(std::format(
                      "{:%FT%T+00:00}",
                      exit_stop.scheduled_time(n::event_type::kArr)))},
             })
            .url()
            .buffer()};
  };

  auto const make =
      [&](std::string_view const link) -> std::optional<std::string> {
    return link.empty() ? std::nullopt
                        : std::optional{add_url_ticket_params(link)};
  };

  return api::TicketUrls{
      .web_ = make(tt.ticketing_links_.web_[ticketing_idx].view()),
      .android_ = make(tt.ticketing_links_.andoid_[ticketing_idx].view()),
      .ios_ = make(tt.ticketing_links_.ios_[ticketing_idx].view())};
}

api::Itinerary journey_to_response(
    osr::ways const* w,
    osr::lookup const* l,
    osr::platforms const* pl,
    n::timetable const& tt,
    tag_lookup const& tags,
    flex::flex_areas const* fl,
    elevators const* e,
    n::rt_timetable const* rtt,
    platform_matches_t const* matches,
    osr::elevation_storage const* elevations,
    n::shapes_storage const* shapes,
    gbfs::gbfs_routing_data& gbfs_rd,
    adr_ext const* ae,
    tz_map_t const* tz_map,
    n::routing::journey const& j_in,
    place_t const& start,
    place_t const& dest,
    street_routing_cache_t& cache,
    osr::bitvec<osr::node_idx_t>* blocked_mem,
    bool const car_transfers,
    osr_parameters const& osr_params,
    api::PedestrianProfileEnum const pedestrian_profile,
    api::ElevationCostsEnum const elevation_costs,
    bool const join_interlined_legs,
    bool const detailed_transfers,
    bool const detailed_legs,
    bool const with_fares,
    bool const with_scheduled_skipped_stops,
    double const timetable_max_matching_distance,
    double const max_matching_distance,
    unsigned const api_version,
    bool const ignore_start_rental_return_constraints,
    bool const ignore_dest_rental_return_constraints,
    n::lang_t const& lang,
    bool const set_itinerary_id_field,
    alternatives_context const& alternatives,
    std::chrono::nanoseconds* fares_time,
    one_to_many_view const states) {
  auto const itinerary_start_time = j_in.legs_.front().dep_time_;
  auto const itinerary_end_time = j_in.legs_.back().arr_time_;
  auto j = j_in;
  auto const is_zero_duration_offset = [](n::routing::journey::leg const& l) {
    return std::holds_alternative<n::routing::offset>(l.uses_) &&
           l.dep_time_ == l.arr_time_;
  };
  if (j.legs_.size() > 1U && is_zero_duration_offset(j.legs_.front())) {
    j.legs_.erase(j.legs_.begin());
  }
  if (j.legs_.size() > 1U && is_zero_duration_offset(j.legs_.back())) {
    j.legs_.pop_back();
  }
  utl::verify(!j_in.legs_.empty(), "journey without legs");

  auto fares = std::optional<fares_response>{};
  if (with_fares) {
    auto const fares_start = std::chrono::steady_clock::now();
    fares = get_fares(tt, rtt, j);
    if (fares_time != nullptr) {
      *fares_time += std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - fares_start);
    }
  }

  auto itinerary = api::Itinerary{
      .duration_ = to_seconds(itinerary_end_time - itinerary_start_time),
      .startTime_ = itinerary_start_time,
      .endTime_ = itinerary_end_time,
      .transfers_ = std::max(
          static_cast<std::iterator_traits<
              decltype(j.legs_)::iterator>::difference_type>(0),
          utl::count_if(
              j.legs_,
              [](n::routing::journey::leg const& leg) {
                return holds_alternative<n::routing::journey::run_enter_exit>(
                           leg.uses_) ||
                       odm::is_odm_leg(leg, kOdmTransportMode) ||
                       odm::is_odm_leg(leg, kRideSharingTransportMode);
              }) -
              1),
      .fareTransfers_ =
          fares.has_value()
              ? std::optional{std::move(fares->api_fare_transfers_)}
              : std::nullopt,
      .feedFares_ = fares.has_value()
                        ? std::optional{std::move(fares->api_feed_fares_)}
                        : std::nullopt};

  auto const append = [&](api::Itinerary&& x) {
    itinerary.legs_.insert(end(itinerary.legs_),
                           std::move_iterator{begin(x.legs_)},
                           std::move_iterator{end(x.legs_)});
  };

  auto const get_first_run_tz = [&]() -> std::optional<std::string> {
    if (j.legs_.size() < 2) {
      return std::nullopt;
    }
    auto const osm_tz = get_tz(tt, ae, tz_map, j.legs_[1].from_);
    if (osm_tz != nullptr) {
      return std::optional{osm_tz->name()};
    }
    return utl::visit(
        j.legs_[1].uses_, [&](n::routing::journey::run_enter_exit const& x) {
          return n::rt::frun{tt, rtt, x.r_}[0].get_tz_name(n::event_type::kDep);
        });
  };

  auto const render_alternatives =
      [&](std::vector<n::routing::journey> const& alt_journeys,
          bool const arrive_by = false) {
        // Alternatives of an arriveBy query: kStart/kEnd and the
        // retained searches refer to the opposite places.
        auto const& alt_start = arrive_by ? dest : start;
        auto const& alt_dest = arrive_by ? start : dest;
        auto const alt_states = one_to_many_view{states.searches_, arrive_by};
        return utl::to_vec(alt_journeys, [&](n::routing::journey const& alt) {
          auto const& alt_from_loc = alt.legs_.front().from_;
          auto const& alt_to_loc = alt.legs_.back().to_;
          return journey_to_response(
                     w, l, pl, tt, tags, fl, e, rtt, matches, elevations,
                     shapes, gbfs_rd, ae, tz_map, alt,
                     n::is_special(alt_from_loc)
                         ? alt_start
                         : place_t{tt_location{alt_from_loc}},
                     n::is_special(alt_to_loc)
                         ? alt_dest
                         : place_t{tt_location{alt_to_loc}},
                     cache, blocked_mem, car_transfers, osr_params,
                     pedestrian_profile, elevation_costs, join_interlined_legs,
                     detailed_transfers, detailed_legs, with_fares,
                     with_scheduled_skipped_stops,
                     timetable_max_matching_distance, max_matching_distance,
                     api_version, ignore_start_rental_return_constraints,
                     ignore_dest_rental_return_constraints, lang, false, {},
                     nullptr, alt_states)
              .legs_;
        });
      };

  auto const attach_alternatives = [&](api::Leg& leg,
                                       std::size_t const j_leg_idx) {
    leg.alternatives_ = utl::visit(
        alternatives, render_alternatives, [&](query_alternatives const& a) {
          return render_alternatives(n::routing::get_leg_alternatives(
                                         tt, rtt, a.query_, j, j_leg_idx,
                                         a.num_alternatives_, a.direct_cache_),
                                     a.arrive_by_);
        });
  };

  for (auto const [j_leg_idx, j_leg] : utl::enumerate(j.legs_)) {
    auto const pred =
        itinerary.legs_.empty() ? nullptr : &itinerary.legs_.back();
    auto const fallback_tz =
        pred == nullptr ? get_first_run_tz() : pred->to_.tz_;
    auto const from =
        pred == nullptr
            ? to_place(&tt, &tags, w, pl, matches, ae, tz_map, lang,
                       tt_location{j_leg.from_}, start, dest, "", fallback_tz)
            : pred->to_;
    auto const to =
        to_place(&tt, &tags, w, pl, matches, ae, tz_map, lang,
                 tt_location{j_leg.to_}, start, dest, "", fallback_tz);

    auto is_unique =
        unique_stop_map_t{0U, parent_name_hash{&tt}, parent_name_eq{&tt}};
    auto const to_place = [&](n::rt::run_stop const& s,
                              n::event_type const ev_type) {
      auto p = ::motis::to_place(&tt, &tags, w, pl, matches, ae, tz_map, lang,
                                 s, start, dest, ev_type);
      p.alerts_ = get_alerts(
          n::rt::frun{tt,
                      rtt,
                      {.t_ = s.fr_->t_,
                       .stop_range_ = {s.stop_idx_, static_cast<n::stop_idx_t>(
                                                        s.stop_idx_ + 1U)},
                       .rt_ = s.fr_->rt_}},
          n::alert_stop_match::kStopMatch, lang);
      if (!utl::lookup(is_unique, s.get_location_idx()).value_or(true)) {
        p.name_ =
            tt.translate(lang, tt.locations_.names_[s.get_location_idx()]);
      }
      return p;
    };

    utl::visit(
        j_leg.uses_,
        [&](n::routing::journey::run_enter_exit const& t) {
          auto const fr = n::rt::frun{tt, rtt, t.r_};
          auto is_first_part = true;
          auto const write_run_leg = [&](auto, n::interval<n::stop_idx_t> const
                                                   subrange) {
            auto const common_stops = subrange.intersect(t.stop_range_);
            if (common_stops.size() <= 1) {
              return;
            }

            get_is_unique_stop_name(fr, common_stops, is_unique);

            auto const enter_stop = fr[common_stops.from_];
            auto const exit_stop = fr[common_stops.to_ - 1U];
            auto const color = enter_stop.get_route_color(n::event_type::kDep);
            auto const& agency = enter_stop.get_provider(n::event_type::kDep);
            auto const fare_indices =
                fares.and_then([&](fares_response const& f) {
                  return get_fare_indices(f.feed_fares_, j_leg);
                });

            auto const check_flag_enter_exit = [&](n::route_flag const f) {
              return enter_stop.is_flag_set(f, nigiri::event_type::kDep) &&
                     exit_stop.is_flag_set(f, nigiri::event_type::kArr);
            };

            auto& leg = itinerary.legs_.emplace_back(api::Leg{
                .mode_ = to_mode(enter_stop.get_clasz(n::event_type::kDep),
                                 api_version),
                .from_ = bwd_compat_lvl_adjust(
                    to_place(enter_stop, n::event_type::kDep), api_version),
                .to_ = bwd_compat_lvl_adjust(
                    to_place(exit_stop, n::event_type::kArr), api_version),
                .duration_ = std::chrono::duration_cast<std::chrono::seconds>(
                                 exit_stop.time(n::event_type::kArr) -
                                 enter_stop.time(n::event_type::kDep))
                                 .count(),
                .startTime_ = enter_stop.time(n::event_type::kDep),
                .endTime_ = exit_stop.time(n::event_type::kArr),
                .scheduledStartTime_ =
                    enter_stop.scheduled_time(n::event_type::kDep),
                .scheduledEndTime_ =
                    exit_stop.scheduled_time(n::event_type::kArr),
                .realTime_ = enter_stop.has_rt_data(n::event_type::kDep) ||
                             exit_stop.has_rt_data(n::event_type::kArr),
                .scheduled_ = fr.is_scheduled(),
                .interlineWithPreviousLeg_ = !is_first_part,
                .headsign_ = std::string{enter_stop.direction(
                    lang, n::event_type::kDep)},
                .tripFrom_ =
                    [&]() {
                      auto const first =
                          exit_stop.get_first_trip_stop(n::event_type::kArr);
                      auto p = bwd_compat_lvl_adjust(
                          to_place(first, n::event_type::kDep), api_version);
                      p.departure_ = first.time(n::event_type::kDep);
                      p.scheduledDeparture_ =
                          first.scheduled_time(n::event_type::kDep);
                      return p;
                    }(),
                .tripTo_ =
                    [&]() {
                      auto const last =
                          enter_stop.get_last_trip_stop(n::event_type::kDep);
                      auto p = bwd_compat_lvl_adjust(
                          to_place(last, n::event_type::kArr), api_version);
                      p.arrival_ = last.time(n::event_type::kArr);
                      p.scheduledArrival_ =
                          last.scheduled_time(n::event_type::kArr);
                      return p;
                    }(),
                .category_ =
                    enter_stop.get_category(n::event_type::kDep)
                        .transform([&](nigiri::category_idx_t const c) {
                          auto const& cat = tt.categories_.at(c);
                          return api::Category{
                              .id_ = std::string{tt.strings_.get(cat.id_)},
                              .name_ =
                                  std::string{tt.translate(lang, cat.name_)},
                              .shortName_ = std::string{tt.translate(
                                  lang, cat.short_name_)},
                          };
                        }),
                .routeId_ = tags.route_id(enter_stop, n::event_type::kDep),
                .routeUrl_ = std::string{enter_stop.route_url(
                    n::event_type::kDep, lang)},
                .directionId_ =
                    enter_stop.get_direction_id(n::event_type::kDep) == 0 ? "0"
                                                                          : "1",
                .routeColor_ = to_str(color.color_),
                .routeTextColor_ = to_str(color.text_color_),
                .routeType_ =
                    enter_stop.route_type(n::event_type::kDep)
                        .transform([](auto&& x) { return to_idx(x); }),
                .agencyName_ = std::string{tt.translate(lang, agency.name_)},
                .agencyUrl_ = std::string{tt.translate(lang, agency.url_)},
                .agencyFareUrl_ =
                    std::string{tt.translate(lang, agency.fare_url_)},
                .agencyId_ =
                    std::string{tt.strings_.try_get(agency.id_).value_or("?")},
                .tripId_ = tags.id(tt, enter_stop, n::event_type::kDep),
                .routeShortName_ = {std::string{
                    api_version > 3
                        ? enter_stop.route_short_name(n::event_type::kDep, lang)
                        : enter_stop.display_name(n::event_type::kDep, lang)}},
                .routeLongName_ = {std::string{
                    enter_stop.route_long_name(n::event_type::kDep, lang)}},
                .tripShortName_ = {std::string{
                    enter_stop.trip_short_name(n::event_type::kDep, lang)}},
                .displayName_ = {std::string{
                    enter_stop.display_name(n::event_type::kDep, lang)}},
                .cancelled_ = fr.is_cancelled(),
                .source_ = fmt::to_string(fr.dbg()),
                .fareTransferIndex_ = fare_indices.transform(
                    [](auto&& x) { return x.fare_transfer_idx_; }),
                .effectiveFareLegIndex_ = fare_indices.transform(
                    [](auto&& x) { return x.effective_fare_leg_idx_; }),
                .feedFaresIndex_ = fare_indices.transform(
                    [](auto&& x) { return x.feed_fares_idx_; }),
                .feedFareLegIndex_ = fare_indices.transform(
                    [](auto&& x) { return x.feed_fare_leg_idx_; }),
                .alerts_ = get_alerts(n::rt::frun{tt,
                                                  rtt,
                                                  {.t_ = fr.t_,
                                                   .stop_range_ = common_stops,
                                                   .rt_ = fr.rt_}},
                                      n::alert_stop_match::kStopMatch, lang),
                .loopedCalendarSince_ =
                    enter_stop.looped_calendar_since(n::event_type::kDep),
                .bikesAllowed_ = check_flag_enter_exit(nigiri::kBikesAllowed),
                .wheelchairAccessible_ =
                    check_flag_enter_exit(nigiri::kWheelchairAccessible)
                        ? api::WheelchairAccessibilityEnum::ACCESSIBLE
                        : api::WheelchairAccessibilityEnum::NOT_ACCESSIBLE,
                .reservation_ =
                    check_flag_enter_exit(nigiri::kReservationNotRequired)
                        ? api::ReservationEnum::NONE
                        : api::ReservationEnum::COMPULSORY,

                .ticketUrls_ = get_ticketing_urls(tt, fr.id().src_, tags,
                                                  enter_stop, exit_stop)});

            auto const attributes =
                tt.attribute_combinations_[enter_stop.get_attribute_combination(
                    n::event_type::kDep)];
            if (!leg.alerts_ && !attributes.empty()) {
              leg.alerts_ = std::vector<api::Alert>{};
            }
            for (auto const& a : attributes) {
              leg.alerts_->push_back(api::Alert{
                  .code_ = std::string{tt.attributes_[a].code_.view()},
                  .headerText_ = std::string{
                      tt.translate(lang, tt.attributes_[a].text_)}});
            }

            leg.from_.vertexType_ = api::VertexTypeEnum::TRANSIT;
            leg.from_.departure_ = leg.startTime_;
            leg.from_.scheduledDeparture_ = leg.scheduledStartTime_;
            leg.to_.vertexType_ = api::VertexTypeEnum::TRANSIT;
            leg.to_.arrival_ = leg.endTime_;
            leg.to_.scheduledArrival_ = leg.scheduledEndTime_;
            if (detailed_legs) {
              auto polyline = geo::polyline{};
              fr.for_each_shape_point(
                  shapes, common_stops,
                  [&](geo::latlng const& pos) { polyline.emplace_back(pos); });
              leg.legGeometry_ = api_version == 1 ? to_polyline<7>(polyline)
                                                  : to_polyline<6>(polyline);
            } else {
              leg.legGeometry_ = empty_polyline();
            }

            auto const first =
                static_cast<n::stop_idx_t>(common_stops.from_ + 1U);
            auto const last = static_cast<n::stop_idx_t>(common_stops.to_ - 1U);
            leg.intermediateStops_ = std::vector<api::Place>{};
            for (auto i = first; i < last; ++i) {
              auto const stop = fr[i];
              if (!with_scheduled_skipped_stops &&
                  !stop.get_scheduled_stop().in_allowed() &&
                  !stop.get_scheduled_stop().out_allowed() &&
                  !stop.in_allowed() && !stop.out_allowed()) {
                continue;
              }
              auto& p =
                  leg.intermediateStops_->emplace_back(bwd_compat_lvl_adjust(
                      to_place(stop, n::event_type::kDep), api_version));
              p.departure_ = stop.time(n::event_type::kDep);
              p.scheduledDeparture_ = stop.scheduled_time(n::event_type::kDep);
              p.arrival_ = stop.time(n::event_type::kArr);
              p.scheduledArrival_ = stop.scheduled_time(n::event_type::kArr);
            }

            if (is_first_part) {
              attach_alternatives(leg, j_leg_idx);
            }

            is_first_part = false;
          };

          if (join_interlined_legs) {
            write_run_leg(n::trip_idx_t{}, t.stop_range_);
          } else {
            fr.for_each_trip(write_run_leg);
          }
        },
        [&](n::footpath) {
          append(
              w && l && detailed_transfers
                  ? street_routing(
                        *w, *l, e, elevations, lang, from, to,
                        default_output{*w, car_transfers
                                               ? osr::search_profile::kCar
                                               : to_profile(api::ModeEnum::WALK,
                                                            pedestrian_profile,
                                                            elevation_costs)},
                        j_leg.dep_time_, j_leg.arr_time_,
                        car_transfers ? 250.0 : timetable_max_matching_distance,
                        osr_params, cache, *blocked_mem, api_version, true,
                        std::chrono::duration_cast<std::chrono::seconds>(
                            j_leg.arr_time_ - j_leg.dep_time_) +
                            std::chrono::minutes{10})
                  : dummy_itinerary(from, to, api::ModeEnum::WALK,
                                    j_leg.dep_time_, j_leg.arr_time_,
                                    api_version));
        },
        [&](n::routing::offset const x) {
          auto const mode = x.mode();
          if (w == nullptr || l == nullptr || is_client_offset(mode)) {
            // no OSM data loaded (e.g. `radius` offsets) or client-provided
            // offset (duration only, no path) -> crow-fly leg
            append(dummy_itinerary(from, to, to_mode(mode), j_leg.dep_time_,
                                   j_leg.arr_time_, api_version));
            return;
          }

          // Offsets came from a one-to-many search from the start/dest
          // place -> reconstruct from it instead of routing again.
          auto const precomputed =
              states.find(j_leg.from_, j_leg.to_, mode, x.target());

          auto out = std::unique_ptr<output>{};
          if (to_mode(mode) == api::ModeEnum::FLEX) {
            utl::verify(precomputed.flex_additional_nodes_ != nullptr,
                        "flex leg without a retained search");
            out = std::make_unique<flex::flex_output>(
                *w, pl, matches, ae, tz_map, tags, tt, rtt, *fl,
                std::vector{flex::mode_payload{mode.payload_}},
                *precomputed.flex_additional_nodes_,
                precomputed.flex_additional_nodes_->to_sharing_data());
          } else if (to_mode(mode) == api::ModeEnum::RENTAL) {
            auto const is_pre_transit = pred == nullptr;
            out = std::make_unique<gbfs::gbfs_output>(
                *w, gbfs_rd, gbfs_rd.get_products_ref(mode.payload_),
                is_pre_transit ? ignore_start_rental_return_constraints
                               : ignore_dest_rental_return_constraints);
          } else {
            out = std::make_unique<default_output>(*w, mode);
          }

          append(street_routing(
              *w, *l, e, elevations, lang, from, to, *out, j_leg.dep_time_,
              j_leg.arr_time_, max_matching_distance, osr_params, cache,
              *blocked_mem, api_version, detailed_legs,
              std::chrono::duration_cast<std::chrono::seconds>(
                  j_leg.arr_time_ - j_leg.dep_time_) +
                  std::chrono::minutes{5},
              precomputed));
        });
  }

  cleanup_intermodal(itinerary);

  if (set_itinerary_id_field) {
    itinerary.id_ = generate_itinerary_id(j, tags, tt, rtt, w, pl, matches, ae,
                                          tz_map, start, dest);
  }

  return itinerary;
}

}  // namespace motis
