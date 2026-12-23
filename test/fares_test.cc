#include "gtest/gtest.h"

#include <filesystem>
#include <optional>
#include <vector>

#include "utl/init_from.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/data.h"
#include "motis/endpoints/refresh_itinerary.h"
#include "motis/endpoints/routing.h"
#include "motis/import.h"

using namespace motis;

namespace {

// Boston (America/New_York, EDT = UTC-4): subway Red A -> B 10:00-10:30, then
// bus 1 B -> C 10:35-11:00. The networks are only defined via routes.txt
// network_id (no networks.txt), as allowed by the GTFS spec. Each network
// sells a cash and a CharlieCard product. Subway -> bus within 2h costs 0.50
// (A+AB with transfer product: the bus is included) for card holders only.
constexpr auto const kFaresGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
MBTA,MBTA,https://mbta.com,America/New_York

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
everyday,1,1,1,1,1,1,1,20190101,20191231

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
A,A,42.35,-71.06,0,
B,B,42.36,-71.05,0,
C,C,42.37,-71.04,0,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type,network_id
Red,MBTA,Red,Red Line,,1,rapid_transit
1,MBTA,1,Bus 1,,3,local_bus

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
Red,everyday,T1,T1,
1,everyday,T2,T2,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,A,1,0,0
T1,10:30:00,10:30:00,B,2,0,0
T2,10:35:00,10:35:00,B,1,0,0
T2,11:00:00,11:00:00,C,2,0,0

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
cash,Cash,0
card,CharlieCard,2

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
prod_rapid_transit_cash,Subway Cash,cash,2.40,USD
prod_rapid_transit_card,Subway Card,card,2.90,USD
prod_local_bus_cash,Bus Cash,cash,1.70,USD
prod_local_bus_card,Bus Card,card,1.90,USD
prod_transfer,Transfer,card,0.50,USD

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
leg_rapid_transit_cash,rapid_transit,prod_rapid_transit_cash
leg_rapid_transit_card,rapid_transit,prod_rapid_transit_card
leg_local_bus_cash,local_bus,prod_local_bus_cash
leg_local_bus_card,local_bus,prod_local_bus_card

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
leg_rapid_transit_card,leg_local_bus_card,,7200,1,0,prod_transfer
)";

std::vector<std::vector<std::string>> product_names(
    api::FareTransfer const& t) {
  auto names = std::vector<std::vector<std::string>>{};
  for (auto const& rules : t.effectiveFareLegProducts_) {
    auto& leg = names.emplace_back();
    for (auto const& products : rules) {
      for (auto const& p : products) {
        leg.push_back(p.name_);
      }
    }
  }
  return names;
}

}  // namespace

TEST(motis, routing_fares) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_fares", ec);

  auto const c =
      config{.server_ = {{.web_folder_ = "ui/build", .n_threads_ = 1U}},
             .timetable_ = config::timetable{
                 .first_day_ = "2019-05-01",
                 .num_days_ = 2,
                 .extend_missing_footpaths_ = false,
                 .datasets_ = {{"test", {.path_ = std::string{kFaresGTFS}}}}}};
  import(c, "test/data_fares");
  auto d = data{"test/data_fares", c};
  auto const routing = utl::init_from<ep::routing>(d).value();

  // 10:00 EDT = 14:00Z: subway T1 to B, bus T2 to C. The first itinerary is
  // the one of May 1 (the search may also find the trips of May 2).
  auto const res = routing(
      "?fromPlace=test_A&toPlace=test_C"
      "&time=2019-05-01T14:00Z"
      "&timetableView=false"
      "&withFares=true");
  ASSERT_FALSE(res.itineraries_.empty());
  auto const& it = res.itineraries_.front();

  auto transit = std::vector<std::int64_t>{};
  for (auto i = 0U; i != it.legs_.size(); ++i) {
    if (it.legs_[i].tripId_.has_value()) {
      transit.push_back(static_cast<std::int64_t>(i));
    }
  }
  ASSERT_EQ(2U, transit.size());
  auto const& subway = it.legs_[static_cast<std::size_t>(transit[0])];
  auto const& bus = it.legs_[static_cast<std::size_t>(transit[1])];

  // fareTransfers lists the fare transfers of the default traveler, who takes
  // the card transfer (2.90 + 0.50 = 3.40 < 2.40 + 1.70). Only the card
  // products take part in the transfer, so the cash products are not listed
  // as alternatives. Amounts are in currency units (not thousandths).
  ASSERT_TRUE(it.fareTransfers_.has_value());
  ASSERT_EQ(1U, it.fareTransfers_->size());
  auto const& t = it.fareTransfers_->front();
  EXPECT_EQ(api::FareTransferRuleEnum::A_AB, t.rule_);
  EXPECT_EQ(
      (std::vector<std::vector<std::string>>{{"Subway Card"}, {"Bus Card"}}),
      product_names(t));
  ASSERT_TRUE(t.transferProducts_.has_value());
  ASSERT_EQ(1U, t.transferProducts_->size());
  EXPECT_EQ("Transfer", t.transferProducts_->front().name_);
  EXPECT_DOUBLE_EQ(2.9, t.effectiveFareLegProducts_[0][0][0].amount_);
  EXPECT_DOUBLE_EQ(0.5, t.transferProducts_->front().amount_);
  EXPECT_EQ("USD", t.effectiveFareLegProducts_[0][0][0].currency_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, subway.fareTransferIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, subway.effectiveFareLegIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, bus.fareTransferIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{1}, bus.effectiveFareLegIndex_);

  // fareOptions: one per grouping, with the combinations of rider category and
  // fare media it is the cheapest for. Option 0 has the grouping of
  // fareTransfers: cheapest for the default traveler and CharlieCard holders.
  ASSERT_TRUE(it.fareOptions_.has_value());
  ASSERT_EQ(2U, it.fareOptions_->size());
  auto const& card = (*it.fareOptions_)[0];
  EXPECT_EQ(*it.fareTransfers_, card.fareTransfers_);
  ASSERT_EQ(2U, card.profiles_.size());
  // Totals per profile: subway card product + transfer product (the bus is
  // included in the transfer) = 2.90 + 0.50.
  EXPECT_FALSE(card.profiles_[0].riderCategory_.has_value());
  EXPECT_FALSE(card.profiles_[0].media_.has_value());
  EXPECT_EQ(std::optional{3.4}, card.profiles_[0].totalAmount_);
  EXPECT_EQ(std::optional<std::string>{"USD"}, card.profiles_[0].currency_);
  EXPECT_EQ(std::optional{3.4}, card.profiles_[1].totalAmount_);
  EXPECT_FALSE(card.profiles_[1].riderCategory_.has_value());
  ASSERT_TRUE(card.profiles_[1].media_.has_value());
  EXPECT_EQ(std::optional<std::string>{"CharlieCard"},
            card.profiles_[1].media_->fareMediaName_);

  // Option 1: cash travelers pay both legs separately (2.40 + 1.70 = 4.10).
  // Separate legs keep all their rules: the cash and the card products.
  auto const& cash = (*it.fareOptions_)[1];
  ASSERT_EQ(1U, cash.profiles_.size());
  ASSERT_TRUE(cash.profiles_[0].media_.has_value());
  EXPECT_EQ(std::optional<std::string>{"Cash"},
            cash.profiles_[0].media_->fareMediaName_);
  ASSERT_EQ(2U, cash.fareTransfers_.size());
  EXPECT_FALSE(cash.fareTransfers_[0].rule_.has_value());
  EXPECT_FALSE(cash.fareTransfers_[1].rule_.has_value());
  EXPECT_EQ(
      (std::vector<std::vector<std::string>>{{"Subway Cash", "Subway Card"}}),
      product_names(cash.fareTransfers_[0]));
  EXPECT_EQ((std::vector<std::vector<std::string>>{{"Bus Cash", "Bus Card"}}),
            product_names(cash.fareTransfers_[1]));
  EXPECT_EQ(std::optional{4.1}, cash.profiles_[0].totalAmount_);
  EXPECT_EQ(std::optional<std::string>{"USD"}, cash.profiles_[0].currency_);

  // Reconstructing the itinerary from its id (refresh endpoint, e.g. on a page
  // reload in the UI) computes the same fares over all its transit legs.
  auto const refresh = utl::init_from<ep::refresh_itinerary>(d).value();
  auto query = api::refreshItinerary_params{};
  query.itineraryId_ = it.id_;
  query.withFares_ = true;
  auto const re = refresh(query.to_url("?"));
  EXPECT_EQ(it.fareTransfers_, re.fareTransfers_);
  EXPECT_EQ(it.fareOptions_, re.fareOptions_);
  auto re_transit = std::vector<api::Leg const*>{};
  for (auto const& l : re.legs_) {
    if (l.tripId_.has_value()) {
      re_transit.push_back(&l);
    }
  }
  ASSERT_EQ(2U, re_transit.size());
  EXPECT_EQ(subway.fareTransferIndex_, re_transit[0]->fareTransferIndex_);
  EXPECT_EQ(subway.effectiveFareLegIndex_,
            re_transit[0]->effectiveFareLegIndex_);
  EXPECT_EQ(bus.fareTransferIndex_, re_transit[1]->fareTransferIndex_);
  EXPECT_EQ(bus.effectiveFareLegIndex_, re_transit[1]->effectiveFareLegIndex_);

  // Without withFares, the reconstructed itinerary has no fare information.
  query.withFares_ = false;
  EXPECT_FALSE(refresh(query.to_url("?")).fareTransfers_.has_value());
}
