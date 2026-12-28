#include "gtest/gtest.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "utl/helpers/algorithm.h"
#include "utl/init_from.h"
#include "utl/to_vec.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/data.h"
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

// Product of the feed fares' product table.
api::FareProduct const& product(api::FeedFares const& feed_fares,
                                std::int64_t const product_idx) {
  return feed_fares.products_.at(static_cast<std::size_t>(product_idx));
}

// Names of the products at `product_indices` in the feed fares' product table.
std::vector<std::string> product_names(
    api::FeedFares const& feed_fares,
    std::vector<std::int64_t> const& product_indices) {
  return utl::to_vec(product_indices, [&](std::int64_t const product_idx) {
    return product(feed_fares, product_idx).name_;
  });
}

// Per effective fare leg of the fare transfer: the names of its products.
std::vector<std::vector<std::string>> leg_product_names(
    api::FeedFares const& feed_fares,
    api::FareOption const& o,
    api::FeedFareTransfer const& t) {
  return utl::to_vec(t.effectiveFareLegIndices_, [&](std::int64_t const i) {
    return product_names(feed_fares, o.effectiveFareLegProducts_.at(
                                         static_cast<std::size_t>(i)));
  });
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

  // Fares of one feed. Its options: one per grouping into fare
  // transfers, with the combinations of rider category and fare media it is the
  // cheapest for. Amounts are in currency units (not thousandths).
  ASSERT_TRUE(it.feedFares_.has_value());
  ASSERT_EQ(1U, it.feedFares_->size());
  auto const& feed_fares = it.feedFares_->front();
  auto const& options = feed_fares.options_;
  ASSERT_EQ(2U, options.size());

  // The options reference their products by index into the feed fares'
  // product table, which lists each product row once: subway cash and card,
  // bus cash and card, and the transfer product.
  EXPECT_EQ(5U, feed_fares.products_.size());

  // Option 0 is the default traveler's: the card transfer (2.90 + 0.50 = 3.40 <
  // 2.40 + 1.70). Only the card products take part in the transfer, so the cash
  // products are not listed as alternatives.
  auto const& card = options[0];
  ASSERT_EQ(1U, card.fareTransfers_.size());
  auto const& t = card.fareTransfers_.front();
  // One change (subway -> bus): one list of transfer products. A+AB: the
  // subway needs its own product, the bus is covered by the transfer.
  EXPECT_EQ(std::vector<std::int64_t>{1}, card.coveredFareLegs_);
  // The transfer covers effective fare legs 0 (subway) and 1 (bus).
  EXPECT_EQ((std::vector<std::int64_t>{0, 1}), t.effectiveFareLegIndices_);
  EXPECT_EQ(
      (std::vector<std::vector<std::string>>{{"Subway Card"}, {"Bus Card"}}),
      leg_product_names(feed_fares, card, t));
  ASSERT_EQ(1U, t.transferProducts_.size());
  ASSERT_EQ(1U, t.transferProducts_.front().size());
  auto const& transfer_product =
      product(feed_fares, t.transferProducts_.front().front());
  EXPECT_EQ("Transfer", transfer_product.name_);
  EXPECT_DOUBLE_EQ(0.5, transfer_product.amount_);
  auto const& subway_card =
      product(feed_fares, card.effectiveFareLegProducts_[0][0]);
  EXPECT_DOUBLE_EQ(2.9, subway_card.amount_);
  EXPECT_EQ("prod_rapid_transit_card", subway_card.id_);
  EXPECT_EQ("USD", subway_card.currency_);

  // Both legs belong to feed fares 0: effective fare legs 0 (subway) and 1
  // (bus), the same positions in every option.
  EXPECT_EQ(std::optional<std::int64_t>{0}, subway.feedFaresIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, subway.feedFareLegIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, bus.feedFaresIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{1}, bus.feedFareLegIndex_);

  // Deprecated fields (API v2.11.4): the default profile's fare transfers of
  // all feeds, here the card transfer (A+AB with the transfer product). Legs
  // reference their transfer and their position inside it.
  ASSERT_TRUE(it.fareTransfers_.has_value());
  ASSERT_EQ(1U, it.fareTransfers_->size());
  auto const& legacy = it.fareTransfers_->front();
  EXPECT_EQ(std::optional{api::FareTransferRuleEnum::A_AB}, legacy.rule_);
  ASSERT_TRUE(legacy.transferProducts_.has_value());
  ASSERT_EQ(1U, legacy.transferProducts_->size());
  EXPECT_EQ("Transfer", legacy.transferProducts_->front().name_);
  ASSERT_EQ(2U, legacy.effectiveFareLegProducts_.size());
  EXPECT_EQ("Subway Card", legacy.effectiveFareLegProducts_[0][0][0].name_);
  EXPECT_EQ("Bus Card", legacy.effectiveFareLegProducts_[1][0][0].name_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, subway.fareTransferIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, subway.effectiveFareLegIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, bus.fareTransferIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{1}, bus.effectiveFareLegIndex_);

  // Option 0 is the cheapest for the default traveler and CharlieCard holders.
  // Totals per profile: subway card product + transfer product (the bus is
  // included in the transfer) = 2.90 + 0.50.
  ASSERT_EQ(2U, card.profiles_.size());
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
  auto const& cash = options[1];
  ASSERT_EQ(1U, cash.profiles_.size());
  ASSERT_TRUE(cash.profiles_[0].media_.has_value());
  EXPECT_EQ(std::optional<std::string>{"Cash"},
            cash.profiles_[0].media_->fareMediaName_);
  ASSERT_EQ(2U, cash.fareTransfers_.size());
  EXPECT_TRUE(cash.fareTransfers_[0].transferProducts_.empty());
  EXPECT_TRUE(cash.fareTransfers_[1].transferProducts_.empty());
  EXPECT_TRUE(cash.coveredFareLegs_.empty());
  EXPECT_EQ(std::vector<std::int64_t>{0},
            cash.fareTransfers_[0].effectiveFareLegIndices_);
  EXPECT_EQ(std::vector<std::int64_t>{1},
            cash.fareTransfers_[1].effectiveFareLegIndices_);
  EXPECT_EQ(
      (std::vector<std::vector<std::string>>{{"Subway Cash", "Subway Card"}}),
      leg_product_names(feed_fares, cash, cash.fareTransfers_[0]));
  EXPECT_EQ((std::vector<std::vector<std::string>>{{"Bus Cash", "Bus Card"}}),
            leg_product_names(feed_fares, cash, cash.fareTransfers_[1]));
  EXPECT_EQ(std::optional{4.1}, cash.profiles_[0].totalAmount_);
  EXPECT_EQ(std::optional<std::string>{"USD"}, cash.profiles_[0].currency_);

  // Every leg has a product, so no unpriced fare legs.
  EXPECT_TRUE(
      utl::none_of(card.profiles_[0].pickedProducts_,
                   [](api::PickedProducts const& x) { return x.unpriced_; }));

  // Products picked for the totals, per effective fare leg (0 subway, 1 bus;
  // "" = nothing picked).
  // CharlieCard holders: the subway card product, and the transfer product for
  // the change into the bus (the bus itself is covered by the transfer):
  // 2.90 + 0.50 = 3.40. Cash travelers: both cash products, no transfer
  // products: 2.40 + 1.70 = 4.10.
  using names_t = std::vector<std::string>;
  auto const picked_leg_product_names = [&](api::FareProfile const& p) {
    return utl::to_vec(p.pickedProducts_, [&](api::PickedProducts const& x) {
      return x.legProduct_.has_value()
                 ? product(feed_fares, *x.legProduct_).name_
                 : "";
    });
  };
  auto const picked_transfer_product_names = [&](api::FareProfile const& p) {
    return utl::to_vec(p.pickedProducts_, [&](api::PickedProducts const& x) {
      return x.transferProduct_.has_value()
                 ? product(feed_fares, *x.transferProduct_).name_
                 : "";
    });
  };
  EXPECT_EQ((names_t{"Subway Card", ""}),
            picked_leg_product_names(card.profiles_[1]));
  EXPECT_EQ((names_t{"", "Transfer"}),
            picked_transfer_product_names(card.profiles_[1]));
  EXPECT_EQ((names_t{"Subway Cash", "Bus Cash"}),
            picked_leg_product_names(cash.profiles_[0]));
  EXPECT_EQ((names_t{"", ""}),
            picked_transfer_product_names(cash.profiles_[0]));

  // Fare media of the picked products: CharlieCard for the card transfer,
  // Cash for the separate cash legs.
  auto const picked_media = [&](api::FareProfile const& p) {
    auto names = std::vector<std::string>{};
    for (auto const& picked : p.pickedProducts_) {
      for (auto const& product_idx :
           {picked.legProduct_, picked.transferProduct_}) {
        if (product_idx.has_value()) {
          auto const& media = product(feed_fares, *product_idx).media_;
          names.push_back(media.has_value() ? media->fareMediaName_.value_or("")
                                            : "");
        }
      }
    }
    return names;
  };
  EXPECT_EQ((std::vector<std::string>{"CharlieCard", "CharlieCard"}),
            picked_media(card.profiles_[1]));
  EXPECT_EQ((std::vector<std::string>{"Cash", "Cash"}),
            picked_media(cash.profiles_[0]));
}

namespace {

// Two fare sources: feed "a" runs subway Red A -> B 10:00-10:30 (Cash 2.40 or
// CharlieCard 2.90), feed "b" runs bus 7 from B2 (13 m from B, linked by a
// footpath) to C2 10:40-11:00 with its own media (B-Card 1.55, Cash 2.00).
// Both feeds call their media "Cash", but rider categories and fare media
// belong to one feed: each feed gets its own feed fares.
constexpr auto const kFeedA = R"(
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

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type,network_id
Red,MBTA,Red,Red Line,,1,rapid_transit

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
Red,everyday,T1,T1,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,A,1,0,0
T1,10:30:00,10:30:00,B,2,0,0

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
cash,Cash,0
card,CharlieCard,2

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
prod_cash,Subway Cash,cash,2.40,USD
prod_card,Subway Card,card,2.90,USD

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
leg_cash,rapid_transit,prod_cash
leg_card,rapid_transit,prod_card
)";

constexpr auto const kFeedB = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
CB,County Bus,https://example.com,America/New_York

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
everyday,1,1,1,1,1,1,1,20190101,20191231

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
B2,B2,42.3601,-71.0501,0,
C2,C2,42.37,-71.04,0,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type,network_id
7,CB,7,Bus 7,,3,county

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
7,everyday,T3,T3,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T3,10:40:00,10:40:00,B2,1,0,0
T3,11:00:00,11:00:00,C2,2,0,0

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
cash,Cash,0
bcard,B-Card,2

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
prod_cash,Bus Cash,cash,2.00,USD
prod_card,Bus Card,bcard,1.55,USD

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
leg_cash,county,prod_cash
leg_card,county,prod_card
)";

}  // namespace

TEST(motis, routing_fares_two_feeds) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_fares_two_feeds", ec);

  auto const c =
      config{.server_ = {{.web_folder_ = "ui/build", .n_threads_ = 1U}},
             .timetable_ = config::timetable{
                 .first_day_ = "2019-05-01",
                 .num_days_ = 2,
                 .extend_missing_footpaths_ = false,
                 .datasets_ = {{"a", {.path_ = std::string{kFeedA}}},
                               {"b", {.path_ = std::string{kFeedB}}}}}};
  import(c, "test/data_fares_two_feeds");
  auto d = data{"test/data_fares_two_feeds", c};
  auto const routing = utl::init_from<ep::routing>(d).value();

  // 10:00 EDT = 14:00Z: subway T1 (feed a) to B, walk to B2, bus T3 (feed b).
  auto const res = routing(
      "?fromPlace=a_A&toPlace=b_C2"
      "&time=2019-05-01T14:00Z"
      "&timetableView=false"
      "&withFares=true");
  ASSERT_FALSE(res.itineraries_.empty());
  auto const& it = res.itineraries_.front();

  // One feed fares entry per feed, each with a single option (one grouping)
  // whose profiles only price that feed's legs: [0] = feed a (subway), [1] =
  // feed b (bus). Cash (fare media type 0 = none) is usable by every traveler,
  // so the CharlieCard profile also pays the 2.40 cash fare.
  ASSERT_TRUE(it.feedFares_.has_value());
  ASSERT_EQ(2U, it.feedFares_->size());
  using profile_t =
      std::tuple<std::optional<std::string>, std::optional<double>>;
  auto const profiles = [](api::FeedFares const& s) {
    EXPECT_EQ(1U, s.options_.size());
    auto out = std::vector<profile_t>{};
    for (auto const& p : s.options_.front().profiles_) {
      out.emplace_back(p.media_.transform([](api::FareMedia const& m) {
        return m.fareMediaName_.value_or("");
      }),
                       p.totalAmount_);
    }
    return out;
  };
  EXPECT_EQ(
      (std::vector<profile_t>{
          {std::nullopt, std::optional{2.4}},
          {std::optional<std::string>{"Cash"}, std::optional{2.4}},
          {std::optional<std::string>{"CharlieCard"}, std::optional{2.4}}}),
      profiles((*it.feedFares_)[0]));
  EXPECT_EQ((std::vector<profile_t>{
                {std::nullopt, std::optional{1.55}},
                {std::optional<std::string>{"B-Card"}, std::optional{1.55}},
                {std::optional<std::string>{"Cash"}, std::optional{2.0}}}),
            profiles((*it.feedFares_)[1]));

  // The subway leg is effective fare leg 0 of feed fares 0, the bus leg
  // effective fare leg 0 of feed fares 1.
  auto transit = std::vector<api::Leg const*>{};
  for (auto const& l : it.legs_) {
    if (l.tripId_.has_value()) {
      transit.push_back(&l);
    }
  }
  ASSERT_EQ(2U, transit.size());
  EXPECT_EQ(std::optional<std::int64_t>{0}, transit[0]->feedFaresIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, transit[0]->feedFareLegIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{1}, transit[1]->feedFaresIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, transit[1]->feedFareLegIndex_);

  // Deprecated fields: the fare transfers of both feeds in one list, the bus
  // leg's transfer after the subway leg's.
  ASSERT_TRUE(it.fareTransfers_.has_value());
  EXPECT_EQ(2U, it.fareTransfers_->size());
  EXPECT_EQ(std::optional<std::int64_t>{0}, transit[0]->fareTransferIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, transit[0]->effectiveFareLegIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{1}, transit[1]->fareTransferIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, transit[1]->effectiveFareLegIndex_);
}

TEST(motis, routing_fares_feed_without_fares) {
  // Same journey as routing_fares_two_feeds, but feed b has no fare files: the
  // subway leg (feed a) has fares, the bus leg (feed b) has no fare data at
  // all. Only feed a gets feed fares and a (deprecated) fare transfer. The bus
  // leg carries no fare indices, which marks it as unpriced.
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_fares_feed_without_fares", ec);

  auto const feed_b = std::string{kFeedB}.substr(
      0, std::string_view{kFeedB}.find("# fare_media.txt"));
  auto const c =
      config{.server_ = {{.web_folder_ = "ui/build", .n_threads_ = 1U}},
             .timetable_ = config::timetable{
                 .first_day_ = "2019-05-01",
                 .num_days_ = 2,
                 .extend_missing_footpaths_ = false,
                 .datasets_ = {{"a", {.path_ = std::string{kFeedA}}},
                               {"b", {.path_ = feed_b}}}}};
  import(c, "test/data_fares_feed_without_fares");
  auto d = data{"test/data_fares_feed_without_fares", c};
  auto const routing = utl::init_from<ep::routing>(d).value();

  auto const res = routing(
      "?fromPlace=a_A&toPlace=b_C2"
      "&time=2019-05-01T14:00Z"
      "&timetableView=false"
      "&withFares=true");
  ASSERT_FALSE(res.itineraries_.empty());
  auto const& it = res.itineraries_.front();

  ASSERT_TRUE(it.feedFares_.has_value());
  EXPECT_EQ(1U, it.feedFares_->size());
  ASSERT_TRUE(it.fareTransfers_.has_value());
  EXPECT_EQ(1U, it.fareTransfers_->size());

  auto transit = std::vector<api::Leg const*>{};
  for (auto const& l : it.legs_) {
    if (l.tripId_.has_value()) {
      transit.push_back(&l);
    }
  }
  ASSERT_EQ(2U, transit.size());
  EXPECT_EQ(std::optional<std::int64_t>{0}, transit[0]->feedFaresIndex_);
  EXPECT_EQ(std::optional<std::int64_t>{0}, transit[0]->fareTransferIndex_);
  EXPECT_FALSE(transit[1]->feedFaresIndex_.has_value());
  EXPECT_FALSE(transit[1]->fareTransferIndex_.has_value());
}

TEST(motis, routing_fares_two_currencies) {
  auto ec = std::error_code{};
  std::filesystem::remove_all("test/data_fares_two_currencies", ec);

  // Same journey as routing_fares_two_feeds, but feed b sells in CAD.
  auto feed_b = std::string{kFeedB};
  for (auto pos = feed_b.find("USD"); pos != std::string::npos;
       pos = feed_b.find("USD", pos)) {
    feed_b.replace(pos, 3U, "CAD");
  }
  auto const c =
      config{.server_ = {{.web_folder_ = "ui/build", .n_threads_ = 1U}},
             .timetable_ = config::timetable{
                 .first_day_ = "2019-05-01",
                 .num_days_ = 2,
                 .extend_missing_footpaths_ = false,
                 .datasets_ = {{"a", {.path_ = std::string{kFeedA}}},
                               {"b", {.path_ = feed_b}}}}};
  import(c, "test/data_fares_two_currencies");
  auto d = data{"test/data_fares_two_currencies", c};
  auto const routing = utl::init_from<ep::routing>(d).value();

  auto const res = routing(
      "?fromPlace=a_A&toPlace=b_C2"
      "&time=2019-05-01T14:00Z"
      "&timetableView=false"
      "&withFares=true");
  ASSERT_FALSE(res.itineraries_.empty());
  auto const& it = res.itineraries_.front();
  ASSERT_TRUE(it.feedFares_.has_value());
  ASSERT_EQ(2U, it.feedFares_->size());

  // 2.40 USD + 1.55 CAD: each feed fares entry keeps the totals of its profiles
  // in its own currency (a sum over both would need two currencies).
  using profile_t =
      std::tuple<std::optional<std::string>, std::optional<double>,
                 std::optional<std::string>>;
  auto const profiles = [](api::FeedFares const& s) {
    EXPECT_EQ(1U, s.options_.size());
    auto out = std::vector<profile_t>{};
    for (auto const& p : s.options_.front().profiles_) {
      out.emplace_back(p.media_.transform([](api::FareMedia const& m) {
        return m.fareMediaName_.value_or("");
      }),
                       p.totalAmount_, p.currency_);
    }
    return out;
  };
  auto const usd = std::optional<std::string>{"USD"};
  auto const cad = std::optional<std::string>{"CAD"};
  EXPECT_EQ((std::vector<profile_t>{
                {std::nullopt, std::optional{2.4}, usd},
                {std::optional<std::string>{"Cash"}, std::optional{2.4}, usd},
                {std::optional<std::string>{"CharlieCard"}, std::optional{2.4},
                 usd}}),
            profiles((*it.feedFares_)[0]));
  EXPECT_EQ(
      (std::vector<profile_t>{
          {std::nullopt, std::optional{1.55}, cad},
          {std::optional<std::string>{"B-Card"}, std::optional{1.55}, cad},
          {std::optional<std::string>{"Cash"}, std::optional{2.0}, cad}}),
      profiles((*it.feedFares_)[1]));
}
