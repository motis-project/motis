#include "gtest/gtest.h"

#include <filesystem>
#include <string>

#include "utl/init_from.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/data.h"
#include "motis/endpoints/routing.h"
#include "motis/import.h"

using namespace motis;
namespace fs = std::filesystem;

TEST(motis, direct_car_arrive_by_respects_oneway) {
  auto ec = std::error_code{};
  auto const path = fs::path{"test/data/direct_arrive_by"};
  fs::remove_all(path, ec);
  auto const c = config{.osm_ = {"test/resources/oneway_car.osm.pbf"},
                        .street_routing_ = true};
  import(c, path);
  auto d = data{path, c};
  auto const routing = utl::init_from<ep::routing>(d).value();

  auto const s = std::string{"50.0,8.0"};
  auto const dest = std::string{"50.003,8.0"};
  for (auto const* arrive_by : {"false", "true"}) {
    auto const get_distance = [&](std::string const& from,
                                  std::string const& to) {
      auto const res = routing(boost::urls::url{
          "?fromPlace=" + from + "&toPlace=" + to +
          "&time=2019-05-01T08:30:00Z&directModes=CAR&transitModes=&arriveBy=" +
          arrive_by});
      return res.direct_.empty()
                 ? -1.0
                 : res.direct_.front().legs_.front().distance_.value_or(-1.0);
    };
    EXPECT_NEAR(334.0, get_distance(s, dest), 3.0) << arrive_by;
    EXPECT_NEAR(921.0, get_distance(dest, s), 3.0) << arrive_by;
  }
}
