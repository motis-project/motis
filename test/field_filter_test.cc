#include "gtest/gtest.h"

#include <string>
#include <string_view>
#include <vector>

#include "boost/url/url_view.hpp"

#include "net/web_server/query_router.h"

#include "openapi/parse.h"

#include "motis/motis_instance.h"

using namespace motis;

// A stop as map/stops returns it: name, id, position, time zone, vertex type
// and modes. The request URL decides which of these keys are written.
api::Place make_stop() {
  return api::Place{
      .name_ = "Darmstadt Hbf",
      .stopId_ = "de-DELFI_de:06411:4734",
      .lat_ = 49.8725,
      .lon_ = 8.6294,
      .tz_ = "Europe/Berlin",
      .vertexType_ = api::VertexTypeEnum::TRANSIT,
      .modes_ = std::vector{api::ModeEnum::HIGHSPEED_RAIL, api::ModeEnum::BUS}};
}

// Serializes like the router does for a JSON endpoint: serialize_response
// uses the net::json_writer specialization from motis/motis_instance.h,
// which builds the field filter from the request URL.
std::string write(api::Place const& p, std::string_view const url) {
  return net::serialize_response(p, boost::urls::url_view{url});
}

// Without withFields / withoutFields there is no filter and the response is
// exactly the unfiltered JSON of the generated API, with all set members in
// declaration order.
TEST(motis, field_filter_absent) {
  auto const stop = make_stop();
  EXPECT_FALSE(
      openapi::parse_field_filter(
          boost::urls::url_view{"/api/v6/map/stops?min=1,2&max=3,4"}.params(),
          api::make_field_filter)
          .has_value());
  EXPECT_EQ(
      R"({"name":"Darmstadt Hbf","stopId":"de-DELFI_de:06411:4734",)"
      R"("lat":49.8725,"lon":8.6294,"tz":"Europe/Berlin","vertexType":"TRANSIT",)"
      R"("modes":["HIGHSPEED_RAIL","BUS"]})",
      write(stop, "/api/v6/map/stops?min=1,2"));
  EXPECT_EQ(api::to_json(stop), write(stop, "/api/v6/map/stops?min=1,2"));
}

// withoutFields removes the listed keys (stopId, tz), all others stay.
TEST(motis, field_filter_without) {
  EXPECT_EQ(R"({"name":"Darmstadt Hbf","lat":49.8725,"lon":8.6294,)"
            R"("vertexType":"TRANSIT","modes":["HIGHSPEED_RAIL","BUS"]})",
            write(make_stop(), "/api/v6/map/stops?withoutFields=stopId,tz"));
}

// withFields keeps only the listed keys; a percent-encoded comma separates
// names as well.
TEST(motis, field_filter_with) {
  EXPECT_EQ(R"({"name":"Darmstadt Hbf","lat":49.8725,"lon":8.6294})",
            write(make_stop(), "/api/v6/map/stops?withFields=name,lat,lon"));
  EXPECT_EQ(R"({"name":"Darmstadt Hbf","lat":49.8725})",
            write(make_stop(), "/api/v6/map/stops?withFields=name%2Clat"));
}

// Both together: withFields picks name and stopId, withoutFields removes
// stopId again.
TEST(motis, field_filter_with_and_without) {
  EXPECT_EQ(R"({"name":"Darmstadt Hbf"})",
            write(make_stop(),
                  "/api/v6/map/stops?withFields=name,stopId"
                  "&withoutFields=stopId"));
}

// A key that exists in no API type is ignored, so clients that still list a
// removed field keep working: withoutFields=foo writes the full stop,
// withFields=name,foo writes only the name.
TEST(motis, field_filter_unknown_key) {
  auto const stop = make_stop();
  EXPECT_EQ(api::to_json(stop),
            write(stop, "/api/v6/map/stops?withoutFields=foo"));
  EXPECT_EQ(R"({"name":"Darmstadt Hbf"})",
            write(stop, "/api/v6/map/stops?withFields=name,foo"));
}
