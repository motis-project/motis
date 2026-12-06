#include <iterator>
#include <set>
#include <string>

#include "gtest/gtest.h"
#include "yaml-cpp/yaml.h"

#include "motis/endpoints/stop_time_fields.h"

#include "test_dir.h"

namespace motis::ep {
namespace {

template <typename T>
std::set<std::string> to_set(T const& fields) {
  return {std::begin(fields), std::end(fields)};
}

// The stoptimes endpoint validates the `withOptionals`/`withoutOptionals`
// query parameters against kStopTimeFields/kOmittableStopTimeFields from
// motis/endpoints/stop_time_fields.h. Those lists are maintained by hand and
// are NOT generated from openapi.yaml, so nothing keeps them in sync
// automatically. This test enforces the sync against the source of truth:
//  - kStopTimeFields == all properties of components.schemas.StopTime
//  - kOmittableStopTimeFields == all properties NOT in its `required` list
// This guarantees that unknown field names are rejected with a bad request
// and that required fields (e.g. `cancelled`, `tripCancelled`,
// `wheelchairAccessible`) can never be omitted.
TEST(stop_time_fields, local_field_lists_match_openapi_schema) {
  auto const spec =
      YAML::LoadFile(std::string{MOTIS_TEST_EXECUTION_DIR} + "/openapi.yaml");
  auto const stop_time = spec["components"]["schemas"]["StopTime"];
  ASSERT_TRUE(stop_time.IsMap()) << "StopTime schema not found in openapi.yaml";

  auto const properties_node = stop_time["properties"];
  ASSERT_TRUE(properties_node.IsMap());
  std::set<std::string> properties;
  for (auto const& p : properties_node) {
    properties.insert(p.first.as<std::string>());
  }

  auto const required_node = stop_time["required"];
  ASSERT_TRUE(required_node.IsSequence());
  std::set<std::string> required;
  for (auto const& r : required_node) {
    required.insert(r.as<std::string>());
  }

  EXPECT_EQ(to_set(kStopTimeFields), properties)
      << "the MOTIS StopTime field list must match openapi.yaml";

  std::set<std::string> optional;
  for (auto const& field : properties) {
    if (!required.contains(field)) {
      optional.insert(field);
    }
  }
  EXPECT_EQ(to_set(kOmittableStopTimeFields), optional)
      << "the MOTIS omittable StopTime field list must match the optional "
         "properties in openapi.yaml";
}

}  // namespace
}  // namespace motis::ep
