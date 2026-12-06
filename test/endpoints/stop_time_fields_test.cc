#include <set>
#include <string>

#include "gtest/gtest.h"
#include "yaml-cpp/yaml.h"

#include "motis-api/motis-api.h"

#include "test_dir.h"

namespace motis::ep {
namespace {

template <typename T>
std::set<std::string> to_set(T const& fields) {
  return {std::begin(fields), std::end(fields)};
}

// Verifies that the field lists generated into api::StopTime by
// openapi-generate (deps/openapi-cpp) match the StopTime schema in
// openapi.yaml:
//  - StopTime::kFields == all properties of components.schemas.StopTime
//  - StopTime::kOptionalFields == all properties NOT in its `required` list
// These lists are used to validate the `withOptionals`/`withoutOptionals`
// query parameters of the stoptimes endpoint; required fields (e.g.
// `cancelled`, `tripCancelled`, `wheelchairAccessible`) must never be
// omittable.
TEST(stop_time_fields, generated_lists_match_openapi_stop_time_schema) {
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

  EXPECT_EQ(to_set(api::StopTime::kFields), properties)
      << "api::StopTime::kFields (generated from openapi.yaml) must list "
         "exactly the properties of the StopTime schema";

  std::set<std::string> optional;
  for (auto const& p : properties) {
    if (!required.contains(p)) {
      optional.insert(p);
    }
  }
  auto const optional_fields = to_set(api::StopTime::kOptionalFields);
  EXPECT_EQ(optional_fields, optional)
      << "api::StopTime::kOptionalFields (generated from openapi.yaml) must be "
         "exactly the StopTime properties that are NOT required -- required "
         "fields must never be omittable";

  for (auto const& r : required) {
    EXPECT_FALSE(optional_fields.contains(r))
        << "required StopTime field \"" << r << "\" must not be omittable";
  }
}

}  // namespace
}  // namespace motis::ep
