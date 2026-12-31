#include <array>
#include <fstream>
#include <iostream>

#include "yaml-cpp/yaml.h"

#include "openapi/gen_types.h"

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: motis-openapi-generate SPEC HEADER SOURCE GLAZE "
                 "GLAZE_READ\n";
    return 1;
  }
  try {
    auto spec = YAML::LoadFile(argv[1]);
    // The extract handler does not use generated types, and the pinned
    // generator does not support binary responses or repeated query keys.
    spec["paths"].remove("/api/v1/extract");

    auto outputs = std::array<std::ofstream, 4>{};
    for (auto i = 0U; i < outputs.size(); ++i) {
      outputs[i].exceptions(std::ios::badbit | std::ios::failbit);
      outputs[i].open(argv[i + 2]);
    }
    auto& [header, source, glaze, glaze_read] = outputs;
    openapi::write_types(spec, argv[2], "motis::api", header, source, glaze,
                         glaze_read, {"plan_response"});
    for (auto& output : outputs) {
      output.close();
    }
    return 0;
  } catch (std::exception const& e) {
    std::cerr << "MOTIS OpenAPI generation failed: " << e.what() << '\n';
    return 1;
  }
}
