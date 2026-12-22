#include <fstream>
#include <iostream>

#include "yaml-cpp/yaml.h"

#include "openapi/gen_types.h"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: motis-openapi-generate SPEC HEADER SOURCE\n";
    return 1;
  }
  try {
    auto spec = YAML::LoadFile(argv[1]);
    // The extract handler does not use generated types, and the pinned
    // generator does not support binary responses or repeated query keys.
    spec["paths"].remove("/api/v1/extract");

    auto header = std::ofstream{};
    auto source = std::ofstream{};
    header.exceptions(std::ios::badbit | std::ios::failbit);
    source.exceptions(std::ios::badbit | std::ios::failbit);
    header.open(argv[2]);
    source.open(argv[3]);
    openapi::write_types(spec, argv[2], header, source, "motis::api");
    header.close();
    source.close();
    return 0;
  } catch (std::exception const& e) {
    std::cerr << "MOTIS OpenAPI generation failed: " << e.what() << '\n';
    return 1;
  }
}
