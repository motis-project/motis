# The wrapper excludes /api/v1/extract from C++ code generation because the
# pinned generator does not support binary responses or repeated query parameters.
add_executable(motis-openapi-generate tools/openapi_generate.cc)
target_link_libraries(motis-openapi-generate PRIVATE openapi)

set(motis-api-dir "${CMAKE_CURRENT_BINARY_DIR}/motis-api")
set(motis-api-prefix "${motis-api-dir}/motis-api")
file(MAKE_DIRECTORY "${motis-api-dir}")

add_custom_command(
    OUTPUT "${motis-api-prefix}.h" "${motis-api-prefix}.cc"
    COMMAND motis-openapi-generate
        "${CMAKE_CURRENT_SOURCE_DIR}/openapi.yaml"
        "${motis-api-prefix}.h"
        "${motis-api-prefix}.cc"
    DEPENDS motis-openapi-generate openapi.yaml
    VERBATIM
)

add_library(motis-api "${motis-api-prefix}.cc")
target_include_directories(motis-api PUBLIC "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(motis-api PUBLIC openapi)
set_target_properties(motis-api PROPERTIES CXX_CLANG_TIDY "")
