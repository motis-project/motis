# The wrapper excludes /api/v1/extract from C++ code generation because the
# pinned generator does not support binary responses or repeated query parameters.
add_executable(motis-openapi-generate tools/openapi_generate.cc)
target_link_libraries(motis-openapi-generate PRIVATE openapi)

set(motis-api-dir "${CMAKE_CURRENT_BINARY_DIR}/motis-api")
set(motis-api-prefix "${motis-api-dir}/motis-api")
set(motis-api-outputs
    "${motis-api-prefix}.h"
    "${motis-api-prefix}.cc"
    "${motis-api-prefix}-glaze.cc"
    "${motis-api-prefix}-glaze-read.cc"
)
file(MAKE_DIRECTORY "${motis-api-dir}")
get_target_property(openapi-dir openapi SOURCE_DIR)
file(GLOB openapi-templates "${openapi-dir}/templates/*.mustache")

add_custom_command(
    OUTPUT ${motis-api-outputs}
    COMMAND motis-openapi-generate
        "${CMAKE_CURRENT_SOURCE_DIR}/openapi.yaml"
        ${motis-api-outputs}
    DEPENDS motis-openapi-generate openapi.yaml ${openapi-templates}
    VERBATIM
)

add_library(motis-api ${motis-api-outputs})
target_include_directories(motis-api PUBLIC "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(motis-api PUBLIC openapi glaze::glaze)
set_target_properties(motis-api PROPERTIES CXX_CLANG_TIDY "")
