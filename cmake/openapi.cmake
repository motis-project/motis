# --- OPENAPI ---
add_executable(motis-openapi-generate tools/openapi_generate.cc)
target_link_libraries(motis-openapi-generate PRIVATE openapi)

set(motis-api-dir "${CMAKE_CURRENT_BINARY_DIR}/motis-api")
file(MAKE_DIRECTORY "${motis-api-dir}")
add_custom_command(
    COMMAND motis-openapi-generate
        "${CMAKE_CURRENT_SOURCE_DIR}/openapi.yaml"
        "${motis-api-dir}/motis-api.h"
        "${motis-api-dir}/motis-api.cc"
    DEPENDS motis-openapi-generate openapi.yaml
    OUTPUT "${motis-api-dir}/motis-api.h" "${motis-api-dir}/motis-api.cc"
    VERBATIM
)
add_library(motis-api "${motis-api-dir}/motis-api.cc")
target_include_directories(motis-api PUBLIC "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(motis-api PUBLIC openapi)
set_target_properties(motis-api PROPERTIES CXX_CLANG_TIDY "")
