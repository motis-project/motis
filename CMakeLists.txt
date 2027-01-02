cmake_minimum_required(VERSION 3.20)

project(motis LANGUAGES C CXX ASM)

set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

option(MOTIS_MIMALLOC "use mimalloc" OFF)

set(MOTIS_STACKTRACE "AUTO" CACHE STRING "Enable stacktrace support (AUTO, ON, OFF)")
set_property(CACHE MOTIS_STACKTRACE PROPERTY STRINGS "AUTO;ON;OFF")
set(_MOTIS_STACKTRACE_ON "$<OR:$<STREQUAL:${MOTIS_STACKTRACE},ON>,$<AND:$<STREQUAL:${MOTIS_STACKTRACE},AUTO>,$<CONFIG:Debug>>>")

if (NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    if (MOTIS_MIMALLOC)
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        set(protobuf_MSVC_STATIC_RUNTIME OFF)
    else ()
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        set(protobuf_MSVC_STATIC_RUNTIME ON)
    endif ()
endif ()

if (MOTIS_MIMALLOC)
    set(CISTA_USE_MIMALLOC ON)
    set(PPR_MIMALLOC ON)
    set(ADR_MIMALLOC ON)
    set(OSR_MIMALLOC ON)
    set(TILES_MIMALLOC ON)
    if(WIN32)
        set(MI_BUILD_SHARED ON)
    endif()
endif()

set(MOTIS_PGO "OFF" CACHE STRING "Profile guided optimization, only in the CI container (OFF, GENERATE, USE)")
set_property(CACHE MOTIS_PGO PROPERTY STRINGS "OFF;GENERATE;USE")
if (MOTIS_PGO STREQUAL "GENERATE")
    set(motis-pgo-options
            -fprofile-generate=${CMAKE_BINARY_DIR}/profile
            -fprofile-prefix-path=${CMAKE_BINARY_DIR}
            -fprofile-update=prefer-atomic)
elseif (MOTIS_PGO STREQUAL "USE")
    set(motis-pgo-options
            -fprofile-use=${CMAKE_BINARY_DIR}/pgo/profile
            -fprofile-prefix-path=${CMAKE_BINARY_DIR}
            -fprofile-partial-training
            -fprofile-correction
            -Wno-missing-profile
            -Wno-coverage-mismatch
            --param=hot-bb-count-ws-permille=1000)
    set(NO_BUILDCACHE ON)
    add_custom_command(
            OUTPUT ${CMAKE_BINARY_DIR}/pgo/trained
            COMMAND ${CMAKE_COMMAND} -S ${CMAKE_SOURCE_DIR} -B ${CMAKE_BINARY_DIR}/pgo --preset=linux-amd64-release -DMOTIS_PGO=GENERATE
            COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}/pgo --target motis
            COMMAND ${CMAKE_SOURCE_DIR}/tools/pgo-training.sh ${CMAKE_BINARY_DIR}/pgo/motis ${CMAKE_BINARY_DIR}/test-data
            COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_BINARY_DIR}/pgo/trained
            USES_TERMINAL)
    add_custom_target(motis-pgo-training DEPENDS ${CMAKE_BINARY_DIR}/pgo/trained)
    add_library(motis-pgo INTERFACE)
    add_dependencies(motis-pgo motis-pgo-training)
    link_libraries($<BUILD_LOCAL_INTERFACE:motis-pgo>)
endif ()
add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:${motis-pgo-options}>")
add_link_options(${motis-pgo-options})

include(cmake/buildcache.cmake)
include(cmake/pkg.cmake)

if (MOTIS_MIMALLOC)
    if(WIN32)
        set(motis-mimalloc-lib mimalloc)
        target_link_libraries(cista INTERFACE mimalloc)
    else()
        set(motis-mimalloc-lib mimalloc-obj)
        target_link_libraries(cista INTERFACE mimalloc-static)
    endif()
    target_compile_definitions(cista INTERFACE CISTA_USE_MIMALLOC=1)
    target_compile_definitions(boost INTERFACE BOOST_ASIO_DISABLE_STD_ALIGNED_ALLOC=1)
endif()

# --- LINT ---
option(ICC_LINT "Run clang-tidy with the compiler." OFF)
if (ICC_LINT)
    # clang-tidy will be run on all targets defined hereafter
    include(cmake/clang-tidy.cmake)
endif ()

set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
    set(motis-compile-options
            -Weverything
            -Wno-c++98-compat
            -Wno-c++98-compat-pedantic
            -Wno-newline-eof
            -Wno-missing-prototypes
            -Wno-padded
            -Wno-double-promotion
            -Wno-undef
            -Wno-undefined-reinterpret-cast
            -Wno-float-conversion
            -Wno-global-constructors
            -Wno-exit-time-destructors
            -Wno-switch-enum
            -Wno-c99-designator
            -Wno-zero-as-null-pointer-constant
            -Wno-missing-noreturn
            -Wno-undefined-func-template
            -Wno-unsafe-buffer-usage
            -Wno-c++20-compat
            -Wno-reserved-macro-identifier
            -Wno-documentation-unknown-command
            -Wno-duplicate-enum
            -Wno-ctad-maybe-unsupported
            -Wno-unknown-pragmas
            -Wno-c++20-extensions
            -Wno-switch-default
            -Wno-unused-template
            -Wno-shadow-uncaptured-local
            -Wno-documentation-deprecated-sync
            -Wno-float-equal
            -Wno-deprecated-declarations
            -Wno-reserved-identifier
            -Wno-implicit-int-float-conversion
            -Wno-nrvo
            -Wno-thread-safety-negative
            -Wno-unused-private-field)
elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang")
    set(motis-compile-options -Wall -Wextra -Wno-unknown-pragmas -Wno-deprecated-declarations)
elseif (MSVC)
    set(motis-compile-options
            /bigobj
            # clang-21 libc++ seems not to have a special overloaded std::atomic<std::shared_ptr<T>>
            # check if future version support std::atomic<std::shared_ptr<rt>>
            /D_SILENCE_CXX20_OLD_SHARED_PTR_ATOMIC_SUPPORT_DEPRECATION_WARNING
    )
else ()
    set(motis-compile-options
            -Wall
            -Wextra
            -Wno-array-bounds
            -Wno-stringop-overread
            -Wno-stringop-overflow
            -Wno-mismatched-new-delete
            -Wno-maybe-uninitialized
            -Wno-deprecated-declarations)
endif ()


# --- OPENAPI ---
openapi_generate(openapi.yaml motis-api motis::api plan_response)

# --- ITINERARY ID PROTOBUF ---
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/itinerary_id/itinerary_id.pb.h
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/itinerary_id/itinerary_id.pb.cc
    COMMAND ${CMAKE_COMMAND} -E make_directory
    ${CMAKE_CURRENT_BINARY_DIR}/generated/itinerary_id
    COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:protoc>
    --cpp_out=${CMAKE_CURRENT_BINARY_DIR}/generated/itinerary_id
    --proto_path=${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/itinerary_id.proto
    DEPENDS protoc
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/itinerary_id.proto
    COMMENT "Generating itinerary id protocol buffers C++ code"
)
add_library(itinerary-id-proto
    ${CMAKE_CURRENT_BINARY_DIR}/generated/itinerary_id/itinerary_id.pb.cc)
target_compile_features(itinerary-id-proto PUBLIC cxx_std_23)
target_link_libraries(itinerary-id-proto protobuf::libprotobuf)


# --- LIB ---
file(GLOB_RECURSE motislib-files src/*.cc)
add_library(motislib ${motislib-files})
target_include_directories(motislib PUBLIC include)
target_include_directories(
    motislib PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated/itinerary_id)
target_compile_features(motislib PUBLIC cxx_std_23)
target_compile_options(motislib PRIVATE ${motis-compile-options})
target_link_libraries(motislib
    nigiri
    osr
    adr
    ctx
    motis-api
    itinerary-id-proto
    glaze::glaze
    glaze::json_value
    web-server
    tiles
    tiles-import-library
    ssl
    crypto
    tg
    lz4_static
    lb
    web-server
    prometheus-cpp::core
    opentelemetry_trace
    lmdb
    Boost::stacktrace
    "$<${_MOTIS_STACKTRACE_ON}:Boost::stacktrace_from_exception>"
)


# --- EXE ---
execute_process(
    COMMAND git describe --always --tags --dirty=-dirty
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE motis-git-tag
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
file(GLOB_RECURSE motis-files exe/*.cc)
add_executable(motis ${motis-files})
target_compile_features(motis PUBLIC cxx_std_23)
target_compile_options(motis PRIVATE ${motis-compile-options})
set_source_files_properties(exe/main.cc PROPERTIES COMPILE_DEFINITIONS MOTIS_VERSION="${motis-git-tag}")
target_link_libraries(motis
    motislib
    ianatzdb-res
    address_formatting_res-res
)

if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang")
    target_link_options(motis PRIVATE -Wl,-no_deduplicate)
endif()

# --- TEST ---
add_library(motis-generated INTERFACE)
target_include_directories(motis-generated INTERFACE ${CMAKE_CURRENT_BINARY_DIR}/generated)
configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dir.h.in
        ${CMAKE_CURRENT_BINARY_DIR}/generated/test_dir.h
)
file(GLOB_RECURSE motis-test-files test/*.cc)
add_executable(motis-test ${motis-test-files})
target_link_libraries(motis-test
    motislib
    gmock
    web-server
    ianatzdb-res
    address_formatting_res-res
    motis-generated)
target_compile_options(motis-test PRIVATE ${motis-compile-options})

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_executable(motis-fuzz EXCLUDE_FROM_ALL fuzz/requests.cc)
    target_link_libraries(motis-fuzz
        motislib
        web-server
        ianatzdb-res
        address_formatting_res-res
        -fsanitize=fuzzer
        -Wl,-lstdc++
    )
    target_compile_options(motis-fuzz PRIVATE ${motis-compile-options})
endif()

# --- TILES ---
file (CREATE_LINK ${CMAKE_SOURCE_DIR}/deps/tiles/profile ${CMAKE_BINARY_DIR}/tiles-profiles SYMBOLIC)

# --- MIMALLOC ---
if (MOTIS_MIMALLOC)
    target_link_libraries(motis ${motis-mimalloc-lib})
    target_compile_definitions(motislib PUBLIC MOTIS_USE_MIMALLOC=1)
    if(WIN32)
        add_custom_command(
                TARGET motis POST_BUILD
                COMMAND "${CMAKE_COMMAND}" -E copy
                $<TARGET_FILE:mimalloc>
                $<TARGET_FILE_DIR:motis>
                COMMENT "Copy mimalloc.dll to output directory"
        )
        add_custom_command(
                TARGET motis POST_BUILD
                COMMAND "${CMAKE_COMMAND}" -E copy
                "${CMAKE_SOURCE_DIR}/deps/mimalloc/bin/mimalloc-redirect.dll"
                $<TARGET_FILE_DIR:motis>
                COMMENT "Copy mimalloc-redirect.dll to output directory"
        )
        add_custom_command(
                TARGET motis POST_BUILD
                COMMAND "${CMAKE_SOURCE_DIR}/deps/mimalloc/bin/minject.exe"
                --force --inplace
                $<$<CONFIG:Debug>:--postfix=debug>
                $<TARGET_FILE:motis>
                COMMENT "Ensure mimalloc.dll is loaded first"
        )
        add_custom_command(
                TARGET motis-test POST_BUILD
                COMMAND "${CMAKE_SOURCE_DIR}/deps/mimalloc/bin/minject.exe"
                --force --inplace
                $<$<CONFIG:Debug>:--postfix=debug>
                $<TARGET_FILE:motis-test>
                COMMENT "Ensure mimalloc.dll is loaded first"
        )
    endif()
    if (MSVC)
        target_link_options(motis PUBLIC "/include:mi_version")
    endif ()
endif()


# --- UI ---
add_custom_target(motis-web-ui
        COMMAND pnpm install && pnpm -r build
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/ui"
        VERBATIM
)
file (CREATE_LINK ${CMAKE_SOURCE_DIR}/ui/build ${CMAKE_BINARY_DIR}/ui SYMBOLIC)

foreach(t adr osr nigiri gtfsrt
        geo tiles tiles-import-library
        motis motis-api motislib)
    target_compile_options(${t} PUBLIC ${MOTIS_TARGET_FLAGS})
endforeach()
if (MOTIS_MIMALLOC)
    target_compile_options(mimalloc PUBLIC ${MOTIS_TARGET_FLAGS})
endif()
