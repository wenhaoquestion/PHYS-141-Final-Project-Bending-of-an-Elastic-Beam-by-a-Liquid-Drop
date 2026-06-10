cmake_minimum_required(VERSION 3.20)

project(phys141_elastocapillary LANGUAGES CXX ASM)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(elastocapillary
    src/geometry.cpp
    src/solver.cpp
)

target_include_directories(elastocapillary
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(elastocapillary PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>
)

if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_sources(elastocapillary PRIVATE src/ode_rhs_arm64.S)
    target_compile_definitions(elastocapillary PUBLIC ELASTOCAPILLARY_HAS_ARM64_ASM=1)
endif()

add_executable(elastocapillary_cli apps/elastocapillary_cli.cpp)
target_link_libraries(elastocapillary_cli PRIVATE elastocapillary)

add_executable(elastocapillary_server apps/elastocapillary_server.cpp)
target_link_libraries(elastocapillary_server PRIVATE elastocapillary)

enable_testing()

add_executable(test_geometry tests/test_geometry.cpp)
target_link_libraries(test_geometry PRIVATE elastocapillary)
add_test(NAME geometry COMMAND test_geometry)

add_executable(test_solver tests/test_solver.cpp)
target_link_libraries(test_solver PRIVATE elastocapillary)
add_test(NAME solver COMMAND test_solver)
