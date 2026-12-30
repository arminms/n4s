cmake_minimum_required(VERSION 3.25)

project(n4s VERSION 0.1.0 LANGUAGES CXX)

add_library(n4s INTERFACE)
add_library(n4s::n4s ALIAS n4s)
target_include_directories(n4s INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(n4s INTERFACE cxx_std_20)

set(NOT_SUBPROJECT ${PROJECT_IS_TOP_LEVEL})
option(N4S_ENABLE_TESTS "Build the n4s unit tests" ${NOT_SUBPROJECT})
option(N4S_ENABLE_CUDA "Build the GPU unit tests with CUDA" OFF)
option(N4S_ENABLE_HIP "Build the GPU unit tests with HIP" OFF)

if(N4S_ENABLE_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()
