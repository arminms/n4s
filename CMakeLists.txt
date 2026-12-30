cmake_minimum_required(VERSION 3.25)

project(n4s VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library(n4s INTERFACE)
add_library(n4s::n4s ALIAS n4s)
target_include_directories(n4s INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(n4s INTERFACE cxx_std_20)

set(n4s_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/n4s")
configure_package_config_file(
    cmake/n4sConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/n4sConfig.cmake"
    INSTALL_DESTINATION "${n4s_cmake_dir}")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/n4sConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion
    ARCH_INDEPENDENT)

install(TARGETS n4s EXPORT n4sTargets)
install(DIRECTORY include/n4s DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT n4sTargets
    FILE n4sTargets.cmake
    NAMESPACE n4s::
    DESTINATION "${n4s_cmake_dir}")
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/n4sConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/n4sConfigVersion.cmake"
    DESTINATION "${n4s_cmake_dir}")

set(NOT_SUBPROJECT ${PROJECT_IS_TOP_LEVEL})
option(N4S_ENABLE_TESTS "Build the n4s unit tests" ${NOT_SUBPROJECT})
option(N4S_ENABLE_CUDA "Build the GPU unit tests with CUDA" OFF)
option(N4S_ENABLE_HIP "Build the GPU unit tests with HIP" OFF)

if(N4S_ENABLE_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()
