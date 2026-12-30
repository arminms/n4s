find_package(Catch2 3 QUIET)

if(NOT Catch2_FOUND)
    include(FetchContent)
    FetchContent_Declare(Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.16.1
        GIT_SHALLOW    TRUE
        SYSTEM)
    FetchContent_MakeAvailable(Catch2)
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
endif()

include(Catch)

set(n4s_warnings $<IF:$<CXX_COMPILER_ID:MSVC>,/W4,-Wall;-Wextra;-Wpedantic>)

add_executable(n4s_tests
    coordinate_container_test.cpp
    coordinate_view_test.cpp
    matrix_test.cpp
    transform_test.cpp)
target_link_libraries(n4s_tests PRIVATE n4s::n4s Catch2::Catch2WithMain)
target_compile_options(n4s_tests PRIVATE ${n4s_warnings})

catch_discover_tests(n4s_tests)

add_test(NAME n4s_package
    COMMAND ${CMAKE_COMMAND}
        "-DN4S_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
        "-DN4S_TEST_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        "-DN4S_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DN4S_CTEST_COMMAND=${CMAKE_CTEST_COMMAND}"
        "-DN4S_VERSION=${PROJECT_VERSION}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/package_test.cmake")

# The transforms again, through their SIMD and OpenMP paths where available
include(CheckCXXCompilerFlag)
if(NOT CMAKE_CROSSCOMPILING)
    check_cxx_compiler_flag(-march=native N4S_HAS_MARCH_NATIVE)
endif()
find_package(OpenMP COMPONENTS CXX)

if(N4S_HAS_MARCH_NATIVE OR OpenMP_CXX_FOUND)
    add_executable(n4s_native_tests transform_test.cpp)
    target_link_libraries(n4s_native_tests PRIVATE n4s::n4s Catch2::Catch2WithMain)
    target_compile_options(n4s_native_tests PRIVATE ${n4s_warnings})
    if(N4S_HAS_MARCH_NATIVE)
        target_compile_options(n4s_native_tests PRIVATE -march=native)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(n4s_native_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()

    catch_discover_tests(n4s_native_tests
        TEST_PREFIX "native: "
        PROPERTIES LABELS native)
endif()

if(N4S_ENABLE_CUDA AND N4S_ENABLE_HIP)
    message(FATAL_ERROR "Enable only one of N4S_ENABLE_CUDA and N4S_ENABLE_HIP")
elseif(N4S_ENABLE_CUDA)
    set(n4s_gpu_language CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # compile for the installed GPU, so the driver doesn't have to JIT PTX
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
elseif(N4S_ENABLE_HIP)
    set(n4s_gpu_language HIP)
endif()

if(n4s_gpu_language)
    enable_language(${n4s_gpu_language})
    set(n4s_gpu_sources
        device_coordinate_container_test.cpp
        gpu_transform_test.cpp)
    set_source_files_properties(${n4s_gpu_sources}
        PROPERTIES LANGUAGE ${n4s_gpu_language})

    add_executable(n4s_gpu_tests ${n4s_gpu_sources})
    target_link_libraries(n4s_gpu_tests PRIVATE n4s::n4s Catch2::Catch2WithMain)
    set_target_properties(n4s_gpu_tests PROPERTIES
        ${n4s_gpu_language}_STANDARD 20
        ${n4s_gpu_language}_STANDARD_REQUIRED ON)
    target_compile_options(n4s_gpu_tests PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
        "$<$<COMPILE_LANGUAGE:HIP>:-Wall;-Wextra>")

    catch_discover_tests(n4s_gpu_tests PROPERTIES LABELS gpu)
endif()
