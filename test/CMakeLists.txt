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

add_executable(n4s_tests
    coordinate_container_test.cpp
    coordinate_view_test.cpp)
target_link_libraries(n4s_tests PRIVATE n4s::n4s Catch2::Catch2WithMain)
target_compile_options(n4s_tests PRIVATE
    $<IF:$<CXX_COMPILER_ID:MSVC>,/W4,-Wall;-Wextra;-Wpedantic>)

catch_discover_tests(n4s_tests)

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
    set_source_files_properties(device_coordinate_container_test.cpp
        PROPERTIES LANGUAGE ${n4s_gpu_language})

    add_executable(n4s_gpu_tests device_coordinate_container_test.cpp)
    target_link_libraries(n4s_gpu_tests PRIVATE n4s::n4s Catch2::Catch2WithMain)
    set_target_properties(n4s_gpu_tests PROPERTIES
        ${n4s_gpu_language}_STANDARD 20
        ${n4s_gpu_language}_STANDARD_REQUIRED ON)
    target_compile_options(n4s_gpu_tests PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
        "$<$<COMPILE_LANGUAGE:HIP>:-Wall;-Wextra>")

    catch_discover_tests(n4s_gpu_tests PROPERTIES LABELS gpu)
endif()
