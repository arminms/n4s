string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef suffix)
set(work_dir "${N4S_TEST_BINARY_DIR}/package-test-${suffix}")
set(prefix "${work_dir}/prefix")
set(relocated_prefix "${work_dir}/relocated")
set(consumer "${N4S_SOURCE_DIR}/test/package")

function(run)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE result)
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "Command failed (${result}): ${ARGN}")
    endif()
endfunction()

run("${CMAKE_COMMAND}" -S "${N4S_SOURCE_DIR}" -B "${work_dir}/n4s"
    "-DCMAKE_CXX_COMPILER=${N4S_CXX_COMPILER}"
    "-DCMAKE_INSTALL_PREFIX=${prefix}"
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_INCLUDEDIR=headers
    -DN4S_ENABLE_TESTS=OFF)
run("${CMAKE_COMMAND}" --install "${work_dir}/n4s")
file(RENAME "${prefix}" "${relocated_prefix}")

foreach(mode IN ITEMS installed fetch)
    run("${CMAKE_COMMAND}" -S "${consumer}" -B "${work_dir}/${mode}"
        "-DCMAKE_CXX_COMPILER=${N4S_CXX_COMPILER}"
        "-DCMAKE_PREFIX_PATH=${relocated_prefix}"
        "-DN4S_SOURCE_DIR=${N4S_SOURCE_DIR}"
        "-DN4S_VERSION=${N4S_VERSION}"
        "-DN4S_CONSUMER_MODE=${mode}")
    run("${CMAKE_COMMAND}" --build "${work_dir}/${mode}" --config Debug)
    run("${N4S_CTEST_COMMAND}" --test-dir "${work_dir}/${mode}"
        -C Debug --output-on-failure)
endforeach()

file(REMOVE_RECURSE "${work_dir}")
