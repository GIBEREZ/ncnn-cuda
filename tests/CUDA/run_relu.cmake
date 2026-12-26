# Copyright 2026 GIBEREZ
# SPDX-License-Identifier: BSD-3-Clause

# Run from a CUDA-enabled compiler environment with CMake and Ninja.
# cmake -P tests/CUDA/run_relu.cmake
cmake_minimum_required(VERSION 3.19)
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
if(NOT DEFINED build)
    set(build "${root}/cmake-build-release")
endif()
set(bin "${build}/tests/CUDA")
if(CMAKE_HOST_WIN32)
    set(ext ".exe")
endif()

execute_process(COMMAND "${CMAKE_COMMAND}" --build "${build}" --config Release
    --target test_CPU_VULKAN_CUDA_all perf_CPU_VULKAN_CUDA_all COMMAND_ERROR_IS_FATAL ANY)

set(flags FP32=1 FP16=1 BF16=1 --strict --details)
function(run_checked name selector file)
    execute_process(COMMAND "${bin}/${name}_CPU_VULKAN_CUDA_all${ext}" "${selector}" ${flags}
        OUTPUT_FILE "${build}/${file}" RESULT_VARIABLE rc)
    if(NOT rc STREQUAL "0")
        message(FATAL_ERROR "${name} failed (${rc}). Inspect ${build}/${file}")
    endif()
    message(STATUS "${name} passed. Results in ${build}/${file}")
endfunction()

run_checked(test "testLayer=relu" "relu-test.log")
file(STRINGS "${build}/relu-test.log" results REGEX "CPU/CUDA=|streams=")
foreach(line IN LISTS results)
    message(STATUS "${line}")
endforeach()
foreach(round RANGE 1 3)
    run_checked(perf "perfLayer=relu;cuda.relu" "relu-perf-${round}.log")
endforeach()
