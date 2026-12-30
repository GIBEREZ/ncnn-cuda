# Copyright 2026 GIBEREZ
# SPDX-License-Identifier: BSD-3-Clause

find_package(Threads REQUIRED)

foreach(name stream_regression stream_graph stream_blas stream_model stream_auto)
    set(target "test_cuda_${name}")
    add_executable(${target} "${name}.cpp")
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_link_libraries(${target} PRIVATE ncnn Threads::Threads)
    if(WIN32)
        target_compile_definitions(${target} PRIVATE NOMINMAX)
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8)
    endif()
    set_property(TARGET ${target} PROPERTY FOLDER tests)
    if(name STREQUAL "stream_model")
        add_test(NAME ${target} COMMAND ${target} "${PROJECT_SOURCE_DIR}/examples")
    else()
        add_test(NAME ${target} COMMAND ${target})
    endif()
    set_tests_properties(${target} PROPERTIES LABELS "cuda;stream" TIMEOUT 180)
endforeach()

add_test(NAME test_cuda_stream_network_graph COMMAND test_cuda_stream_model "${PROJECT_SOURCE_DIR}/examples" --network-graph)
set_tests_properties(test_cuda_stream_network_graph PROPERTIES LABELS "cuda;stream" TIMEOUT 180)

add_test(NAME test_cuda_stream_auto_budget COMMAND test_cuda_stream_auto budget)
set_tests_properties(test_cuda_stream_auto_budget PROPERTIES LABELS "cuda;stream" TIMEOUT 180)

add_test(NAME test_cuda_stream_auto_hold COMMAND test_cuda_stream_model "${PROJECT_SOURCE_DIR}/examples" --auto-hold)
add_test(NAME test_cuda_stream_cold_threads COMMAND test_cuda_stream_model "${PROJECT_SOURCE_DIR}/examples" --stress)
set_tests_properties(test_cuda_stream_auto_hold test_cuda_stream_cold_threads PROPERTIES LABELS "cuda;stream" TIMEOUT 180)

add_test(NAME test_cuda_stream_peer COMMAND test_cuda_stream_regression peer)
set_tests_properties(test_cuda_stream_peer PROPERTIES LABELS "cuda;stream" SKIP_RETURN_CODE 77 TIMEOUT 60)
