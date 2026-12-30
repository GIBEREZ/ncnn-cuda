# Copyright 2026 GIBEREZ
# SPDX-License-Identifier: BSD-3-Clause

set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/layer_cases")
set(upstream_perf_dir "${CMAKE_CURRENT_SOURCE_DIR}/../perf")

add_library(cuda_testutil STATIC
    testutil_cuda.cpp
    common/backend.cpp
    common/backend_cuda.cpp
    common/backend_vulkan.cpp
    common/compare.cpp
    common/options.cpp
    common/precision.cpp
    common/process.cpp
    common/report.cpp
    common/runner.cpp)
target_compile_features(cuda_testutil PUBLIC cxx_std_17)
target_include_directories(cuda_testutil PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/common" "${generated_dir}")
target_include_directories(cuda_testutil PRIVATE "${PROJECT_SOURCE_DIR}/src/layer")
target_link_libraries(cuda_testutil PUBLIC ncnn)
foreach(op gemm matmul)
    if(WITH_LAYER_${op} AND EXISTS "${PROJECT_SOURCE_DIR}/src/layer/cuda/${op}_cuda.h")
        string(TOUPPER "${op}" upper)
        target_compile_definitions(cuda_testutil PRIVATE NCNN_TEST_${upper}=1)
    endif()
endforeach()

# Emit plain C++ declarations and function pointers. Every CUDA case is
# compiled as its own translation unit, with no registration macros.
function(cuda_add_runner mode)
    set(target "${mode}_CPU_VULKAN_CUDA_all")
    set(sources "")
    set(declarations "")
    set(entries "")
    set(names "")
    file(GLOB cases LIST_DIRECTORIES FALSE CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/${mode}/${mode}_cuda_*.cpp")
    foreach(source IN LISTS cases)
        get_filename_component(ns "${source}" NAME_WE)
        string(REGEX REPLACE "^${mode}_cuda_" "" name "${ns}")
        if(NCNN_CUDA_TEST_LAYERS AND NOT name IN_LIST NCNN_CUDA_TEST_LAYERS)
            continue()
        endif()
        if(DEFINED WITH_LAYER_${name} AND NOT WITH_LAYER_${name})
            continue()
        endif()
        set(key "${name}")
        if(mode STREQUAL "perf")
            set(key "cuda.${name}")
        endif()
        list(APPEND sources "${source}")
        list(APPEND names "${name}")
        string(APPEND declarations "namespace ${ns} { extern const char layer[]; int run(); }\n")
        string(APPEND entries "    {\"${key}\", ${ns}::layer, ${ns}::run},\n")
    endforeach()

    if(mode STREQUAL "test")
        if("relu" IN_LIST names)
            list(APPEND sources test/stream_check.cpp)
        endif()
        if("gemm" IN_LIST names)
            list(APPEND sources test/support/gemm_dispatch.cpp test/support/gemm_weight_quant.cpp)
        endif()
    else()
        # Read-only adapters for the upstream suites that call perf_layer().
        # Standalone model/cache programs keep their original executables.
        set(originals ReLU Convolution Convolution1D Convolution3D ConvolutionDepthWise
            Deconvolution Pooling Reduction InnerProduct Softmax BinaryOp Concat Sigmoid
            BatchNorm InstanceNorm GroupNorm RMSNorm LayerNorm Normalize Permute SDPA_decode SDPA_prefill)
        foreach(original IN LISTS originals)
            string(TOLOWER "${original}" name)
            string(REGEX REPLACE "_(decode|prefill)$" "" class "${original}")
            string(TOLOWER "${class}" op)
            if(NCNN_CUDA_TEST_LAYERS AND NOT op IN_LIST NCNN_CUDA_TEST_LAYERS)
                continue()
            endif()
            if(NOT WITH_LAYER_${op})
                continue()
            endif()
            set(ns "original_perf_${name}")
            set(wrapper "${generated_dir}/${ns}.cpp")
            configure_file(perf_case.cpp.in "${wrapper}" @ONLY)
            list(APPEND sources "${wrapper}")
            string(APPEND declarations "namespace ${ns} { int run(); }\n")
            string(APPEND entries "    {\"${name}\", \"${class}\", ${ns}::run},\n")
        endforeach()
    endif()

    file(GENERATE OUTPUT "${generated_dir}/${mode}_suites.inc"
        CONTENT "${declarations}\nstatic const std::vector<cuda_test::Suite> suites = {\n${entries}};\n")
    add_executable(${target} "${target}.cpp" ${sources})
    target_link_libraries(${target} PRIVATE cuda_testutil)
    set_property(TARGET ${target} PROPERTY FOLDER tests)
    if(mode STREQUAL "test")
        foreach(name IN LISTS names)
            add_test(NAME test_cuda_${name} COMMAND ${target} "testLayer=${name}" FP32=1 FP16=1 BF16=1 INT8=1)
            set_tests_properties(test_cuda_${name} PROPERTIES LABELS "cuda")
        endforeach()
    else()
        target_include_directories(${target} PRIVATE "${upstream_perf_dir}" "${PROJECT_SOURCE_DIR}/src/layer")
        target_link_libraries(${target} PRIVATE ncnnperfutil)
        set_property(TARGET ${target} PROPERTY FOLDER perftests)
    endif()
endfunction()

cuda_add_runner(test)
cuda_add_runner(perf)
if(WIN32)
    target_compile_definitions(cuda_testutil PUBLIC NOMINMAX)
endif()
if(MSVC)
    foreach(target cuda_testutil test_CPU_VULKAN_CUDA_all perf_CPU_VULKAN_CUDA_all)
        target_compile_options(${target} PRIVATE /utf-8 "$<$<CONFIG:Debug>:/Z7>" "$<$<CONFIG:RelWithDebInfo>:/Z7>")
    endforeach()
endif()

option(NCNN_CUDA_STREAM_TESTS "Build the local CUDA stream and graph regression tests" OFF)
if(NCNN_CUDA_STREAM_TESTS)
    add_subdirectory(stream)
endif()
