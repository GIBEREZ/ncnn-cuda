# Copyright 2026 GIBEREZ
# SPDX-License-Identifier: BSD-3-Clause

get_filename_component(upstream_perf_dir "${CMAKE_CURRENT_SOURCE_DIR}/../perf" ABSOLUTE)
set(perf_cases "")
set(upstream_perf_names
    relu
    convolution
    convolution1d
    convolution3d
    convolutiondepthwise
    deconvolution
    pooling
    reduction
    innerproduct
    softmax
    binaryop
    concat
    sigmoid
    batchnorm
    instancenorm
    groupnorm
    rmsnorm
    layernorm
    normalize
    permute
    sdpa_decode
    sdpa_prefill
)
foreach(perf_name IN LISTS upstream_perf_names)
    set(layer_name "${perf_name}")
    if(perf_name MATCHES "^sdpa_")
        set(layer_name "sdpa")
    endif()
    if(${WITH_LAYER_${layer_name}})
        list(APPEND perf_cases "${upstream_perf_dir}/perf_${perf_name}.cpp")
    endif()
endforeach()

# CUDA cases use the same main() and perf_layer() interface as upstream perf_*.cpp.
file(GLOB local_perf_cases LIST_DIRECTORIES FALSE CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/perf_cuda_*.cpp")
# Windows glob matching is case-insensitive and also matches perf_CUDA_util.cpp.
list(REMOVE_ITEM local_perf_cases "${CMAKE_CURRENT_SOURCE_DIR}/perf_CUDA_util.cpp")
list(APPEND perf_cases ${local_perf_cases})

set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/layer_cases")
set(case_sources "")
set(registry "")
foreach(case_source IN LISTS perf_cases)
    get_filename_component(case_file "${case_source}" NAME)
    string(REGEX REPLACE "^perf_cuda_(.+)\\.cpp$" "\\1" suite_name "${case_file}")
    if(case_source IN_LIST local_perf_cases)
        if(DEFINED WITH_LAYER_${suite_name} AND NOT WITH_LAYER_${suite_name})
            continue()
        endif()
        set(suite_name "cuda.${suite_name}")
    else()
        string(REGEX REPLACE "^perf_(.+)\\.cpp$" "\\1" suite_name "${case_file}")
    endif()

    list(LENGTH case_sources suite_id)
    set(wrapper "${generated_dir}/${suite_name}.cpp")
    configure_file(perf_case.cpp.in "${wrapper}" @ONLY)
    set_source_files_properties("${wrapper}" PROPERTIES OBJECT_DEPENDS "${case_source}")
    list(APPEND case_sources "${wrapper}")
    string(APPEND registry "PERF_SUITE(${suite_id}, \"${suite_name}\")\n")
endforeach()
file(GENERATE OUTPUT "${generated_dir}/suites.inc" CONTENT "${registry}")
set_source_files_properties(perf_CPU_VULKAN_CUDA_all.cpp PROPERTIES OBJECT_DEPENDS "${generated_dir}/suites.inc")

add_executable(perf_CPU_VULKAN_CUDA_all perf_CPU_VULKAN_CUDA_all.cpp perf_CUDA_util.cpp ${case_sources})
target_compile_features(perf_CPU_VULKAN_CUDA_all PRIVATE cxx_std_17)
if(MSVC)
    # Avoid mspdbsrv.exe version conflicts when CLion and msbuild use different Visual Studio toolsets.
    target_compile_options(perf_CPU_VULKAN_CUDA_all PRIVATE "$<$<CONFIG:Debug>:/Z7>" "$<$<CONFIG:RelWithDebInfo>:/Z7>")
endif()
target_include_directories(perf_CPU_VULKAN_CUDA_all PRIVATE
    "${generated_dir}" "${upstream_perf_dir}" "${PROJECT_SOURCE_DIR}/src/layer")
target_link_libraries(perf_CPU_VULKAN_CUDA_all PRIVATE ncnnperfutil ncnn)
set_property(TARGET perf_CPU_VULKAN_CUDA_all PROPERTY FOLDER perftests)
