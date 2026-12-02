
if(MSVC)
    add_definitions(/wd4996)
endif()

add_library(ncnnperfutil STATIC perfutil.cpp)
target_link_libraries(ncnnperfutil PUBLIC ncnn)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../src)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../src/layer)

macro(ncnn_add_perf name)
    add_executable(perf_${name} perf_${name}.cpp)
    target_link_libraries(perf_${name} PRIVATE ncnnperfutil ncnn)

    # add to a virtual project group
    set_property(TARGET perf_${name} PROPERTY FOLDER "perftests")
endmacro()

macro(ncnn_add_layer_perf class)
    string(TOLOWER ${class} name)

    # enable if WITH_LAYER_xxx option ON
    if(${WITH_LAYER_${name}})
        ncnn_add_perf(${name})
        if(WIN32 AND NCNN_STRING AND NOT NCNN_SIMPLESTL)
            add_library(perf_all_case_${name} OBJECT perf_${name}.cpp)
            target_link_libraries(perf_all_case_${name} PRIVATE ncnnperfutil)
            target_compile_definitions(perf_all_case_${name} PRIVATE main=perf_all_case_${name})
            list(APPEND perf_all_cases perf_all_case_${name})
            string(APPEND perf_all_declarations "int perf_all_case_${name}();\n")
            string(APPEND perf_all_entries "    {\"${class}\", perf_all_case_${name}},\n")
        endif()
    endif()
endmacro()

if(NCNN_CUDA)
    add_executable(perf_innerproduct_cuda perf_innerproduct_cuda.cpp)
    target_link_libraries(perf_innerproduct_cuda PRIVATE
        ncnntestutil
        ncnn
        ncnn_cuda_lib
        ncnn
        ${CUDART_LIBRARY}
        ${CUBLAS_LIBRARY}
        ${CUBLASLT_LIBRARY}
        ${CUDNN_LIBRARY}
    )
    set_property(TARGET perf_innerproduct_cuda PROPERTY FOLDER "perftests")
endif()
ncnn_add_layer_perf(ReLU)
ncnn_add_layer_perf(Convolution)
ncnn_add_layer_perf(Convolution1D)
ncnn_add_layer_perf(Convolution3D)
ncnn_add_layer_perf(ConvolutionDepthWise)
ncnn_add_layer_perf(Deconvolution)
ncnn_add_layer_perf(Pooling)
ncnn_add_layer_perf(Reduction)
ncnn_add_layer_perf(InnerProduct)
ncnn_add_layer_perf(Softmax)
ncnn_add_layer_perf(BinaryOp)
ncnn_add_layer_perf(Concat)
ncnn_add_layer_perf(Sigmoid)
ncnn_add_layer_perf(BatchNorm)
ncnn_add_layer_perf(InstanceNorm)
ncnn_add_layer_perf(GroupNorm)
ncnn_add_layer_perf(RMSNorm)
ncnn_add_layer_perf(LayerNorm)
ncnn_add_layer_perf(Normalize)
ncnn_add_layer_perf(Permute)

# SDPA perf tests (decode and prefill phases)
if(WITH_LAYER_sdpa)
    ncnn_add_perf(sdpa_decode)
    ncnn_add_perf(sdpa_kvcache)
    ncnn_add_perf(sdpa_prefill)
endif()

if(NCNN_VULKAN AND NCNN_STDIO AND NCNN_STRING AND WITH_LAYER_gemm)
    ncnn_add_perf(weight_storage)
endif()

if(WIN32 AND NCNN_STRING AND NOT NCNN_SIMPLESTL)
    set(perf_all_registry "${CMAKE_BINARY_DIR}/src/layer_type_enum.h")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${perf_all_registry}")
    file(STRINGS "${perf_all_registry}" perf_all_types REGEX "^[A-Za-z0-9_]+ = [0-9]+,")
    foreach(entry IN LISTS perf_all_types)
        string(REGEX MATCH "^[A-Za-z0-9_]+" layer "${entry}")
        string(APPEND perf_all_names "    \"${layer}\",\n")
    endforeach()
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/perf_all_registry.h"
        CONTENT "${perf_all_declarations}\nstatic const PerfCase cases[] = {\n${perf_all_entries}    {nullptr, nullptr}\n};\nstatic const char* layer_names[] = {\n${perf_all_names}};\n")
    ncnn_add_perf(all)
    target_compile_features(perf_all PRIVATE cxx_std_17)
    target_include_directories(perf_all PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${PROJECT_SOURCE_DIR}/benchmark")
    if(perf_all_cases)
        target_link_libraries(perf_all PRIVATE ${perf_all_cases})
    endif()
endif()
