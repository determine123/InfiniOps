function(infiniops_add_native_flash target)
    find_package(CUDAToolkit REQUIRED)
    set(_provider "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/native/cuda/nvidia/ops/flash_attn_with_kvcache")
    set(_varlen_provider "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/native/cuda/nvidia/ops/flash_attn_varlen_func")
    set(_source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/..")
    set(_nt_fa_dir "${_source}/src/native/cuda/ninetoothed_aot/flash_attn_r9")
    set(_nt_cgqa_dir "${_source}/src/native/cuda/ninetoothed_aot/flash_attn_cgqa_r20")
    set(_nt_dec_dir "${_source}/src/native/cuda/ninetoothed_aot/flash_decode_r21")
    file(GLOB _nt_fa_c_sources CONFIGURE_DEPENDS "${_nt_fa_dir}/nt_fa_*.c")
    file(GLOB _nt_cgqa_c_sources CONFIGURE_DEPENDS "${_nt_cgqa_dir}/nt_cgqa_*.c")
    file(GLOB _nt_dec_c_sources CONFIGURE_DEPENDS "${_nt_dec_dir}/nt_dec*.c")
    add_library(${target} OBJECT
        "${_provider}/kernel.cc"
        "${_provider}/mla_kernel.cc"
        "${_varlen_provider}/kernel.cc"
        "${_varlen_provider}/mla_kernel.cc"
        "${_nt_fa_dir}/nt_flash_attn_r9_dispatch.cpp"
        "${_nt_cgqa_dir}/nt_flash_attn_cgqa_r20_dispatch.cpp"
        "${_nt_dec_dir}/nt_flash_decode_r21_dispatch.cpp"
        ${_nt_fa_c_sources}
        ${_nt_cgqa_c_sources}
        ${_nt_dec_c_sources})
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_include_directories(${target} PRIVATE
        "${_source}/src" "${_source}/include"
        "${_nt_fa_dir}"
        "${_nt_cgqa_dir}"
        "${_nt_dec_dir}"
        "${_provider}/.."
        ${INFINI_RT_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE CUDA::cudart CUDA::cuda_driver)
endfunction()
