cmake_minimum_required(VERSION 3.24)
project(BlackwellXceedDense VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BXD_CUDA "Enable CUDA Blackwell sm_120a (RTX 50xx/PRO 6000) / sm_121a (DGX Spark GB10)" ON)
option(BXD_WERROR "Treat compiler warnings as errors" OFF)
option(BXD_PTXAS_AUDIT "Emit single-threaded -Xptxas=-v register/spill logs for zero-spill CI audit" OFF)

if(DEFINED VXD_CUDA AND NOT DEFINED BXD_CUDA_EXPLICIT)
  set(BXD_CUDA "${VXD_CUDA}")
endif()
if(DEFINED VXD_WERROR)
  set(BXD_WERROR "${VXD_WERROR}")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(_BXD_IS_X86 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  set(_BXD_IS_X86 TRUE)
endif()
set(_BXD_IS_ARM64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_BXD_IS_ARM64 TRUE)
endif()

if(MSVC)
  if(_BXD_IS_X86)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj;/arch:AVX2>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/arch:AVX2,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  else()
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  endif()
  if(BXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/WX>")
  endif()
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  if(_BXD_IS_X86)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-mavx2;-mfma;-mf16c;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-mavx2,-mfma,-mf16c,-ffp-contract=off>"
    )
  else()
    # ARM64 (DGX Spark / Grace Blackwell GB10) and non-x86 Linux hosts: no x86 SIMD flags.
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-ffp-contract=off>"
    )
  endif()
  if(BXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
  endif()
endif()
if(BXD_PTXAS_AUDIT)
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--threads;1;-Xptxas=-v>")
endif()

if(BXD_CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED BXD_CUDA_ARCH)
    if(DEFINED VXD_CUDA_ARCH)
      set(BXD_CUDA_ARCH "${VXD_CUDA_ARCH}")
    elseif(_BXD_IS_ARM64)
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9")
        # Native Grace Blackwell GB10 / DGX Spark sm_121a (unlocks m16n8k64.kind::mxf4nvf4 & cvt.e2m1x2 on ARM64!)
        set(BXD_CUDA_ARCH "121a-real")
      else()
        message(FATAL_ERROR
          "BlackwellXceed-Dense: ARM64 DGX Spark (sm_121a) requires CUDA Toolkit >= 12.9 "
          "(found ${CUDAToolkit_VERSION}). Install CUDA 12.9/13.0+ SBSA or pass -DBXD_CUDA_ARCH=...")
      endif()
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
      # Native Blackwell consumer sm_120a (RTX 5060 Ti / 5070 / 5070 Ti / 5080 / 5090 / RTX PRO 6000)
      set(BXD_CUDA_ARCH "120a-real")
    else()
      message(WARNING "BlackwellXceed-Dense: CUDA ${CUDAToolkit_VERSION} < 12.8 lacks sm_120a; falling back to sm_86.")
      set(BXD_CUDA_ARCH "86-real")
    endif()
  endif()
  foreach(_bxd_arch IN LISTS BXD_CUDA_ARCH)
    if(_bxd_arch MATCHES "^12[01](-real|-virtual)?$")
      message(FATAL_ERROR
        "BlackwellXceed-Dense: BXD_CUDA_ARCH='${_bxd_arch}' builds generic sm_120/sm_121 without architecture-accelerated "
        "Blackwell block-scaled MMA instructions (m16n8k64.kind::mxf4nvf4 / m16n8k32.kind::f8f6f4). "
        "Use -DBXD_CUDA_ARCH=120a-real (or 121a-real for DGX Spark) instead.")
    endif()
  endforeach()
  set(CMAKE_CUDA_ARCHITECTURES "${BXD_CUDA_ARCH}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(MSVC)
    add_link_options(
      "$<$<CONFIG:Debug>:/NODEFAULTLIB:LIBCMTD>"
      "$<$<NOT:$<CONFIG:Debug>>:/NODEFAULTLIB:LIBCMT>"
    )
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(UNIX AND EXISTS "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a")
    get_target_property(_bxd_cudart_loc CUDA::cudart_static IMPORTED_LOCATION)
    if(_bxd_cudart_loc AND EXISTS "${_bxd_cudart_loc}")
      file(REAL_PATH "${_bxd_cudart_loc}" _bxd_cudart_real)
      file(REAL_PATH "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" _bxd_tk_cudart_real)
      if(NOT "${_bxd_cudart_real}" STREQUAL "${_bxd_tk_cudart_real}")
        message(STATUS
          "BlackwellXceed-Dense: pinning CUDA::cudart_static from '${_bxd_cudart_real}' to "
          "'${_bxd_tk_cudart_real}' to match CUDA ${CUDAToolkit_VERSION} headers ABI")
        set_target_properties(CUDA::cudart_static PROPERTIES
          IMPORTED_LOCATION "${_bxd_tk_cudart_real}")
      endif()
    endif()
  endif()
  list(JOIN BXD_CUDA_ARCH "," _bxd_arch_csv)
  set_source_files_properties(
    src/probe/probe_cuda.cu
    PROPERTIES COMPILE_DEFINITIONS
      "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_BRAND_NAME=\"BlackwellXceed-Dense\";CX_BRAND_SLUG=\"blackwellxceed-dense\";VX_COMPILED_CUDA_ARCHS=\"${_bxd_arch_csv}\""
  )
  message(STATUS "BlackwellXceed-Dense CUDA ${CUDAToolkit_VERSION} architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

set(_BXD_ARCH_TAG "cpu")
if(BXD_CUDA)
  if("${BXD_CUDA_ARCH}" MATCHES "121a" AND "${BXD_CUDA_ARCH}" MATCHES "120a")
    set(_BXD_ARCH_TAG "sm120a-sm121a")
  elseif("${BXD_CUDA_ARCH}" MATCHES "121a")
    set(_BXD_ARCH_TAG "sm121a")
  else()
    set(_BXD_ARCH_TAG "sm120a")
  endif()
endif()
set(_BXD_BUILD_ID "${PROJECT_VERSION}-${_BXD_ARCH_TAG}")
set_source_files_properties(
  src/platform/platform_common.cpp
  PROPERTIES COMPILE_DEFINITIONS "VX_BUILD_ID=\"${_BXD_BUILD_ID}\""
)
set_source_files_properties(
  src/probe/probe_host.cpp
  PROPERTIES COMPILE_DEFINITIONS
    "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_BRAND_NAME=\"BlackwellXceed-Dense\";CX_BRAND_SLUG=\"blackwellxceed-dense\""
)

add_library(bxdhost STATIC
  src/platform/platform_common.cpp
  src/platform/platform_linux.cpp
  src/platform/platform_windows.cpp
  src/core/ggml_types.cpp
  src/core/json.cpp
  src/gguf/gguf.cpp
  src/probe/probe_host.cpp
  src/quant/dequant.cpp
  src/tokenizer/tokenizer.cpp
  src/model/dense_model.cpp
  src/plan/dense_planner.cpp
  src/kern/cpu_fitq_avx2.cpp
  src/spec/json_grammar.cpp
  src/spec/prose.cpp
  src/spec/batch_scheduler.cpp
  src/server/openai_server.cpp
  src/ref/dense_ref.cpp
  src/vision/vision_image.cpp
)
target_include_directories(bxdhost PUBLIC src third_party)
if(WIN32)
  target_link_libraries(bxdhost PUBLIC synchronization ws2_32 shell32)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(bxdhost PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

if(BXD_CUDA)
  target_compile_definitions(bxdhost PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 BXD_HAVE_CUDA=1)
  add_library(bxdcuda STATIC
    src/probe/probe_cuda.cu
    src/quant/fitq_encoder_128.cu
    src/quant/vtq_encoder_sm70.cu
    src/engine/hybrid_engine.cu
    src/vision/vision_encoder.cu
    src/spec/dflash_drafter.cu
    src/spec/speculative.cpp
    src/cli/axd_kcheck.cu
  )
  target_compile_definitions(bxdcuda PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
  target_include_directories(bxdcuda PUBLIC src)
  target_link_libraries(bxdcuda PUBLIC bxdhost CUDA::cudart_static)
  target_link_libraries(bxdhost PUBLIC CUDA::cudart_static)

  add_library(fitq_encoder SHARED src/quant/fitq_encoder_128.cu)
  target_compile_definitions(fitq_encoder PRIVATE AXD_FITQ_DLL_EXPORT=1)
  target_link_libraries(fitq_encoder PRIVATE CUDA::cudart_static)

  add_library(vtq_encoder SHARED src/quant/vtq_encoder_sm70.cu)
  target_include_directories(vtq_encoder PRIVATE src)
  target_compile_definitions(vtq_encoder PRIVATE AXD_VTQ_DLL_EXPORT=1)
  target_link_libraries(vtq_encoder PRIVATE CUDA::cudart_static)
endif()

set(_BXD_WIN_MANIFEST "")
if(MSVC)
  set(_BXD_WIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8.manifest")
endif()

add_executable(bxd src/cli/axd_main.cpp ${_BXD_WIN_MANIFEST})
if(BXD_CUDA)
  target_link_libraries(bxd PRIVATE bxdcuda bxdhost bxdcuda)
else()
  target_link_libraries(bxd PRIVATE bxdhost)
endif()

enable_testing()
add_executable(bxd-host-tests tests/test_axd_host.cpp ${_BXD_WIN_MANIFEST})
if(BXD_CUDA)
  target_link_libraries(bxd-host-tests PRIVATE bxdcuda bxdhost bxdcuda)
else()
  target_link_libraries(bxd-host-tests PRIVATE bxdhost)
endif()
add_test(NAME bxd-host-tests COMMAND bxd-host-tests)

add_executable(bxd-hyper-w3-policy-fixture tests/hyper_w3_policy_fixture.cpp ${_BXD_WIN_MANIFEST})
target_link_libraries(bxd-hyper-w3-policy-fixture PRIVATE bxdhost)
add_test(NAME bxd-hyper-w3-policy-fixture COMMAND bxd-hyper-w3-policy-fixture)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(
    NAME bxd-ptxas-audit-selftest
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audit_ptxas_spills.py
      --script ${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_ptxas_spills.py
  )
endif()
