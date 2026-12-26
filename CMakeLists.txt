# Auto-generated from CUDAXceed v1.0.0 SSOT via scripts/export_fork.py (blackwellxceed-dense)
cmake_minimum_required(VERSION 3.24)
project(BlackwellXceedDense VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Accept unified VX_* / CX_* aliases as defaults without letting stale cached aliases
# silently override an explicit -DBXD_CUDA / -DBXD_WERROR / -DBXD_PTXAS_AUDIT.
set(_XCEED_DEFAULT_CUDA ON)
if(DEFINED VX_CUDA)
  set(_XCEED_DEFAULT_CUDA "${VX_CUDA}")
elseif(DEFINED CX_CUDA)
  set(_XCEED_DEFAULT_CUDA "${CX_CUDA}")
endif()
set(_XCEED_DEFAULT_WERROR OFF)
if(DEFINED VX_WERROR)
  set(_XCEED_DEFAULT_WERROR "${VX_WERROR}")
elseif(DEFINED CX_WERROR)
  set(_XCEED_DEFAULT_WERROR "${CX_WERROR}")
endif()
set(_XCEED_DEFAULT_PTXAS_AUDIT OFF)
if(DEFINED VX_PTXAS_AUDIT)
  set(_XCEED_DEFAULT_PTXAS_AUDIT "${VX_PTXAS_AUDIT}")
elseif(DEFINED CX_PTXAS_AUDIT)
  set(_XCEED_DEFAULT_PTXAS_AUDIT "${CX_PTXAS_AUDIT}")
endif()

option(BXD_CUDA "Enable CUDA GPU execution (Blackwell sm_120a (RTX 50xx / PRO 6000) & sm_121a (DGX Spark GB10) Universal Dense/VLM Engine)" "${_XCEED_DEFAULT_CUDA}")
option(BXD_WERROR "Treat compiler warnings as errors" "${_XCEED_DEFAULT_WERROR}")
option(BXD_PTXAS_AUDIT "Emit verbose ptxas register/spill telemetry (-Xptxas=-v)" "${_XCEED_DEFAULT_PTXAS_AUDIT}")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(_XCEED_IS_X86 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  set(_XCEED_IS_X86 TRUE)
endif()
set(_XCEED_IS_ARM64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_XCEED_IS_ARM64 TRUE)
endif()

if(MSVC)
  if(_XCEED_IS_X86)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj;/arch:AVX2;/wd4100;/wd4189;/wd4244;/wd4267;/wd4324;/wd4456;/wd4458>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/arch:AVX2,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  else()
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj;/wd4100;/wd4189;/wd4244;/wd4267;/wd4324;/wd4456;/wd4458>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  endif()
  if(BXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/WX>")
  endif()
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  if(_XCEED_IS_X86)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-mavx2;-mfma;-mf16c;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-mavx2,-mfma,-mf16c,-ffp-contract=off>"
    )
  else()
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-ffp-contract=off>"
    )
  endif()
  if(BXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
  endif()
endif()

if(BXD_CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED BXD_CUDA_ARCH)
    if(DEFINED VX_CUDA_ARCH)
      set(BXD_CUDA_ARCH "${VX_CUDA_ARCH}")
    elseif(DEFINED CX_CUDA_ARCH)
      set(BXD_CUDA_ARCH "${CX_CUDA_ARCH}")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "" AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "52")
      set(BXD_CUDA_ARCH "${CMAKE_CUDA_ARCHITECTURES}")
    elseif(_XCEED_IS_ARM64)
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9")
        set(BXD_CUDA_ARCH "121a-real")
      else()
        message(FATAL_ERROR "BlackwellXceed-Dense: ARM64 DGX Spark (sm_121a) requires CUDA Toolkit >= 12.9 (found ${CUDAToolkit_VERSION}).")
      endif()
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
      set(BXD_CUDA_ARCH "120a-real")
    else()
      message(WARNING "BlackwellXceed-Dense: CUDA ${CUDAToolkit_VERSION} < 12.8 lacks sm_120a; falling back to sm_86.")
      set(BXD_CUDA_ARCH "86-real")
    endif()
  endif()
  foreach(_bw_arch IN LISTS BXD_CUDA_ARCH)
    if(_bw_arch MATCHES "^12[01](-real|-virtual)?$")
      message(FATAL_ERROR
        "BlackwellXceed-Dense: BXD_CUDA_ARCH='${_bw_arch}' lacks the Blackwell 'a' suffix needed for block-scaled MMA. "
        "Use -DBXD_CUDA_ARCH=120a-real (or 121a-real for DGX Spark) instead.")
    endif()
  endforeach()
  if(BXD_CUDA_ARCH MATCHES "(^|;)[0-9]+a(-|;|$)" AND CMAKE_VERSION VERSION_LESS "3.26")
    message(FATAL_ERROR "BlackwellXceed-Dense: CUDA architecture 'a' targets (${BXD_CUDA_ARCH}) require CMake >= 3.26 (found ${CMAKE_VERSION}).")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${BXD_CUDA_ARCH}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(MSVC)
    if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
      set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
    add_link_options(
      "$<$<CONFIG:Debug>:/NODEFAULTLIB:LIBCMTD>"
      "$<$<NOT:$<CONFIG:Debug>>:/NODEFAULTLIB:LIBCMT>"
    )
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--threads=0;--split-compile=8;-Xptxas=--split-compile=8>")
  endif()
  if(BXD_PTXAS_AUDIT)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>")
  endif()
  if(UNIX AND EXISTS "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a")
    get_target_property(_xceed_cudart_loc CUDA::cudart_static IMPORTED_LOCATION)
    if(_xceed_cudart_loc AND EXISTS "${_xceed_cudart_loc}")
      file(REAL_PATH "${_xceed_cudart_loc}" _xceed_cudart_real)
      file(REAL_PATH "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" _xceed_tk_cudart_real)
      if(NOT "${_xceed_cudart_real}" STREQUAL "${_xceed_tk_cudart_real}")
        set_target_properties(CUDA::cudart_static PROPERTIES IMPORTED_LOCATION "${_xceed_tk_cudart_real}")
      endif()
    endif()
  endif()
  list(JOIN BXD_CUDA_ARCH "," _XCEED_ARCH_CSV)
  set_source_files_properties(
    src/probe/probe_cuda.cu
    PROPERTIES COMPILE_DEFINITIONS
      "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_BRAND_NAME=\"BlackwellXceed-Dense\";CX_BRAND_SLUG=\"blackwellxceed-dense\";VX_COMPILED_CUDA_ARCHS=\"${_XCEED_ARCH_CSV}\""
  )
  message(STATUS "BlackwellXceed-Dense v${PROJECT_VERSION} CUDA ${CUDAToolkit_VERSION} architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

set(_XCEED_BUILD_ID "${PROJECT_VERSION}-blackwellxceed-dense")
set_source_files_properties(
  src/platform/platform_common.cpp
  PROPERTIES COMPILE_DEFINITIONS "VX_BUILD_ID=\"${_XCEED_BUILD_ID}\""
)
set_source_files_properties(
  src/cli/vx_dense_only_main.cpp
  src/cli/axd_main.cpp
  src/plan/dense_planner.cpp
  src/probe/probe_host.cpp
  src/server/protocol_adapters.cpp
  src/server/openai_server.cpp
  PROPERTIES COMPILE_DEFINITIONS
    "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_BRAND_NAME=\"BlackwellXceed-Dense\";CX_BRAND_SLUG=\"blackwellxceed-dense\""
)

add_library(bxdhost STATIC
  src/arch/arch_pack_dense_stub.cpp
  src/platform/platform_common.cpp
  src/platform/platform_linux.cpp
  src/platform/platform_windows.cpp
  src/core/ggml_types.cpp
  src/core/json.cpp
  src/core/sha256.cpp
  src/gguf/gguf.cpp
  src/gguf/gguf_writer.cpp
  src/fitq/fitq_file.cpp
  src/fitq/fitq_dense_model.cpp
  src/probe/probe_host.cpp
  src/quant/dequant.cpp
  src/tokenizer/tokenizer.cpp
  src/model/dense_model.cpp
  src/model/engram_adapter.cpp
  src/model/lora.cpp
  src/lora/lora_adapter.cpp
  src/plan/dense_planner.cpp
  src/engine/kv_page_pool.cpp
  src/kern/cpu_fitq_avx2.cpp
  src/kern/cpu_fitq1_avx2.cpp
  src/spec/batch_scheduler_core.cpp
  src/spec/json_grammar.cpp
  src/spec/prose.cpp
  src/cli/bundle_hub.cpp
  src/cli/axd_main.cpp
  src/server/openai_server.cpp
  src/server/protocol_adapters.cpp
  src/ref/dense_ref.cpp
  src/vision/vision_image.cpp
)
target_include_directories(bxdhost PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(bxdhost SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
target_compile_definitions(bxdhost PUBLIC CX_ARCH_PACK_NAME="blackwell,ampere,portable" CX_ARCH_PACK_BLACKWELL=1 CX_ARCH_PACK_AMPERE=1 CX_ARCH_PACK_PORTABLE=1)
if(WIN32)
  target_link_libraries(bxdhost PUBLIC synchronization ws2_32 shell32 secur32 crypt32)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(bxdhost PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

if(BXD_CUDA)
  target_compile_definitions(bxdhost PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 TXD_HAVE_CUDA=1 ADX_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
  add_library(bxdcuda STATIC
    src/probe/probe_cuda.cu
    src/quant/fitq_encoder_128.cu
    src/quant/vtq_encoder_sm70.cu
    src/kern/gpu_fitq1.cu
    src/engine/hybrid_engine.cu
    src/engine/fitq1_engine_backend.cu
    src/engine/fitq1_tp2_backend.cu
    src/engine/tp2_engine.cu
    src/engine/pp_engine.cu
    src/vision/vision_encoder.cu
    src/spec/dflash_drafter.cu
    src/spec/speculative.cpp
    src/spec/batch_scheduler.cpp
    src/cli/axd_kcheck.cu
  )
  target_compile_definitions(bxdcuda PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 TXD_HAVE_CUDA=1 ADX_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1 CX_ARCH_PACK_NAME="blackwell,ampere,portable" CX_ARCH_PACK_BLACKWELL=1 CX_ARCH_PACK_AMPERE=1 CX_ARCH_PACK_PORTABLE=1)
  if(DEFINED CUDAToolkit_LIBRARY_DIR AND NOT "${CUDAToolkit_LIBRARY_DIR}" STREQUAL "")
    target_compile_definitions(bxdcuda PUBLIC "VXD_CUDATOOLKIT_LIBDIR=\"${CUDAToolkit_LIBRARY_DIR}\"")
  endif()
  target_include_directories(bxdcuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_include_directories(bxdcuda SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
  target_link_libraries(bxdcuda PUBLIC bxdhost CUDA::cudart_static)
  target_link_libraries(bxdhost PUBLIC CUDA::cudart_static)

  add_library(fitq_encoder SHARED src/quant/fitq_encoder_128.cu)
  target_compile_definitions(fitq_encoder PRIVATE AXD_FITQ_DLL_EXPORT=1)
  target_link_libraries(fitq_encoder PRIVATE CUDA::cudart_static)

  add_library(vtq_encoder SHARED src/quant/vtq_encoder_sm70.cu)
  target_include_directories(vtq_encoder PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_compile_definitions(vtq_encoder PRIVATE AXD_VTQ_DLL_EXPORT=1)
  target_link_libraries(vtq_encoder PRIVATE CUDA::cudart_static)
endif()

set(_XCEED_WIN_MANIFEST "")
if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8.manifest")
  set(_XCEED_WIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8.manifest")
endif()

add_executable(bxd src/cli/vx_dense_only_main.cpp ${_XCEED_WIN_MANIFEST})
if(BXD_CUDA)
  target_link_libraries(bxd PRIVATE bxdcuda bxdhost bxdcuda)
  if(UNIX AND DEFINED CUDAToolkit_LIBRARY_DIR AND NOT "${CUDAToolkit_LIBRARY_DIR}" STREQUAL "")
    set_target_properties(bxd PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  endif()
else()
  target_link_libraries(bxd PRIVATE bxdhost)
endif()

# Emit unified `vx` CLI alias alongside `bxd` for ecosystem command parity.
add_custom_command(TARGET bxd POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "$<TARGET_FILE:bxd>"
    "$<TARGET_FILE_DIR:bxd>/vx${CMAKE_EXECUTABLE_SUFFIX}"
  COMMENT "Creating unified vx compatibility binary alias"
)

enable_testing()
add_executable(bxd-host-tests tests/test_axd_host.cpp ${_XCEED_WIN_MANIFEST})
if(BXD_CUDA)
  target_link_libraries(bxd-host-tests PRIVATE bxdcuda bxdhost bxdcuda)
else()
  target_link_libraries(bxd-host-tests PRIVATE bxdhost)
endif()
add_test(NAME bxd-host-tests COMMAND bxd-host-tests)

add_executable(dense_hyper_w3_fixture tests/dense_hyper_w3_fixture.cpp ${_XCEED_WIN_MANIFEST})
if(BXD_CUDA)
  target_link_libraries(dense_hyper_w3_fixture PRIVATE bxdcuda bxdhost bxdcuda)
else()
  target_link_libraries(dense_hyper_w3_fixture PRIVATE bxdhost)
endif()
add_test(NAME dense-hyper-w3-fixture COMMAND dense_hyper_w3_fixture)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_no_global_cuda_static.py")
  add_test(NAME vx-no-global-cuda-static
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_no_global_cuda_static.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
if(Python3_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audit_ptxas_spills.py")
  add_test(NAME vx-audit-ptxas-spills-selftest
    COMMAND ${Python3_EXECUTABLE} -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audit_ptxas_spills.py"
      --script "${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_ptxas_spills.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
