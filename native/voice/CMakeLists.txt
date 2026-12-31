cmake_minimum_required(VERSION 3.22.1)

# ari_voice_native: Ari's wake engines and the speech check's VAD behind one
# C interface (ari_voice_native.h), which ari-voice opens at run time. Built by
# each frontend's own toolchain: Android's externalNativeBuild points here, and
# build-host.sh builds it for the machine running cargo test.
project("ari_voice_native")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The static TFLite Micro libraries end up inside a shared one. Android's
# toolchain builds position-independent code anyway; a host one needs telling.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Only the C interface (ARI_VOICE_EXPORT) is exported. Everything else, the
# static TFLite Micro and its C frontend included, stays private to the library.
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Global optimization flags (applied to all targets including fetched dependencies)
if(MSVC)
    # Release is already optimised with unused functions left out. M_PI needs
    # asking for, and windows.h defines a min and max that break std's.
    add_compile_options(/utf-8)
    add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
    set(THIRD_PARTY_OPTIONS /fp:fast)
else()
    add_compile_options(-O3 -ffunction-sections -fdata-sections)
    add_link_options(-Wl,--gc-sections)
    set(THIRD_PARTY_OPTIONS
        -Wno-unused-parameter
        -Wno-sign-compare
        -Wno-missing-field-initializers
        -Wno-unused-variable
        -Wno-unused-function
        -ffast-math  # Safe in the frontend: we use FIXED_POINT=16
    )
endif()

include(FetchContent)

FetchContent_Declare(
    kissfft
    URL https://github.com/mborgerding/kissfft/archive/7bce4153c6bc8aba2db0e889e576f9d00505cbe1.tar.gz # 131.2.0
    URL_HASH SHA256=7ad1124648a46977b16ddde03bf243bcd52fc452516c57016584ab4b4f2baadc
)
set(KISSFFT_STATIC ON CACHE BOOL "" FORCE)
set(KISSFFT_TEST OFF CACHE BOOL "" FORCE)
set(KISSFFT_TOOLS OFF CACHE BOOL "" FORCE)

# Fetch tflite-micro from GitHub (archive download, faster than git clone).
# When bumping tflite-micro, the dependencies below (flatbuffers, gemmlowp, ruy) must also
# be updated to match the versions pinned in tflite-micro's own third_party/ configuration.
# To update dependencies, check the tflite-micro repository at the pinned commit
# for the exact versions of flatbuffers, gemmlowp, and ruy.
FetchContent_Declare(
    tflite_micro
    URL https://github.com/tensorflow/tflite-micro/archive/2747abd5c82a95fb1624106a946fc671c31f16e8.tar.gz # January 22nd 2026
    URL_HASH SHA256=6ac0c8ef35f267cf3baf05dc094d4fd158864d4cc830d490b752994e58add8c8
)

# Header-only: flatbuffers for model parsing (version matching tflite-micro)
FetchContent_Declare(
    flatbuffers
    URL https://github.com/google/flatbuffers/archive/0100f6a5779831fa7a651e4b67ef389a8752bd9b.tar.gz # v23.5.26
    URL_HASH SHA256=85db3520acc4010b21984e2fb5ead3ec0d2c48df8009b614cb73562a82846554
)
set(FLATBUFFERS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FLATBUFFERS_INSTALL OFF CACHE BOOL "" FORCE)
set(FLATBUFFERS_BUILD_FLATC OFF CACHE BOOL "" FORCE)
set(FLATBUFFERS_BUILD_FLATHASH OFF CACHE BOOL "" FORCE)

# Header-only: gemmlowp for fixed-point math (commit matching tflite-micro)
FetchContent_Declare(
    gemmlowp
    URL https://github.com/google/gemmlowp/archive/fda83bdc38b118cc6b56753bd540caa49e570745.tar.gz
    URL_HASH SHA256=0f990732a0d541be514dfc5c1c45969626e9f349faa851baec01b9a9dcb4ae4b
)

# Header-only: ruy profiler instrumentation (commit matching tflite-micro)
FetchContent_Declare(
    ruy
    URL https://github.com/google/ruy/archive/54774a7a2cf85963777289193629d4bd42de4a59.tar.gz
    URL_HASH SHA256=91993e7eb2aa56e62e9f4abc1158b2b46333574aa81f1a7431b06df80a42b7fa
)

# ONNX Runtime's C API headers, for the openWakeWord engine. Headers only: the
# runtime is the libonnxruntime.so in sherpa-onnx's AAR, loaded when
# the engine starts, so these must be no newer than that one (1.28.2 in
# sherpa-onnx 2.0.1).
#
# From Maven Central, which never removes a published artifact: the GitHub
# release these came from vanished in November 2026 and took every clean build
# with it. The Android AAR ships the same headers, byte for byte, under
# headers/. DOWNLOAD_NAME gives it a .zip name so CMake will unpack it.
FetchContent_Declare(
    onnxruntime
    URL https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar
    URL_HASH SHA256=82048d1f462218adae4ba76477089ab0ba76093d84f733540066db1a8ba6b827
    DOWNLOAD_NAME onnxruntime-android-1.23.2.zip
)

FetchContent_MakeAvailable(kissfft tflite_micro flatbuffers gemmlowp ruy onnxruntime)

# TFLite micro frontend expects kiss_fftr in tools/ subdirectory, but kissfft has it at root.
# Create tools/ directory with copies of the required files.
file(MAKE_DIRECTORY ${kissfft_SOURCE_DIR}/tools)
file(COPY_FILE
    ${kissfft_SOURCE_DIR}/kiss_fftr.c
    ${kissfft_SOURCE_DIR}/tools/kiss_fftr.c
    ONLY_IF_DIFFERENT
)
file(COPY_FILE
    ${kissfft_SOURCE_DIR}/kiss_fftr.h
    ${kissfft_SOURCE_DIR}/tools/kiss_fftr.h
    ONLY_IF_DIFFERENT
)

# Path to tflite micro frontend library
set(TFLITE_FRONTEND "${tflite_micro_SOURCE_DIR}/tensorflow/lite/experimental/microfrontend/lib")

# Paths for TFLite Micro interpreter sources
set(TFLM "${tflite_micro_SOURCE_DIR}/tensorflow/lite/micro")
set(TFL "${tflite_micro_SOURCE_DIR}/tensorflow/lite")

# ------------------------------------------------------------------------------
# TFLite Micro Frontend static library (third-party code)
# ------------------------------------------------------------------------------
add_library(tflite_micro_frontend STATIC
    # Core FFT
    ${TFLITE_FRONTEND}/fft.cc
    ${TFLITE_FRONTEND}/fft_util.cc
    ${TFLITE_FRONTEND}/kiss_fft_int16.cc

    # Filterbank
    ${TFLITE_FRONTEND}/filterbank.c
    ${TFLITE_FRONTEND}/filterbank_util.c

    # Frontend
    ${TFLITE_FRONTEND}/frontend.c
    ${TFLITE_FRONTEND}/frontend_util.c

    # Log scale
    ${TFLITE_FRONTEND}/log_lut.c
    ${TFLITE_FRONTEND}/log_scale.c
    ${TFLITE_FRONTEND}/log_scale_util.c

    # Noise reduction
    ${TFLITE_FRONTEND}/noise_reduction.c
    ${TFLITE_FRONTEND}/noise_reduction_util.c

    # PCAN gain control
    ${TFLITE_FRONTEND}/pcan_gain_control.c
    ${TFLITE_FRONTEND}/pcan_gain_control_util.c

    # Window
    ${TFLITE_FRONTEND}/window.c
    ${TFLITE_FRONTEND}/window_util.c
)

target_include_directories(tflite_micro_frontend PUBLIC
    # For tensorflow/lite/experimental/microfrontend/lib/*.h includes
    ${tflite_micro_SOURCE_DIR}
    # For kiss_fft.h and tools/kiss_fftr.h includes
    ${kissfft_SOURCE_DIR}
)

# Fixed-point 16-bit arithmetic to match model training
target_compile_definitions(tflite_micro_frontend PUBLIC
    FIXED_POINT=16
)

target_compile_options(tflite_micro_frontend PRIVATE ${THIRD_PARTY_OPTIONS})

# ------------------------------------------------------------------------------
# TFLite Micro Interpreter static library
# ------------------------------------------------------------------------------
add_library(tflite_micro_interpreter STATIC
    # Core
    ${TFLM}/micro_interpreter.cc
    ${TFLM}/micro_allocator.cc
    ${TFLM}/micro_context.cc
    ${TFLM}/micro_op_resolver.cc
    ${TFLM}/micro_utils.cc
    ${TFLM}/micro_log.cc
    ${TFLM}/flatbuffer_utils.cc
    ${TFLM}/memory_helpers.cc
    ${TFLM}/micro_allocation_info.cc
    ${TFLM}/micro_interpreter_context.cc
    ${TFLM}/micro_interpreter_graph.cc
    ${TFLM}/micro_resource_variable.cc
    ${TFLM}/micro_profiler.cc
    ${TFLM}/micro_time.cc
    ${TFLM}/system_setup.cc
    ${TFLM}/fake_micro_context.cc

    # Debug log (platform-specific)
    ${TFLM}/debug_log.cc

    # Arena allocators
    ${TFLM}/arena_allocator/single_arena_buffer_allocator.cc
    ${TFLM}/arena_allocator/non_persistent_arena_buffer_allocator.cc
    ${TFLM}/arena_allocator/persistent_arena_buffer_allocator.cc

    # Memory planner
    ${TFLM}/memory_planner/greedy_memory_planner.cc
    ${TFLM}/memory_planner/linear_memory_planner.cc
    ${TFLM}/memory_planner/non_persistent_buffer_planner_shim.cc

    # TFLite bridge
    ${TFLM}/tflite_bridge/micro_error_reporter.cc
    ${TFLM}/tflite_bridge/flatbuffer_conversions_bridge.cc

    # Error reporter base class (in compiler/mlir tree)
    ${tflite_micro_SOURCE_DIR}/tensorflow/compiler/mlir/lite/core/api/error_reporter.cc

    # TFLite core C
    ${TFL}/core/c/common.cc

    # TFLite core API
    ${TFL}/core/api/flatbuffer_conversions.cc
    ${TFL}/core/api/tensor_utils.cc

    # Kernel utilities
    ${TFL}/kernels/kernel_util.cc
    ${TFL}/kernels/internal/common.cc
    ${TFL}/kernels/internal/quantization_util.cc
    ${TFL}/kernels/internal/portable_tensor_utils.cc
    ${TFL}/kernels/internal/tensor_ctypes.cc
    ${TFL}/kernels/internal/runtime_shape.cc
    ${TFL}/kernels/internal/reference/portable_tensor_utils.cc

    # Schema (moved to compiler/mlir in recent tflite-micro)
    ${tflite_micro_SOURCE_DIR}/tensorflow/compiler/mlir/lite/schema/schema_utils.cc

    # Micro kernels (operators needed for wake word models)
    ${TFLM}/kernels/conv.cc
    ${TFLM}/kernels/conv_common.cc
    ${TFLM}/kernels/depthwise_conv.cc
    ${TFLM}/kernels/depthwise_conv_common.cc
    ${TFLM}/kernels/fully_connected.cc
    ${TFLM}/kernels/fully_connected_common.cc
    ${TFLM}/kernels/pooling.cc
    ${TFLM}/kernels/pooling_common.cc
    ${TFLM}/kernels/reshape.cc
    ${TFLM}/kernels/reshape_common.cc
    ${TFLM}/kernels/softmax.cc
    ${TFLM}/kernels/softmax_common.cc
    ${TFLM}/kernels/logistic.cc
    ${TFLM}/kernels/logistic_common.cc
    ${TFLM}/kernels/add.cc
    ${TFLM}/kernels/add_common.cc
    ${TFLM}/kernels/mul.cc
    ${TFLM}/kernels/mul_common.cc
    ${TFLM}/kernels/quantize.cc
    ${TFLM}/kernels/quantize_common.cc
    ${TFLM}/kernels/dequantize.cc
    ${TFLM}/kernels/dequantize_common.cc
    ${TFLM}/kernels/activations.cc
    ${TFLM}/kernels/activations_common.cc
    ${TFLM}/kernels/pad.cc
    ${TFLM}/kernels/pad_common.cc
    ${TFLM}/kernels/concatenation.cc
    ${TFLM}/kernels/strided_slice.cc
    ${TFLM}/kernels/strided_slice_common.cc
    ${TFLM}/kernels/pack.cc
    ${TFLM}/kernels/unpack.cc
    ${TFLM}/kernels/kernel_util.cc
    ${TFLM}/kernels/micro_tensor_utils.cc

    # Streaming model variable ops (needed for stateful wake word models)
    ${TFLM}/kernels/call_once.cc
    ${TFLM}/kernels/var_handle.cc
    ${TFLM}/kernels/read_variable.cc
    ${TFLM}/kernels/assign_variable.cc
    ${TFLM}/kernels/split_v.cc
    ${TFLM}/kernels/reduce.cc
    ${TFLM}/kernels/reduce_common.cc
)

target_include_directories(tflite_micro_interpreter PUBLIC
    ${tflite_micro_SOURCE_DIR}
    ${flatbuffers_SOURCE_DIR}/include
    ${gemmlowp_SOURCE_DIR}
    ${ruy_SOURCE_DIR}
)

target_compile_definitions(tflite_micro_interpreter PUBLIC
    TF_LITE_STATIC_MEMORY
    TF_LITE_DISABLE_X86_NEON
)

target_compile_options(tflite_micro_interpreter PRIVATE ${THIRD_PARTY_OPTIONS})

# ------------------------------------------------------------------------------
# ari_voice_native
# ------------------------------------------------------------------------------
add_library(ari_voice_native SHARED
    ari_voice_native.cpp
    MicroWakeWordEngine.cpp
    MicroFrontendWrapper.cpp
    OpenWakeWordEngine.cpp
    OrtLoader.cpp
    SileroVad.cpp
)

target_include_directories(ari_voice_native PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${onnxruntime_SOURCE_DIR}/headers
)

target_link_libraries(ari_voice_native
    tflite_micro_frontend
    tflite_micro_interpreter
    ${CMAKE_DL_LIBS}
)

if(ANDROID)
    target_link_libraries(ari_voice_native log)
endif()

# ------------------------------------------------------------------------------
# Host builds (cargo test): sherpa-onnx's libraries beside ours
# ------------------------------------------------------------------------------
# Android loads the libsherpa-onnx-c-api.so and libonnxruntime.so sherpa-onnx's
# AAR ships, and both the wake engines and speech-to-text run on that one ONNX
# Runtime. A computer or CI runner has neither, so the host build fetches the
# same release's build for its system, the sherpa-onnx-core wheel on PyPI, and
# puts its two libraries next to ours, where $ORIGIN finds them on Linux and
# OrtLoader.cpp looks on Windows. One process can hold only one ONNX Runtime,
# so this is the only one.
if(NOT ANDROID)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
        set(SHERPA_WHEEL https://files.pythonhosted.org/packages/9a/4e/d946cc081864c8c242e787a73dd2ea61f861445f3d4207787d873e4dc65d/sherpa_onnx_core-2.0.1-py3-none-manylinux2014_x86_64.whl)
        set(SHERPA_SHA256 f4ee0ab91c4ae596e0e49d7de32522a946295e038a652f1c1884d89014ee4ec2)
        set(SHERPA_LIBRARIES libsherpa-onnx-c-api.so libonnxruntime.so)
        set(ESPEAK_LIBRARY lib/libespeak-ng.so.1)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows" AND CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64")
        set(SHERPA_WHEEL https://files.pythonhosted.org/packages/68/ea/8f02cc34c19d956697dda2f2c470c14cd6b7af77f3ae855c514a86039b68/sherpa_onnx_core-2.0.1-py3-none-win_amd64.whl)
        set(SHERPA_SHA256 08890e9ea23ed2f59f81d5840c63b6b5cc8674d0f6e48d9069126a848aa0e022)
        set(SHERPA_LIBRARIES sherpa-onnx-c-api.dll onnxruntime.dll)
        set(ESPEAK_LIBRARY bin/espeak-ng.dll)
    else()
        message(FATAL_ERROR "Host builds of ari_voice_native are for Linux and Windows on x86_64 only so far")
    endif()
    FetchContent_Declare(
        sherpa_onnx_host
        URL ${SHERPA_WHEEL}
        URL_HASH SHA256=${SHERPA_SHA256}
        DOWNLOAD_NAME sherpa_onnx_core-2.0.1.zip
    )
    FetchContent_MakeAvailable(sherpa_onnx_host)
    set_target_properties(ari_voice_native PROPERTIES BUILD_RPATH "$ORIGIN")
    add_custom_command(TARGET ari_voice_native POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${SHERPA_LIBRARIES}
            $<TARGET_FILE_DIR:ari_voice_native>
        WORKING_DIRECTORY ${sherpa_onnx_host_SOURCE_DIR}/sherpa_onnx/lib
    )

    # espeak-ng, which turns text into the phonemes a Piper voice speaks:
    # sherpa-onnx stopped doing that itself in 2.0. ari-voice opens
    # it at run time and needs 1.53's
    # espeak_TextToPhonemesWithTerminator, which tells it the punctuation that
    # ended each clause, so this is 1.53.0's release commit, which isn't
    # tagged yet. Its own build, apart from ours: it compiles its
    # dictionaries with the espeak-ng it has just built. Only the phonemizer
    # is wanted, so nothing that makes sound is built.
    include(ExternalProject)
    if(MSVC)
        set(ESPEAK_FLAGS " /FI\"${CMAKE_CURRENT_SOURCE_DIR}/espeak_msvc.h\"")
    endif()
    ExternalProject_Add(
        espeak_ng_host
        URL https://github.com/espeak-ng/espeak-ng/archive/ba5caab863c3ff167cbeb2c248241e72685e740d.tar.gz
        URL_HASH SHA256=4aa3e8846cfd407a13796f7edbd8667d602d972978c67ebe1a6a289831b197ef
        DOWNLOAD_NAME espeak-ng-1.53.0.tar.gz
        CMAKE_ARGS
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
            "-DCMAKE_C_FLAGS=${CMAKE_C_FLAGS}${ESPEAK_FLAGS}"
            "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}${ESPEAK_FLAGS}"
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            -DCMAKE_INSTALL_LIBDIR=lib
            -DBUILD_SHARED_LIBS=ON
            -DUSE_ASYNC=OFF
            -DUSE_MBROLA=OFF
            -DUSE_LIBSONIC=OFF
            -DUSE_LIBPCAUDIO=OFF
            -DUSE_KLATT=OFF
            -DUSE_SPEECHPLAYER=OFF
            -DESPEAK_BUILD_MANPAGES=OFF
    )
    # Its own step, so a rebuilt espeak-ng is copied even when our library
    # doesn't relink.
    ExternalProject_Add_Step(
        espeak_ng_host beside_ours
        DEPENDEES install
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            <INSTALL_DIR>/${ESPEAK_LIBRARY}
            ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            <INSTALL_DIR>/share/espeak-ng-data
            ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/espeak-ng-data
    )
    add_dependencies(ari_voice_native espeak_ng_host)
endif()
