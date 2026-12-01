nsx_require_target(nsx::core nsx-face-blur)
nsx_require_target(nsx::soc_hal nsx-face-blur)
nsx_require_target(nsx::helia_rt nsx-face-blur)
nsx_require_target(nsx::cmsis_nn nsx-face-blur)

option(NSX_FB_HP1 "Apollo330P/510L: run at HP1 (192 MHz) instead of HP2 (250 MHz)" OFF)

# Board table. Camera IOM: the block the board pins out for the Arducam.
# TCM arena: only parts with enough tightly coupled memory. Camera batch:
# Apollo4 Plus has 1 MB of shared SRAM against 3 MB on the Apollo5 family.
if(NSX_BOARD MATCHES "^apollo510b?_evb$")
    set(NSX_FB_CAMERA_IOM_DEFAULT 5)
    set(NSX_FB_TCM_ARENA 1)
    set(NSX_FB_CPU_MHZ 250)
    set(NSX_FB_CAMERA_BATCH_BYTES 163840)
elseif(NSX_BOARD MATCHES "^apollo(330mP|510dL)_evb$")
    set(NSX_FB_CAMERA_IOM_DEFAULT 0)
    set(NSX_FB_TCM_ARENA 0)
    # NSX_POWER_PERF_HIGH is HP1 (192 MHz) on these parts; the app selects NSX_POWER_PERF_MAX (HP2, PLL, 250 MHz).
    if(NSX_FB_HP1)
        set(NSX_FB_CPU_MHZ 192)
        set(NSX_FB_PERF_MAX 0)
    else()
        set(NSX_FB_CPU_MHZ 250)
        set(NSX_FB_PERF_MAX 1)
    endif()
    # Depthwise pads three input rows at a time (largest ring 9 KB); the rest of DTCM stages weights.
    set(NSX_FB_DW_TCM_SCRATCH_BYTES 12288)
    set(NSX_FB_WEIGHT_POOL_BYTES 110592)
    set(NSX_FB_CAMERA_BATCH_BYTES 163840)
elseif(NSX_BOARD MATCHES "^apollo4p(_blue_(kbr|kxr))?_evb$")
    message(FATAL_ERROR "nsx-face-blur: face_blur_soft256_v2 needs a 320 KB tensor arena, which does not fit "
                        "the Apollo4 Plus (393 KB TCM, 1 MB SRAM) next to the frame and camera buffers")
else()
    message(FATAL_ERROR "nsx-face-blur has no board-table entry for '${NSX_BOARD}'")
endif()
if(NOT DEFINED NSX_FB_DW_TCM_SCRATCH_BYTES)
    set(NSX_FB_DW_TCM_SCRATCH_BYTES 0)
endif()
if(NOT DEFINED NSX_FB_PERF_MAX)
    set(NSX_FB_PERF_MAX 0)
endif()
if(NOT DEFINED NSX_FB_WEIGHT_POOL_BYTES)
    set(NSX_FB_WEIGHT_POOL_BYTES 49152)
endif()
if(NOT DEFINED NSX_FB_CAMERA_TCB_SRAM)
    set(NSX_FB_CAMERA_TCB_SRAM 0)
endif()
set(NSX_FB_CAMERA_IOM "${NSX_FB_CAMERA_IOM_DEFAULT}" CACHE STRING "IOM module the Arducam is wired to")
# The pipeline is slower than the camera: capture one frame per trigger and always use the newest frame,
# so the stream lags by about one frame period instead of a backlog of batched frames.
option(NSX_FB_CAMERA_NEWEST_FRAME "Deliver the newest camera frame (one frame per trigger)" ON)
if(NSX_FB_CAMERA_NEWEST_FRAME)
    set(NSX_FB_CAMERA_BATCH_FRAMES 1)
else()
    set(NSX_FB_CAMERA_BATCH_FRAMES 4)
endif()

# DCT: blur in the JPEG domain (no pixel decode; the model reads DCT coefficients, frames leave as JPEG).
option(NSX_FB_DCT "Blur in the JPEG DCT domain instead of decoding to pixels" ON)
# Debug: reserve arena space so g_fast_dw_check (SWD) can compare the fast depthwise kernel with the stock one.
option(NSX_FB_DW_CHECK "Reserve arena for the depthwise kernel comparison (debug)" OFF)
if(NSX_FB_DCT)
    set(NSX_FB_MODEL "${CMAKE_CURRENT_LIST_DIR}/model/face_blur_dct_int8.tflite")
else()
    set(NSX_FB_MODEL "${CMAKE_CURRENT_LIST_DIR}/model/face_blur_soft256_v2_int8.tflite")
endif()
if(NOT EXISTS "${NSX_FB_MODEL}")
    message(FATAL_ERROR "nsx-face-blur: model not found: ${NSX_FB_MODEL}")
endif()
file(SIZE "${NSX_FB_MODEL}" NSX_FB_MODEL_SIZE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -I -c
        "import sys, zlib; print('0x%08X' % zlib.crc32(open(sys.argv[1], 'rb').read()))" "${NSX_FB_MODEL}"
    RESULT_VARIABLE NSX_FB_CRC_RESULT
    OUTPUT_VARIABLE NSX_FB_MODEL_CRC32
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT NSX_FB_CRC_RESULT EQUAL 0 OR NOT NSX_FB_MODEL_CRC32 MATCHES "^0x[0-9A-F]+$")
    message(FATAL_ERROR "nsx-face-blur: model CRC32 failed: ${NSX_FB_CRC_RESULT}")
endif()

set(NSX_FB_SRC "${CMAKE_CURRENT_LIST_DIR}/src")
set(NSX_FB_JPEGDEC "${CMAKE_CURRENT_LIST_DIR}/third_party/jpegdec")
add_library(nsx_face_blur STATIC
    ${NSX_FB_SRC}/nsx_face_blur.cc
    ${NSX_FB_SRC}/face_mode.cc
    ${NSX_FB_SRC}/dct_mode.cc
    ${NSX_FB_SRC}/jpeg_dct.c
    ${NSX_FB_SRC}/face_blur.c
    ${NSX_FB_SRC}/face_seg.c
    ${NSX_FB_SRC}/frame_resample.c
    ${NSX_FB_SRC}/preprocess.cc
    ${NSX_FB_SRC}/model_runner.cc
    ${NSX_FB_SRC}/weight_stage.cc
    ${NSX_FB_SRC}/weight_pool.cc
    ${NSX_FB_SRC}/fast_dwconv.cc
    ${NSX_FB_SRC}/fast_conv.cc
    ${NSX_FB_SRC}/nn_kernels.c
    ${NSX_FB_SRC}/nn_patchconv.c
    ${NSX_FB_SRC}/jpegdec_mve.c
    ${NSX_FB_SRC}/jpeg_scan.c
    ${NSX_FB_SRC}/crc32.c
    ${NSX_FB_SRC}/camera_port.c
    ${NSX_FB_SRC}/model_blob.S
    ${CMAKE_CURRENT_LIST_DIR}/third_party/arducam/ArducamCamera.c
    ${NSX_FB_JPEGDEC}/JPEGDEC.cpp
)
set_target_properties(nsx_face_blur PROPERTIES EXPORT_NAME face_blur)
add_library(nsx::face_blur ALIAS nsx_face_blur)

set_source_files_properties(${NSX_FB_SRC}/model_blob.S PROPERTIES
    COMPILE_DEFINITIONS "NSX_FB_MODEL_PATH=\"${NSX_FB_MODEL}\""
    OBJECT_DEPENDS "${NSX_FB_MODEL}")
set_source_files_properties(${NSX_FB_JPEGDEC}/JPEGDEC.cpp PROPERTIES
    COMPILE_OPTIONS "-include;${NSX_FB_SRC}/jpegdec_platform.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${NSX_FB_MODEL}")
# GCC's pre-allocation scheduler hoists every load of the Helium inner loops ahead of their
# multiplies and then spills vector registers (measured: depthwise -12 %, stem -3 % without it).
set_source_files_properties(${NSX_FB_SRC}/nn_kernels.c ${NSX_FB_SRC}/nn_patchconv.c
    PROPERTIES COMPILE_OPTIONS "-fno-schedule-insns")

target_include_directories(nsx_face_blur
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/includes-api>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${NSX_FB_SRC}
        ${CMAKE_CURRENT_LIST_DIR}/third_party/arducam
        ${NSX_FB_JPEGDEC}
)
# __MCUXPRESSO selects JPEGDEC's plain bare-metal code path (no Arduino headers).
target_compile_definitions(nsx_face_blur PRIVATE
    __MCUXPRESSO
    NSXV_CPU_MHZ=${NSX_FB_CPU_MHZ}
    NSXV_CAMERA_IOM=${NSX_FB_CAMERA_IOM}
    NSX_FB_TCM_ARENA=${NSX_FB_TCM_ARENA}
    NSX_FB_DCT=$<BOOL:${NSX_FB_DCT}>
    CAMERA_BATCH_BYTES=${NSX_FB_CAMERA_BATCH_BYTES}u
    CAMERA_BATCH_FRAMES=${NSX_FB_CAMERA_BATCH_FRAMES}u
    CAMERA_NEWEST_FRAME=$<BOOL:${NSX_FB_CAMERA_NEWEST_FRAME}>
    NSX_FB_WEIGHT_POOL_BYTES=${NSX_FB_WEIGHT_POOL_BYTES}u
    NSX_FB_DW_TCM_SCRATCH_BYTES=${NSX_FB_DW_TCM_SCRATCH_BYTES}u
    NSX_FB_DW_CHECK=$<BOOL:${NSX_FB_DW_CHECK}>
    NSX_FB_CAMERA_TCB_SRAM=${NSX_FB_CAMERA_TCB_SRAM}
    NSX_FB_MODEL_SIZE=${NSX_FB_MODEL_SIZE}u
    NSX_FB_MODEL_CRC32=${NSX_FB_MODEL_CRC32}u
)
# The performance mode the board table's NSX_FB_CPU_MHZ assumes; the app must select it.
target_compile_definitions(nsx_face_blur PUBLIC NSX_FB_PERF_MAX=${NSX_FB_PERF_MAX} NSX_FB_CPU_MHZ=${NSX_FB_CPU_MHZ})
target_link_libraries(nsx_face_blur PUBLIC nsx::core nsx::soc_hal nsx::helia_rt nsx::cmsis_nn)
install(TARGETS nsx_face_blur EXPORT nsxTargets)
