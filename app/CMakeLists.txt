# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required(VERSION 3.24)
project(nsx_face_blur_app LANGUAGES C CXX ASM)

set(NSX_BOARD "apollo330mP_evb" CACHE STRING "Target board")

include(${CMAKE_CURRENT_LIST_DIR}/cmake/nsx/modules.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/nsx/nsx_app_bootstrap.cmake)

nsx_bootstrap_app(
    APP_ROOT "${CMAKE_CURRENT_LIST_DIR}"
    BOARD "${NSX_BOARD}"
    MODULES ${NSX_APP_MODULES}
)

# High-speed USB on Apollo330/510L needs the 48 MHz RF crystal, which only the
# radio subsystem can start; this app never boots it. Those boards stay on HFRC
# full speed and stream half-resolution frames to fit ~1 MB/s.
if(NSX_BOARD MATCHES "^apollo(330mP|510dL)_evb$")
    set(NSX_FB_USB_SPEED OPT_MODE_FULL_SPEED)
    set(NSX_FB_USB_HALF_RES 1)
else()
    set(NSX_FB_USB_SPEED OPT_MODE_HIGH_SPEED)
    set(NSX_FB_USB_HALF_RES 0)
endif()

# NSX writes the WebUSB landing URL's scheme byte as HTTPS, but the viewer is
# served over plain HTTP on localhost.
set(NSX_FB_DESCRIPTORS "${CMAKE_CURRENT_LIST_DIR}/modules/nsx-ambiq-sdk/modules/nsx-usb/src/overrides/nsx_usb_descriptors.c")
file(READ "${NSX_FB_DESCRIPTORS}" NSX_FB_DESC)
string(REPLACE "s_webusb_url_desc[2] = 1;" "s_webusb_url_desc[2] = 0;" NSX_FB_DESC_PATCHED "${NSX_FB_DESC}")
if(NSX_FB_DESC_PATCHED STREQUAL NSX_FB_DESC)
    message(FATAL_ERROR "Unable to patch the WebUSB URL scheme")
endif()
set(NSX_FB_DESC_FILE "${CMAKE_CURRENT_BINARY_DIR}/generated/nsx_usb_descriptors_http.c")
file(CONFIGURE OUTPUT "${NSX_FB_DESC_FILE}" CONTENT "${NSX_FB_DESC_PATCHED}" @ONLY)
get_target_property(NSX_FB_SOURCES nsx_ambiq_usb SOURCES)
list(FIND NSX_FB_SOURCES "${NSX_FB_DESCRIPTORS}" NSX_FB_DESC_POS)
if(NSX_FB_DESC_POS EQUAL -1)
    message(FATAL_ERROR "nsx_ambiq_usb does not build nsx_usb_descriptors.c; cannot patch it")
endif()
list(REMOVE_ITEM NSX_FB_SOURCES "${NSX_FB_DESCRIPTORS}")
set_property(TARGET nsx_ambiq_usb PROPERTY SOURCES "${NSX_FB_SOURCES}")
target_sources(nsx_ambiq_usb PRIVATE "${NSX_FB_DESC_FILE}")

# TinyUSB's stock vendor FIFO and IN endpoint buffer are one or two packets, so
# every packet would wait for tud_task(). A 16 KiB FIFO and a multi-packet IN
# transfer let the controller drain a frame while the pipeline runs.
set(NSX_FB_USB_SRC "${CMAKE_CURRENT_LIST_DIR}/modules/nsx-ambiq-sdk/modules/nsx-ambiq-usb/sdk/src")
file(READ "${NSX_FB_USB_SRC}/tusb_config.h" NSX_FB_TUSB)
string(REPLACE
    "#define CFG_TUD_VENDOR_TX_BUFSIZE (TUD_OPT_HIGH_SPEED ? 512 : 256)"
    "#define CFG_TUD_VENDOR_TX_BUFSIZE 16384"
    NSX_FB_TUSB_PATCHED "${NSX_FB_TUSB}")
if(NSX_FB_TUSB_PATCHED STREQUAL NSX_FB_TUSB)
    message(FATAL_ERROR "Unable to patch TinyUSB vendor TX FIFO size")
endif()
set(NSX_FB_TUSB_FILE "${CMAKE_CURRENT_BINARY_DIR}/generated/tusb_config_face_blur.h")
file(CONFIGURE OUTPUT "${NSX_FB_TUSB_FILE}" CONTENT "${NSX_FB_TUSB_PATCHED}" @ONLY)

file(READ "${NSX_FB_USB_SRC}/usb/vendor_device.c" NSX_FB_VENDOR)
string(REPLACE "TUD_EPBUF_DEF(epin, CFG_TUD_VENDOR_EPSIZE);" "TUD_EPBUF_DEF(epin, NSX_FB_VENDOR_IN_BUFSIZE);"
    NSX_FB_VENDOR_PATCHED "${NSX_FB_VENDOR}")
string(REPLACE "p_epbuf->epin, CFG_TUD_VENDOR_EPSIZE);" "p_epbuf->epin, NSX_FB_VENDOR_IN_BUFSIZE);"
    NSX_FB_VENDOR_PATCHED "${NSX_FB_VENDOR_PATCHED}")
string(FIND "${NSX_FB_VENDOR_PATCHED}" "TUD_EPBUF_DEF(epin, NSX_FB_VENDOR_IN_BUFSIZE);" NSX_FB_POS1)
string(FIND "${NSX_FB_VENDOR_PATCHED}" "p_epbuf->epin, NSX_FB_VENDOR_IN_BUFSIZE);" NSX_FB_POS2)
if(NSX_FB_POS1 EQUAL -1 OR NSX_FB_POS2 EQUAL -1)
    message(FATAL_ERROR "Unable to patch the TinyUSB vendor IN endpoint buffer size")
endif()
set(NSX_FB_VENDOR_FILE "${CMAKE_CURRENT_BINARY_DIR}/generated/vendor_device_face_blur.c")
file(CONFIGURE OUTPUT "${NSX_FB_VENDOR_FILE}" CONTENT "${NSX_FB_VENDOR_PATCHED}" @ONLY)

get_target_property(NSX_FB_USB_SOURCES nsx_ambiq_usb SOURCES)
list(FIND NSX_FB_USB_SOURCES "${NSX_FB_USB_SRC}/usb/vendor_device.c" NSX_FB_VENDOR_POS)
if(NSX_FB_VENDOR_POS EQUAL -1)
    message(FATAL_ERROR "nsx_ambiq_usb does not build vendor_device.c; cannot patch it")
endif()
list(REMOVE_ITEM NSX_FB_USB_SOURCES "${NSX_FB_USB_SRC}/usb/vendor_device.c")
set_property(TARGET nsx_ambiq_usb PROPERTY SOURCES "${NSX_FB_USB_SOURCES}")
target_sources(nsx_ambiq_usb PRIVATE "${NSX_FB_VENDOR_FILE}")
target_include_directories(nsx_ambiq_usb PRIVATE "${NSX_FB_USB_SRC}/usb")
target_compile_definitions(nsx_ambiq_usb PRIVATE NSX_FB_VENDOR_IN_BUFSIZE=16384)

foreach(_target nsx_ambiq_usb nsx_usb)
    target_compile_definitions(${_target} PRIVATE
        "CFG_TUSB_CONFIG_FILE=\"${NSX_FB_TUSB_FILE}\""
        "BOARD_DEVICE_RHPORT_SPEED=${NSX_FB_USB_SPEED}"
    )
    if(NSX_SOC_FAMILY MATCHES "^apollo(5|330|510)")
        target_compile_definitions(${_target} PRIVATE AM_CFG_USB_DMA_MODE_1)
    endif()
endforeach()

add_executable(nsx_face_blur_app src/main.c)
target_compile_definitions(nsx_face_blur_app PRIVATE NSX_FB_USB_HALF_RES=${NSX_FB_USB_HALF_RES})
option(NSX_FB_POWER_BENCH "Power bench: no USB/ITM, stage on the power-monitor GPIOs" OFF)
target_compile_definitions(nsx_face_blur_app PRIVATE NSX_FB_POWER_BENCH=$<BOOL:${NSX_FB_POWER_BENCH}>)
set(NSX_FB_BENCH_IMAGE "" CACHE FILEPATH "Power bench: process this camera JPEG in a loop instead of the camera")
if(NSX_FB_BENCH_IMAGE)
    if(NOT NSX_FB_POWER_BENCH)
        message(FATAL_ERROR "NSX_FB_BENCH_IMAGE needs NSX_FB_POWER_BENCH=ON")
    endif()
    if(NOT EXISTS "${NSX_FB_BENCH_IMAGE}")
        message(FATAL_ERROR "NSX_FB_BENCH_IMAGE not found: ${NSX_FB_BENCH_IMAGE}")
    endif()
    target_sources(nsx_face_blur_app PRIVATE src/bench_image.S)
    set_source_files_properties(src/bench_image.S PROPERTIES
        COMPILE_DEFINITIONS "NSX_FB_BENCH_IMAGE_PATH=\"${NSX_FB_BENCH_IMAGE}\""
        OBJECT_DEPENDS "${NSX_FB_BENCH_IMAGE}")
    target_compile_definitions(nsx_face_blur_app PRIVATE NSX_FB_BENCH_IMAGE=1)
endif()
target_link_libraries(nsx_face_blur_app PRIVATE
    nsx::board
    nsx::runtime_core
    nsx::power
    nsx::usb
    nsx::face_blur
)

nsx_finalize_app(nsx_face_blur_app)
