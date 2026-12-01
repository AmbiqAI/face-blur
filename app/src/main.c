/* SPDX-License-Identifier: LicenseRef-Ambiq-Hardware-Only */
/*
 * Standalone face blur: boots straight into capture -> segment -> blur and
 * streams only sanitized frames over WebUSB to web/index.html. The pipeline keeps
 * running with no viewer attached; statistics also go to SWO.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "am_mcu_apollo.h"
#include "nsx_core.h"
#include "nsx_face_blur.h"
#include "nsx_mem.h"
#include "nsx_power.h"
#include "nsx_timer.h"
#include "nsx_usb.h"

#define WIRE_MAGIC 0x33564246u /* "FBV3" */
#define WIRE_FLAG_FALLBACK 0x01u
#define WIRE_FLAG_JPEG 0x02u /* payload is a baseline JPEG, not RGB565 */
#define WIRE_FLAG_CAMERA_DOWN 0x40u
#define WIRE_FLAG_MODEL_FAILED 0x80u

#define HALF_W (NSX_FB_FRAME_WIDTH / 2u)
#define HALF_H (NSX_FB_FRAME_HEIGHT / 2u)
#define MIN_WRITE_BYTES 8192u
#define STALL_US 250000u
#define CAMERA_RETRY_US 10000000u
#define STATUS_PERIOD_US 1000000u
#define STATS_PERIOD_US 5000000u

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint16_t width;
    uint16_t height;
    uint32_t sequence;
    uint32_t payload_bytes;
    uint32_t payload_crc32;
    uint16_t fps_x100;
    uint8_t regions;
    uint8_t flags;
    /* Per-stage timing of this frame, microseconds. */
    uint32_t capture_wait_us;
    uint32_t camera_transfer_us; /* SPI time of the frame's camera batch (DMA, overlaps other work) */
    uint32_t decode_us;
    uint32_t preprocess_us;
    uint32_t inference_us;
    uint32_t postprocess_us;
    uint32_t blur_us;
    uint32_t pipeline_us;        /* decode through blur */
    uint32_t downsample_us;
    uint32_t crc_us;
    uint32_t usb_send_us;        /* the previous frame's USB transfer */
    uint32_t frame_period_us;    /* since the previous frame */
    uint32_t encode_us;          /* JPEG frames: entropy re-encode */
    uint32_t frame_age_us;       /* camera capture to delivery to the pipeline */
} wire_header_t;
_Static_assert(sizeof(wire_header_t) == 80u, "wire header must be 80 bytes");

typedef struct {
    bool active;
    bool in_pump;
    bool holding;
    nsx_fb_frame_t held;
    wire_header_t header;
    uint32_t head_off;
    const uint8_t *body;
    uint32_t body_len;
    uint32_t body_off;
    uint32_t last_progress_us;
    uint32_t start_us;
    uint32_t last_send_us;
    uint32_t sent;
    uint32_t aborted;
} sender_t;

static NSX_MEM_SRAM_BSS uint8_t g_usb_tx[4096] __attribute__((aligned(16)));
static NSX_MEM_SRAM_BSS uint8_t g_usb_rx[4096] __attribute__((aligned(16)));
#if NSX_FB_USB_HALF_RES
static NSX_MEM_SRAM_BSS uint16_t g_half[HALF_W * HALF_H] __attribute__((aligned(32)));
#endif

static const nsx_usb_device_desc_t g_usb_descriptor = {
    .vid = 0xCAFE,
    .pid = 0x4013,
    .manufacturer = "AmbiqAI",
    .product = "NSX Face Blur",
    .serial = NSX_FB_USB_SERIAL, /* "FB-<firmware version>", read by the web page */
    .cdc_interface = "NSX Face Blur Log",
    .vendor_interface = "NSX Face Blur Stream",
    .webusb_url = NSX_FB_WEBUSB_HOST_PATH, /* scheme set by NSX_FB_WEBUSB_URL in CMakeLists.txt */
};

static nsx_usb_config_t g_usb = {
    .tx_buffer = g_usb_tx,
    .tx_buffer_len = sizeof(g_usb_tx),
    .rx_buffer = g_usb_rx,
    .rx_buffer_len = sizeof(g_usb_rx),
    .poll_interval_us = NSX_USB_DEFAULT_POLL_US,
    .timeout_ms = NSX_USB_DEFAULT_TIMEOUT_MS,
    .device_desc = &g_usb_descriptor,
};

static nsx_timer_config_t g_timer = {
    .api = &nsx_timer_V1_0_0,
    .timer = NSX_TIMER_COUNTER,
    .enableInterrupt = false,
};

/* Profiling, read over SWD by tools/profile.py: running sums of DWT cycles since boot. */
typedef struct {
    uint32_t loops;          /* frames returned by nsx_face_blur_next */
    uint32_t offered;        /* of those, handed to the sender */
    uint64_t loop_cycles;    /* one main-loop iteration that produced a frame */
    uint64_t next_cycles;    /* nsx_face_blur_next: capture + sanitize */
    uint64_t downsample_cycles;
    uint64_t crc_cycles;
    uint64_t pump_cycles;    /* all sender_pump calls (most run inside the module's idle hooks) */
    uint64_t pump_calls;
} app_profile_t;
volatile app_profile_t g_app_profile;

static uint32_t cycles(void) {
    if ((DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk) == 0u) {
        CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
        DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    }
    return DWT->CYCCNT;
}

static sender_t g_tx;
static bool g_usb_ok;
static uint32_t g_sequence;
static uint16_t g_fps_x100;

static void sender_finish(bool ok) {
    if (g_tx.holding) {
        (void)nsx_face_blur_release(&g_tx.held);
        g_tx.holding = false;
    }
    if (ok) {
        ++g_tx.sent;
        g_tx.last_send_us = nsx_face_blur_now_us() - g_tx.start_us;
    } else {
        ++g_tx.aborted;
    }
    g_tx.active = false;
}

/* Writes what the USB FIFO takes now, without waiting; a stalled host aborts the frame. */
static void sender_pump_once(void);

static void sender_pump(void) {
    const uint32_t start = cycles();
    sender_pump_once();
    g_app_profile.pump_cycles = g_app_profile.pump_cycles + (cycles() - start);
    g_app_profile.pump_calls = g_app_profile.pump_calls + 1u;
}

static void sender_pump_once(void) {
    if (!g_tx.active || g_tx.in_pump) {
        return;
    }
    g_tx.in_pump = true;
    if (!nsx_usb_vendor_connected(&g_usb)) {
        sender_finish(false);
        g_tx.in_pump = false;
        return;
    }
    const uint32_t head_left = sizeof(g_tx.header) - g_tx.head_off;
    const uint32_t left = head_left != 0u ? head_left : g_tx.body_len - g_tx.body_off;
    const uint8_t *src = head_left != 0u ? (const uint8_t *)&g_tx.header + g_tx.head_off : g_tx.body + g_tx.body_off;
    const uint32_t avail = nsx_usb_vendor_write_available(&g_usb);
    const uint32_t want = left < MIN_WRITE_BYTES ? left : MIN_WRITE_BYTES;
    if (avail < want) {
        if (nsx_face_blur_now_us() - g_tx.last_progress_us > STALL_US) {
            sender_finish(false);
        }
        g_tx.in_pump = false;
        return;
    }
    uint32_t written = 0u;
    const uint32_t n = left < avail ? left : avail;
    if (nsx_usb_vendor_send(&g_usb, src, n, &written) != NSX_STATUS_SUCCESS && written == 0u) {
        sender_finish(false);
        g_tx.in_pump = false;
        return;
    }
    if (written != 0u) {
        g_tx.last_progress_us = nsx_face_blur_now_us();
        if (head_left != 0u) {
            g_tx.head_off += written;
        } else {
            g_tx.body_off += written;
        }
    }
    if (g_tx.head_off == sizeof(g_tx.header) && g_tx.body_off == g_tx.body_len) {
        sender_finish(true);
    }
    g_tx.in_pump = false;
}

static uint32_t cycles_to_us(uint32_t c) {
    return c / (uint32_t)NSX_FB_CPU_MHZ;
}

/* `timing` carries the stage times (or is NULL for a status packet); identity and CRC are filled here. */
static void sender_begin(const uint8_t *body, uint32_t body_len, uint16_t width, uint16_t height, uint8_t regions,
                         uint8_t flags, const wire_header_t *timing) {
    if (timing != NULL) {
        g_tx.header = *timing;
    } else {
        memset(&g_tx.header, 0, sizeof(g_tx.header));
    }
    g_tx.header.magic = WIRE_MAGIC;
    g_tx.header.width = width;
    g_tx.header.height = height;
    g_tx.header.sequence = g_sequence++;
    g_tx.header.payload_bytes = body_len;
    g_tx.header.fps_x100 = g_fps_x100;
    g_tx.header.regions = regions;
    g_tx.header.flags = flags;
    g_tx.header.usb_send_us = g_tx.last_send_us;
    const uint32_t crc_start = cycles();
    g_tx.header.payload_crc32 = body_len != 0u ? nsx_face_blur_crc32(body, body_len) : 0u;
    const uint32_t crc_cycles = cycles() - crc_start;
    g_tx.header.crc_us = body_len != 0u ? cycles_to_us(crc_cycles) : 0u;
    g_app_profile.crc_cycles = g_app_profile.crc_cycles + crc_cycles;
    g_tx.start_us = nsx_face_blur_now_us();
    g_tx.head_off = 0u;
    g_tx.body = body;
    g_tx.body_len = body_len;
    g_tx.body_off = 0u;
    g_tx.last_progress_us = nsx_face_blur_now_us();
    g_tx.active = true;
}

/* Takes ownership of the frame: it is released here or when the send completes. */
static void offer_frame(nsx_fb_frame_t *frame, uint32_t frame_period_us) {
    if (!g_usb_ok || g_tx.active || !nsx_usb_vendor_connected(&g_usb)) {
        (void)nsx_face_blur_release(frame);
        return;
    }
    g_app_profile.offered = g_app_profile.offered + 1u;
    const bool jpeg = (frame->flags & NSX_FB_FLAG_JPEG) != 0u;
    const uint8_t flags = (uint8_t)(((frame->flags & NSX_FB_FLAG_FALLBACK) != 0u ? WIRE_FLAG_FALLBACK : 0u) |
                                    (jpeg ? WIRE_FLAG_JPEG : 0u));
    wire_header_t timing = {
        .capture_wait_us = frame->capture_wait_us,
        .camera_transfer_us = frame->camera_transfer_us,
        .decode_us = frame->decode_us,
        .preprocess_us = frame->preprocess_us,
        .inference_us = frame->inference_us,
        .postprocess_us = frame->postprocess_us,
        .blur_us = frame->blur_us,
        .pipeline_us = frame->total_us,
        .frame_period_us = frame_period_us,
        .encode_us = frame->encode_us,
        .frame_age_us = frame->camera_age_us,
    };
    if (jpeg) {
        if (frame->jpeg == NULL || frame->jpeg_bytes == 0u) {
            (void)nsx_face_blur_release(frame);
            return;
        }
        g_tx.held = *frame;
        g_tx.holding = true;
        sender_begin(frame->jpeg, frame->jpeg_bytes, frame->width, frame->height, frame->regions, flags, &timing);
        return;
    }
#if NSX_FB_USB_HALF_RES
    const uint32_t ds_start = cycles();
    const nsx_fb_status_t status = nsx_face_blur_downsample_half(frame->pixels, frame->width, frame->height, g_half,
                                                                 HALF_W * HALF_H);
    const uint32_t ds_cycles = cycles() - ds_start;
    g_app_profile.downsample_cycles = g_app_profile.downsample_cycles + ds_cycles;
    timing.downsample_us = cycles_to_us(ds_cycles);
    const uint8_t regions = frame->regions;
    (void)nsx_face_blur_release(frame);
    if (status == NSX_FB_OK) {
        sender_begin((const uint8_t *)g_half, sizeof(g_half), HALF_W, HALF_H, regions, flags, &timing);
    }
#else
    g_tx.held = *frame;
    g_tx.holding = true;
    sender_begin((const uint8_t *)frame->pixels, (uint32_t)frame->width * frame->height * 2u, frame->width,
                 frame->height, frame->regions, flags, &timing);
#endif
}

static void offer_status(uint8_t flags) {
    if (g_usb_ok && !g_tx.active && nsx_usb_vendor_connected(&g_usb)) {
        sender_begin(NULL, 0u, 0u, 0u, 0u, flags, NULL);
    }
}

static void print_stats(void) {
    nsx_fb_stats_t s;
    if (nsx_face_blur_stats(&s) == NSX_FB_OK) {
        nsx_printf("fps %u.%02u frames %lu dropped %lu fallback %lu infer_err %lu cam_err %lu arena %lu bus %lu "
                   "sent %lu aborted %lu\r\n",
                   g_fps_x100 / 100u, g_fps_x100 % 100u, (unsigned long)s.frames, (unsigned long)s.dropped,
                   (unsigned long)s.fallbacks, (unsigned long)s.inference_errors, (unsigned long)s.camera_errors,
                   (unsigned long)s.arena_used_bytes, (unsigned long)s.camera_bus_hz, (unsigned long)g_tx.sent,
                   (unsigned long)g_tx.aborted);
    }
}

#ifndef NSX_FB_BENCH_IMAGE
#define NSX_FB_BENCH_IMAGE 0
#endif

#if NSX_FB_POWER_BENCH
/*
 * Power bench: no USB, no ITM/SWO. Frames are sanitized back to back and released at once; the pipeline stage is
 * driven onto the power-monitor GPIOs (Apollo330P: GPIO 0 = bit 0, GPIO 1 = bit 1) for a Joulescope.
 * g_app_profile still counts frames for an SWD read after the measurement window.
 */
static const nsx_power_config_t g_bench_power = {
    .api = &nsx_power_V1_0_0,
    .perf_mode = NSX_POWER_PERF_HIGH, /* HP2 is requested separately so its failure is visible */
    .need_audadc = false,
    .need_ssram = true,
    .need_crypto = false,
    .need_ble = false,
    .need_usb = false,
    .need_iom = !NSX_FB_BENCH_IMAGE, /* the image bench leaves the camera and its IOM off */
    .need_uart = false,
    .small_tcm = false,
    .need_tempco = false,
    .need_itm = false,
    .need_xtal = false,
    .spotmgr_collapse = true,
};

volatile uint32_t g_bench_status; /* 0 = running; otherwise NSX_FB_BENCH_E_* (read over SWD) */
#define NSX_FB_BENCH_E_POWER 1u
#define NSX_FB_BENCH_E_PERF 2u
#define NSX_FB_BENCH_E_MONITOR 3u
#define NSX_FB_BENCH_E_INIT 4u
#define NSX_FB_BENCH_E_IMAGE 5u

#if NSX_FB_BENCH_IMAGE
/* A camera JPEG embedded at build time; copied to SRAM so the decoder reads it from where camera frames land. */
extern const uint8_t nsx_fb_bench_image[];
extern const uint8_t nsx_fb_bench_image_end[];
static NSX_MEM_SRAM_BSS uint8_t g_bench_jpeg[16384] __attribute__((aligned(32)));
static uint32_t g_bench_jpeg_bytes;
volatile uint32_t g_bench_frame_errors; /* frames the pipeline rejected (read over SWD) */

static bool bench_image_load(void) {
    const uint32_t n = (uint32_t)(nsx_fb_bench_image_end - nsx_fb_bench_image);
    if (n < 4u || n > sizeof(g_bench_jpeg) || nsx_fb_bench_image[0] != 0xFFu || nsx_fb_bench_image[1] != 0xD8u ||
        nsx_fb_bench_image[n - 2u] != 0xFFu || nsx_fb_bench_image[n - 1u] != 0xD9u) {
        return false;
    }
    memcpy(g_bench_jpeg, nsx_fb_bench_image, n);
    g_bench_jpeg_bytes = n;
    return true;
}
#endif

static void bench_stage(uint8_t stage) {
    nsx_power_monitor_set_state((nsx_power_monitor_state_t)(stage & 0x3u));
}

/* Fail closed: on any setup error the monitor GPIOs stay idle and no frame is processed. */
__attribute__((noreturn)) static void power_bench_main(void) {
    if (nsx_power_configure(&g_bench_power) != NSX_STATUS_SUCCESS) {
        g_bench_status = NSX_FB_BENCH_E_POWER;
    } else if (nsx_power_set_performance_mode(NSX_FB_PERF_MAX ? NSX_POWER_PERF_MAX : NSX_POWER_PERF_HIGH) !=
               NSX_STATUS_SUCCESS) {
        g_bench_status = NSX_FB_BENCH_E_PERF;
    } else if (nsx_power_monitor_init() != NSX_STATUS_SUCCESS) {
        g_bench_status = NSX_FB_BENCH_E_MONITOR;
    }
    nsx_fb_config_t config;
    (void)nsx_face_blur_default_config(&config);
    if (g_bench_status == 0u && nsx_face_blur_init(&config) != NSX_FB_OK) {
        g_bench_status = NSX_FB_BENCH_E_INIT;
    }
#if NSX_FB_BENCH_IMAGE
    if (g_bench_status == 0u && !bench_image_load()) {
        g_bench_status = NSX_FB_BENCH_E_IMAGE;
    }
#endif
    if (g_bench_status != 0u) {
        while (true) {
            __WFI();
        }
    }
    nsx_face_blur_set_stage_hook(bench_stage);

#if NSX_FB_BENCH_IMAGE
    /* Fail closed: a frame the pipeline rejects is counted, and the stage pins never leave idle for it. */
    while (true) {
        nsx_fb_frame_t frame;
        const uint32_t loop_start = cycles();
        if (nsx_face_blur_process(g_bench_jpeg, g_bench_jpeg_bytes, &frame) == NSX_FB_OK) {
            (void)nsx_face_blur_release(&frame);
        } else {
            g_bench_frame_errors = g_bench_frame_errors + 1u;
        }
        g_app_profile.loop_cycles = g_app_profile.loop_cycles + (cycles() - loop_start);
        g_app_profile.loops = g_app_profile.loops + 1u;
    }
#else
    bool camera_ok = nsx_face_blur_camera_start() == NSX_FB_OK;
    uint32_t last_camera_try = nsx_face_blur_now_us();
    while (true) {
        if (!camera_ok) {
            const uint32_t now = nsx_face_blur_now_us();
            if (now - last_camera_try >= CAMERA_RETRY_US) {
                last_camera_try = now;
                camera_ok = nsx_face_blur_camera_start() == NSX_FB_OK;
            }
            continue;
        }
        nsx_fb_frame_t frame;
        const uint32_t loop_start = cycles();
        const nsx_fb_status_t status = nsx_face_blur_next(&frame);
        const uint32_t next_cycles = cycles() - loop_start;
        if (status == NSX_FB_E_CAMERA) {
            camera_ok = nsx_face_blur_camera_ready();
            continue;
        }
        if (status == NSX_FB_OK) {
            (void)nsx_face_blur_release(&frame);
        }
        g_app_profile.next_cycles = g_app_profile.next_cycles + next_cycles;
        g_app_profile.loop_cycles = g_app_profile.loop_cycles + (cycles() - loop_start);
        g_app_profile.loops = g_app_profile.loops + 1u;
    }
#endif
}
#endif

int main(void) {
    nsx_core_config_t core = {.api = &nsx_core_V1_0_0};
    (void)nsx_core_init(&core);
    __enable_irq();
    (void)nsx_cache_enable();
#if NSX_FB_POWER_BENCH
    power_bench_main();
#endif
    nsx_itm_printf_enable();

    if (nsx_power_configure(&nsx_power_all_on) != NSX_STATUS_SUCCESS ||
        nsx_power_set_performance_mode(NSX_FB_PERF_MAX ? NSX_POWER_PERF_MAX : NSX_POWER_PERF_HIGH) != NSX_STATUS_SUCCESS) {
        nsx_printf("Power setup failed; continuing at the boot clock (timings assume %u MHz)\r\n",
                   (unsigned)NSX_FB_CPU_MHZ);
    }
    if (nsx_timer_init(&g_timer) != NSX_STATUS_SUCCESS) {
        nsx_printf("Timer init failed\r\n");
    }
    g_usb_ok = nsx_usb_init(&g_usb) == NSX_STATUS_SUCCESS;
    if (!g_usb_ok) {
        nsx_printf("USB init failed; running without a viewer\r\n");
    }

    nsx_fb_config_t config;
    (void)nsx_face_blur_default_config(&config);
    const nsx_fb_status_t init = nsx_face_blur_init(&config);
    if (init != NSX_FB_OK) {
        /* Fail closed: no model means no frames at all, only the status report. */
        nsx_printf("Face blur init failed: %d\r\n", (int)init);
    }
    nsx_face_blur_set_idle(sender_pump);

    bool camera_ok = nsx_face_blur_camera_start() == NSX_FB_OK;
    nsx_printf(camera_ok ? "Camera ready\r\n" : "Camera init failed; retrying every 10 s\r\n");

    uint32_t last_camera_try = nsx_face_blur_now_us();
    uint32_t last_status = last_camera_try;
    uint32_t last_stats = last_camera_try;
    uint32_t fps_start = last_camera_try;
    uint32_t fps_frames = 0u;
    uint32_t last_frame_us = 0u;

    while (true) {
        sender_pump();
        const uint32_t now = nsx_face_blur_now_us();
        if (now - last_stats >= STATS_PERIOD_US) {
            last_stats = now;
            print_stats();
        }
        camera_ok = nsx_face_blur_camera_ready();
        if (!camera_ok && now - last_camera_try >= CAMERA_RETRY_US) {
            last_camera_try = now;
            if (nsx_face_blur_camera_start() == NSX_FB_OK) {
                nsx_printf("Camera recovered\r\n");
                continue;
            }
            nsx_printf("Camera retry failed\r\n");
        }
        if (init != NSX_FB_OK || !camera_ok) {
            if (now - last_status >= STATUS_PERIOD_US) {
                last_status = now;
                offer_status((init != NSX_FB_OK ? WIRE_FLAG_MODEL_FAILED : 0u) |
                             (!camera_ok ? WIRE_FLAG_CAMERA_DOWN : 0u));
            }
            nsx_delay_us(1000u);
            continue;
        }

        nsx_fb_frame_t frame;
        const uint32_t loop_start = cycles();
        const nsx_fb_status_t status = nsx_face_blur_next(&frame);
        const uint32_t next_cycles = cycles() - loop_start;
        if (status == NSX_FB_E_CAMERA) {
            nsx_delay_us(20000u);
            continue;
        }
        if (status != NSX_FB_OK) {
            continue;
        }
        ++fps_frames;
        const uint32_t t = nsx_face_blur_now_us();
        const uint32_t frame_period_us = last_frame_us != 0u ? t - last_frame_us : 0u;
        last_frame_us = t;
        if (t - fps_start >= STATUS_PERIOD_US) {
            g_fps_x100 = (uint16_t)((uint64_t)fps_frames * 100000000u / (t - fps_start));
            fps_frames = 0u;
            fps_start = t;
        }
        offer_frame(&frame, frame_period_us);
        g_app_profile.next_cycles = g_app_profile.next_cycles + next_cycles;
        g_app_profile.loop_cycles = g_app_profile.loop_cycles + (cycles() - loop_start);
        g_app_profile.loops = g_app_profile.loops + 1u;
    }
}
