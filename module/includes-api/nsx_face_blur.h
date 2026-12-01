/**
 * @file nsx_face_blur.h
 * @brief Standalone on-device face blurring with an INT8 segmentation model (docs/api.md).
 *
 * JPEG-domain build (NSX_FB_DCT=1, default): camera JPEG -> DCT coefficients -> one blur weight per
 * 8x8 block (40x30) -> blurred blocks re-encoded -> 320x240 JPEG.
 * Pixel build (NSX_FB_DCT=0): camera JPEG -> 320x240 RGB565 -> 128x128 blur-weight map -> each pixel
 * mixed between blurred and original by its weight.
 *
 * Only sanitized frames are ever reachable through this API. A model or blur failure
 * ends in a whole-frame blur (or a drop, by configuration), never a raw frame.
 *
 * A segmenter miss is not a failure: a face the model does not see stays sharp.
 */
#ifndef NSX_FACE_BLUR_H
#define NSX_FACE_BLUR_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NSX_FB_FRAME_WIDTH 320u
#define NSX_FB_FRAME_HEIGHT 240u

typedef enum {
    NSX_FB_OK = 0,
    NSX_FB_E_ARG,     /* NULL, out of range or undersized argument */
    NSX_FB_E_STATE,   /* not initialized, or already initialized */
    NSX_FB_E_MODEL,   /* embedded model corrupt or rejected */
    NSX_FB_E_CAMERA,  /* camera unavailable or capture failed */
    NSX_FB_E_DROPPED, /* frame could not be sanitized: nothing may be emitted */
} nsx_fb_status_t;

typedef struct {
    float score_threshold;   /* (0, 1): probability at which the weight reaches 1; default 0.35, or 0.20 in the DCT build */
    uint8_t dilate_px;       /* binary segmenters only: mask growth in frame pixels, 0..64; default 8 */
    uint8_t strength;        /* sigma = longer side of region * strength / 256, > 0; default 40 */
    bool drop_on_failure;    /* true: drop on failure; false: blur the whole frame (default) */
} nsx_fb_config_t;

/* NSX_FB_FLAG_* in nsx_fb_frame_t.flags */
#define NSX_FB_FLAG_SANITIZED 0x01u
#define NSX_FB_FLAG_FALLBACK 0x02u /* whole frame blurred: segmentation was unavailable */
#define NSX_FB_FLAG_JPEG 0x04u     /* the frame is a JPEG (jpeg/jpeg_bytes), not RGB565 pixels */

typedef struct {
    const uint16_t *pixels; /* RGB565 little-endian; valid until nsx_face_blur_release(); NULL for a JPEG frame */
    const uint8_t *jpeg;    /* NSX_FB_FLAG_JPEG builds: the blurred baseline JPEG; valid until release */
    uint32_t jpeg_bytes;
    uint16_t width;
    uint16_t height;
    uint8_t regions;        /* blurred mask regions */
    uint8_t flags;
    uint32_t decode_us;
    uint32_t inference_us;
    uint32_t blur_us;
    uint32_t total_us;           /* decode through blur */
    uint32_t capture_wait_us;    /* nsx_face_blur_next only: waiting for the camera's frame */
    uint32_t camera_transfer_us; /* nsx_face_blur_next only: SPI time of the frame's camera batch (DMA) */
    uint32_t preprocess_us;      /* frame -> model input (near 0 when fused into the first layer) */
    uint32_t postprocess_us;     /* blur weights / mask, regions */
    uint32_t encode_us;          /* JPEG builds: entropy re-encode (decode_us is the entropy decode) */
    uint32_t camera_age_us;      /* nsx_face_blur_next only: frame capture to delivery by the camera driver */
    int32_t slot_;               /* private */
} nsx_fb_frame_t;

typedef struct {
    uint32_t frames;
    uint32_t dropped;
    uint32_t fallbacks;
    uint32_t inference_errors;
    uint32_t camera_errors;
    uint32_t arena_used_bytes;
    uint32_t camera_bus_hz;
    uint8_t camera_init_stage;
} nsx_fb_stats_t;

nsx_fb_status_t nsx_face_blur_default_config(nsx_fb_config_t *config);

/* CRC-checks and loads the embedded model and turns blurring on. */
nsx_fb_status_t nsx_face_blur_init(const nsx_fb_config_t *config);

/* Starts (or restarts) the camera. */
nsx_fb_status_t nsx_face_blur_camera_start(void);
bool nsx_face_blur_camera_ready(void);

/* Captures one frame and sanitizes it. On NSX_FB_OK the caller owns *out until release. */
nsx_fb_status_t nsx_face_blur_next(nsx_fb_frame_t *out);

/* Sanitizes a caller-supplied QVGA JPEG. */
nsx_fb_status_t nsx_face_blur_process(const uint8_t *jpeg, uint32_t jpeg_bytes, nsx_fb_frame_t *out);

nsx_fb_status_t nsx_face_blur_release(nsx_fb_frame_t *frame);

/* 2x2 box average into dst (width/2 x height/2). Even width and height only; src and dst must not overlap. */
nsx_fb_status_t nsx_face_blur_downsample_half(const uint16_t *src, uint16_t width, uint16_t height, uint16_t *dst,
                                              uint32_t dst_pixels);

/* Called from long-running work (decode, inference, capture wait); keep it short. NULL = none. */
void nsx_face_blur_set_idle(void (*idle)(void));

/* Pipeline stages passed to the stage hook; the values match nsx_power_monitor_state_t. */
#define NSX_FB_STAGE_IDLE 0u      /* outside frame processing, including the capture wait */
#define NSX_FB_STAGE_DECODE 1u    /* entropy decode and model input preparation */
#define NSX_FB_STAGE_POST 2u      /* weights, coefficient blur and re-encode */
#define NSX_FB_STAGE_INFERENCE 3u

/* Called at every stage boundary of a frame (JPEG-domain build only); keep it to a few instructions. NULL = none. */
void nsx_face_blur_set_stage_hook(void (*hook)(uint8_t stage));

nsx_fb_status_t nsx_face_blur_stats(nsx_fb_stats_t *stats);

uint32_t nsx_face_blur_crc32(const void *data, uint32_t bytes);

/* Microseconds since first use, from the cycle counter (wraps after 71 minutes). */
uint32_t nsx_face_blur_now_us(void);

#ifdef __cplusplus
}
#endif

#endif
