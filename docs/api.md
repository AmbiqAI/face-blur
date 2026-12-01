# Module API

The `nsx-face-blur` module (`module/`, CMake target `nsx::face_blur`) captures camera frames and returns them
blurred. Its public header is `module/includes-api/nsx_face_blur.h`; `app/src/main.c` is a complete example.

## Guarantees

- Only blurred frames are reachable through the API. When the model or the blur fails, the module returns the frame
  fully blurred (flag `NSX_FB_FLAG_FALLBACK`) or, with `drop_on_failure`, returns `NSX_FB_E_DROPPED` and no frame.
- A face the model does not detect is not a failure: it stays sharp in an otherwise normal frame.
- `nsx_face_blur_init` checks the CRC32 of the compiled model weights and refuses a model that does not match.
- No dynamic memory allocation.

## Use

```c
#include "nsx_face_blur.h"

nsx_fb_config_t config;
nsx_face_blur_default_config(&config);
if (nsx_face_blur_init(&config) != NSX_FB_OK) {
    return; /* No model: produce no frames. */
}
if (nsx_face_blur_camera_start() != NSX_FB_OK) {
    /* nsx_face_blur_next returns NSX_FB_E_CAMERA until a later nsx_face_blur_camera_start succeeds. */
}

for (;;) {
    nsx_fb_frame_t frame;
    if (nsx_face_blur_next(&frame) == NSX_FB_OK) {
        /* JPEG-domain build (default): frame.jpeg, frame.jpeg_bytes. Pixel build: frame.pixels (RGB565). */
        nsx_face_blur_release(&frame);
    }
}
```

## Rules for callers

- Call the API from one execution context (the main loop). It is not reentrant and must not be called from an
  interrupt handler.
- At most two frames can be held at once. While two are held, `nsx_face_blur_next` and `nsx_face_blur_process`
  return `NSX_FB_E_DROPPED` (the same code as a failed blur) and count the frame in the `dropped` statistic. Release
  each frame with `nsx_face_blur_release`.
- A frame's `pixels` or `jpeg` pointer is valid until `nsx_face_blur_release`.

## Build variants

| | JPEG-domain build (`NSX_FB_DCT=ON`, default) | Pixel build (`NSX_FB_DCT=OFF`) |
|---|---|---|
| Model | `face_blur_dct_int8.tflite` | `face_blur_soft256_v2_int8.tflite` |
| Model input | DCT coefficients of the camera JPEG, 40x30 blocks | 256x256 RGB, resized from the frame |
| Model output | One blur weight per 8x8 block (40x30) | 128x128 blur-weight map |
| Frame returned | 320x240 baseline JPEG, `NSX_FB_FLAG_JPEG` set | 320x240 RGB565 |
| Default `score_threshold` | 0.20 | 0.35 |

## Configuration (`nsx_fb_config_t`)

Get the defaults from `nsx_face_blur_default_config`, change fields, then pass the struct to `nsx_face_blur_init`.

| Field | Default | Valid values | Effect |
|---|---|---|---|
| `score_threshold` | 0.20 (JPEG-domain build), 0.35 (pixel build) | Greater than 0 and less than 1 | Model probability at which the blur weight reaches 1. The weight rises from 0 at 0.4 x `score_threshold` to 1 at `score_threshold`. Lower values blur more. |
| `strength` | 40 | 1 to 255 | Blur size, relative to the size of the blurred region. JPEG-domain build: each block is averaged over a radius of (longer side of the region in blocks x `strength` / 256) + 1 blocks. Pixel build: Gaussian sigma = longer side of the region in pixels x `strength` / 256. |
| `drop_on_failure` | `false` | `true`, `false` | On a model or blur failure: `false` returns the frame fully blurred, `true` drops it. |
| `dilate_px` | 8 | 0 to 64 | Reserved: it has no effect with the shipped models. The pixel build rejects values above 64. |

`nsx_face_blur_init` returns `NSX_FB_E_ARG` for a value out of range.

## Functions

| Function | Returns |
|---|---|
| `nsx_face_blur_default_config(config)` | `NSX_FB_OK`; `NSX_FB_E_ARG` if `config` is NULL |
| `nsx_face_blur_init(config)` | `NSX_FB_OK`; `NSX_FB_E_ARG` for a NULL or invalid config; `NSX_FB_E_STATE` if already initialized; `NSX_FB_E_MODEL` if the model fails to load, fails its CRC32 check or (with `NSX_FB_SELFTEST=ON`) its self-test |
| `nsx_face_blur_camera_start()` | `NSX_FB_OK`; `NSX_FB_E_CAMERA` if the camera does not respond. Call again to retry. |
| `nsx_face_blur_camera_ready()` | `true` while the camera is running |
| `nsx_face_blur_next(out)` | Captures a frame and blurs it. `NSX_FB_OK` with `*out` filled; `NSX_FB_E_ARG` if `out` is NULL; `NSX_FB_E_STATE` before init; `NSX_FB_E_CAMERA` if the camera is not running or the capture failed (after 3 failures in a row the module restarts the camera); `NSX_FB_E_DROPPED` if no blurred frame could be produced |
| `nsx_face_blur_process(jpeg, bytes, out)` | Blurs a 320x240 baseline JPEG you supply, at most 98,304 bytes. Same results as `nsx_face_blur_next`, without the camera. The JPEG-domain build accepts only the camera's format (8-bit, 3 components, 4:2:2 sampling, one scan, no restart markers) and returns `NSX_FB_E_DROPPED` for anything else |
| `nsx_face_blur_release(frame)` | `NSX_FB_OK`; `NSX_FB_E_ARG` for a NULL or already released frame |
| `nsx_face_blur_downsample_half(src, w, h, dst, dst_pixels)` | 2x2 box average of an RGB565 image into `dst`. `NSX_FB_E_ARG` for odd or zero sizes, a too small `dst` or overlapping buffers |
| `nsx_face_blur_set_idle(fn)` | Sets a function called during long-running work (decode, inference, capture wait). Keep it short. NULL removes it |
| `nsx_face_blur_set_stage_hook(fn)` | JPEG-domain build: sets a function called at every pipeline stage change with an `NSX_FB_STAGE_*` value. NULL removes it. No effect in the pixel build |
| `nsx_face_blur_stats(stats)` | Counters since start-up (frames, drops, fallbacks, model and camera errors, model memory in use, camera SPI clock) |
| `nsx_face_blur_crc32(data, bytes)` | CRC32 (the one used for the model check and the USB stream) |
| `nsx_face_blur_now_us()` | Microseconds since first call, from the CPU cycle counter; wraps after about 71 minutes |

## Frames (`nsx_fb_frame_t`)

| Field | Meaning |
|---|---|
| `jpeg`, `jpeg_bytes` | JPEG-domain build: the blurred 320x240 JPEG |
| `pixels` | Pixel build: 320x240 RGB565, little-endian |
| `width`, `height` | 320, 240 |
| `regions` | Number of blurred regions |
| `flags` | `NSX_FB_FLAG_SANITIZED` (always set), `NSX_FB_FLAG_FALLBACK` (whole frame blurred), `NSX_FB_FLAG_JPEG` |
| `*_us` | Time spent in each stage of this frame, microseconds |

## Memory

| | JPEG-domain build | Pixel build |
|---|---|---|
| Model weights in MRAM | 198,276 bytes | 276,960 bytes |
| Of these, copied to DTCM at init | 40,960 bytes | 32,768 bytes |
| Model working memory, DTCM | 81,920 bytes | 65,536 bytes |
| Model working memory, SRAM | 245,760 bytes | 196,608 bytes |
| Firmware image (Apollo330P, whole app) | 351,628 bytes | 481,620 bytes |

MRAM is the Apollo's non-volatile program memory; the firmware image is flashed there. DTCM is the CPU's small,
fastest data RAM; SRAM is the larger shared data RAM. The model weights are smaller than the `.tflite` files (245,368
and 333,952 bytes) because the files also hold the model's graph and metadata. The pixel build's weights include the
first layer's tables, which the firmware runs itself.

The model numbers come from the heliaAOT memory reports, `module/aot/face_blur_dct_aot/fbdct_residency.json` and
`module/aot/face_blur_v2_aot/fbv2_residency.json`.
