# Performance

## Setup

| | |
|---|---|
| Board | Apollo330P EVB with an Arducam Mega (OV5640) camera |
| Firmware | This repository, built as in [build-from-source.md](build-from-source.md): models compiled with heliaAOT 1.13.0, kernels from ns-cmsis-nn v7.47.2, xPack GCC 15.2.1-1.1, NSX 0.7.8 |
| Date | 2026-12-01 |
| Conditions | Camera running, every frame sent to a viewer over USB (`tools/view.py`) |
| Method | `tools/profile.py` reads the firmware's running timing sums through the J-Link (SWD debug port) twice, 20 s apart, and divides the difference by the frames in between. The frame rate is the frames blurred in that window. |

## Frame rate and latency

Milliseconds per frame, averaged over 20 s.

| Stage | JPEG-domain, 250 MHz (default) | JPEG-domain, 192 MHz (`NSX_FB_HP1=ON`) | Pixel build, 250 MHz (`NSX_FB_DCT=OFF`) |
|---|---|---|---|
| JPEG decode (to DCT coefficients, or to pixels) | 3.61 | 4.71 | 12.22 |
| Model input preparation | 0.01 | 0.01 | 0.06 |
| Inference | 73.02 | 93.60 | 74.09 |
| Blur weights and regions | 0.13 | 0.16 | 1.45 |
| Blur | 0.87 | 1.01 | 6.20 |
| JPEG re-encode | 2.28 | 2.68 | — |
| Downsample to 160x120 | — | — | 1.32 |
| CRC32 of the sent frame | 0.07 | 0.09 | 0.68 |
| **Frame period** | **80.1** | **102.6** | **95.8** |
| **Frame rate** | **12.5 fps** | **9.75 fps** | **10.4 fps** |
| Frame sent to the viewer | 320x240 JPEG | 320x240 JPEG | 160x120 RGB565 |

The camera's SPI transfer (9.5 ms per frame at 250 MHz) runs by DMA while the CPU works, so it is not a stage. The
camera is never waited for: the pipeline is slower than the camera.

Latency from capture to the computer, JPEG-domain build at 250 MHz, averaged over two 60 s runs (the web page shows it
as "Capture to host"):

| Part | ms |
|---|---|
| Camera frame age: capture complete to the pipeline taking the frame | 26.7 (16 to 41) |
| Pipeline: decode to re-encode | 81.1 |
| USB send | 5.7 |
| **Capture to host** | **113.5** |

The firmware times each camera capture so that its frame has been read shortly before the pipeline asks for it
(`NSX_FB_CAMERA_JIT_TRIGGER`). At start-up it measures the camera's frame period (17.1 ms) and when a capture has to
start from 16 test captures, which adds 0.5 to 0.8 s to initialization. If that measurement fails, or frames keep
arriving late (for example when the camera lowers its frame rate in low light), the firmware captures continuously
instead and always uses the newest frame: frame age 37.0 ms (16 to 61), capture to host 124.3 ms, measured the same
way.

Inference includes the per-layer callback that services the camera and the USB transfer between layers (0.9 ms per
frame at 250 MHz).

## Models

| | JPEG-domain model | Pixel model |
|---|---|---|
| File | `module/model/face_blur_dct_int8.tflite` | `module/model/face_blur_soft256_v2_int8.tflite` |
| File size | 245,368 bytes | 333,952 bytes |
| Compute | 36.2 M multiply-accumulates (25 layers) | 38.0 M multiply-accumulates (28 layers; the first runs in the firmware, fused with reading the frame) |
| Input | DCT coefficients: 64 luma coefficients and the chroma DC terms of each 8x8 block, 40x30 blocks padded to 40x32 | 256x256 RGB |
| Output | One blur weight per 8x8 block (40x30) | 128x128 blur weights |

`tools/profile.py` also prints the time and cycles per multiply-accumulate of every layer.

## Accuracy

WIDER FACE validation images scaled to 320x240. Each face is scored by its coverage: the mean blur weight over the
face's pixels, taken from a face-parsing mask (a per-pixel face outline). "Whole face" means coverage of at least 0.98, "at least half" at least 0.5. Faces are 24 px
or larger (longer side, in the 320x240 frame) unless the row says otherwise.

| Metric | JPEG-domain model, threshold 0.20 (default) | Pixel model, threshold 0.35 (default) |
|---|---|---|
| Whole face blurred | 72.3 % | 78.5 % |
| At least half of the face blurred | 93.1 % | 93.9 % |
| Whole face blurred, faces of 38 px and larger | 83.6 % | 83.6 % |
| At least half of the face blurred, faces of 10 to 23 px | 79.3 % | 87.0 % |
| Share of the frame blurred (mean blur weight) | 9.1 % | 8.9 % |
| COCO validation images, whole face blurred | 87.3 % | 88.1 % |

These are measured on the INT8 models with LiteRT on a computer. The firmware's compiled models give bit-identical
outputs to LiteRT's reference kernels: a build with `NSX_FB_SELFTEST=ON` runs each model on a fixed input at
start-up and compares the output's CRC32 with LiteRT's (`module/aot/selftest_expected.h`). Both models pass on the
Apollo330P EVB.

The face-parsing masks come from a CelebAMask-HQ-trained model; see the licence note in the
[README](../README.md#licences).

## Power

Not yet measured for this firmware. To measure it, build with `NSX_FB_POWER_BENCH=ON` (optionally `NSX_FB_BENCH_IMAGE`)
and use `tools/power_capture.py` with a Joulescope; the firmware drives the pipeline stage onto GPIO 0 and 1.
