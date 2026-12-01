# nsx-face-blur

Standalone on-device face blurring for Ambiq boards, as one NSX module, a small app and a WebUSB viewer page. The app
boots straight into capture, segmentation and blur (there is no model selector), and only sanitized frames leave it.

Model: `face_blur_soft256_v2_int8.tflite` (334 KB, 37.9 M MACs, 256 px INT8). It outputs a 128x128 blur weight
map: 1 on the face, fading out over a margin proportional to the face size. The firmware mixes blurred and original
pixels by that weight. It was trained on face-parsing masks from a CelebAMask-HQ model (non-commercial research licence,
so the model inherits that restriction).

WIDER val, 320x240 frames, faces >= 24 px, default threshold 0.35, scored against those face masks:

| | v1 (soft256) | v2 |
|---|---|---|
| Whole face blurred | 0.670 | 0.785 |
| At least half of the face blurred | 0.928 | 0.939 |
| Whole face blurred, faces >= 38 px | 0.721 | 0.836 |
| Hard faces (heavy blur or occlusion) | 0.778 | 0.788 |
| Tiny faces (10-24 px) | 0.766 | 0.870 |
| Blurred share of the frame | 9.2 % | 8.9 % |

Against the older landmark-hull / ellipse outlines, which include more forehead, v2 scores 0.686 whole-face (v1 0.683).
A lower `score_threshold` blurs more. A face the model misses still stays sharp. Apollo330P at 250 MHz
(`-DNSX_FB_DCT=OFF`): 76.8 ms inference, 97 ms per frame, 10 fps streaming at 160x120. Training: `face_softseg.py` in the
faceBlur training tree.

### JPEG-domain build (default on this branch, `-DNSX_FB_DCT=ON`)

The camera JPEG is never decoded to pixels. `module/src/jpeg_dct.c` entropy-decodes it to DCT coefficients,
`face_blur_dct_int8.tflite` (245 KB, 36.2 M MACs) reads the 40x30 blocks (64 luma coefficients plus chroma DC each, padded
to 40x32) and outputs one blur weight per 8x8 block. Blurred blocks lose their AC coefficients and their DC is averaged
over neighbours (wider for larger faces); only those MCUs are re-encoded, the rest is copied from the camera's scan. Frames
leave as 320x240 JPEG (about 8 KB). Failures smear the whole frame or drop it, never send it raw. `-DNSX_FB_DCT=OFF`
builds the pixel pipeline above. Training: `face_dctseg.py` in the faceBlur training tree (warm start from v2).

| WIDER val, INT8, face-parsing masks | v2 at 0.35 | DCT at 0.20 (default) |
|---|---|---|
| Blurred share of the frame | 8.9 % | 9.1 % |
| Whole face blurred | 0.785 | 0.723 |
| At least half blurred | 0.939 | 0.931 |
| Whole face, faces >= 38 px | 0.836 | 0.836 |
| Tiny faces (10-24 px) | 0.870 | 0.793 |
| COCO val whole face | 0.881 | 0.873 |

Apollo330P at 250 MHz: entropy decode and model input 4.7 ms, inference 74.5 ms, blur and re-encode 3 ms; 82 ms per
frame, 12 fps streaming at 320x240.

| Path | What |
|---|---|
| `module/` | `nsx-face-blur`: public API in `includes-api/nsx_face_blur.h`, target `nsx::face_blur` |
| `app/` | Boots the pipeline and streams frames over USB |
| `web/`, `tools/serve.py` | WebUSB viewer page |
| `tools/view.py` | Headless USB check |
| `tools/dw_check.py` | On-device check of the fast depthwise kernel against the stock one (`-DNSX_FB_DW_CHECK=ON` builds) |
| `tests/run.sh` | Host tests |

## Boards

| Board | Core | USB output | Camera IOM | Status |
|---|---|---|---|---|
| `apollo330mP_evb` | M55 Helium | Full speed, 160x120 (JPEG build: 320x240) | 0 | Tested on hardware |
| `apollo510_evb`, `apollo510b_evb` | M55 Helium | High speed, 320x240 | 5 | Builds |
| `apollo510dL_evb` | M55 Helium | Full speed, 160x120 | 0 | Builds |

Add a board in the table at the top of `module/CMakeLists.txt`. Apollo2/3 lack USB and enough SRAM; Apollo4 Lite and
Apollo5B have no `nsx-usb` support; Apollo4 Plus cannot hold the v2 model's 320 KB arena.

## Wiring (Arducam Mega)

| Signal | Apollo330P EVB | Apollo510 EVB |
|---|---|---|
| SCK | GPIO 5 | GPIO 47 |
| MOSI | GPIO 6 | GPIO 48 |
| MISO | GPIO 7 | GPIO 49 |
| CS | GPIO 17 | GPIO 60 |
| VCC / GND | `+3V3` / `GND` | `+3V3` / `GND` |

Apollo330P EVB: the target USB port only works with J10 jumpers on 1-2 and 7-8.

## Build, flash, view

```bash
cd app
nsx configure --app-dir . --board apollo330mP_evb --build-dir build/apollo330mP_evb
nsx build --app-dir . --board apollo330mP_evb --build-dir build/apollo330mP_evb
```

`nsx flash` works on boards J-Link knows. Apollo330P needs Ambiq's J-Link device patch and `-device AP330MPA-CBR`,
loading `build/apollo330mP_evb/nsx_face_blur_app.bin` at `0x00410000`.

Open the viewer in Chrome or Edge, click Connect and pick "NSX Face Blur":

```bash
python3 tools/serve.py
```

The page is at http://localhost:8010/. Only one program can hold the board's USB interface at a time.

For a headless check without a browser, `tools/view.py --no-window --seconds 10 --save out.png` (install
`tools/requirements.txt` into a venv first).

## Using the module

```c
nsx_fb_config_t config;
nsx_face_blur_default_config(&config);
if (nsx_face_blur_init(&config) != NSX_FB_OK) { /* no frames */ }
nsx_face_blur_camera_start();

nsx_fb_frame_t frame;
if (nsx_face_blur_next(&frame) == NSX_FB_OK) {
    /* frame.pixels: 320x240 RGB565, already blurred; JPEG builds: frame.jpeg / frame.jpeg_bytes */
    nsx_face_blur_release(&frame);
}
```
