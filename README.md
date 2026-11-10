# nsx-face-blur

Standalone on-device face blurring for Ambiq boards, as one NSX module plus a small app and viewer. It has no model
selector or web page: the app boots straight into capture, segmentation and blur, and only sanitized frames leave it.

Model: `face_blur_seg192_int8.tflite` (97 KB, 6.2 M MACs, 192 px INT8 face segmenter). A face the model misses stays
sharp: on WIDER val it blurs at least half of 82 % of faces and all of 64 %.

| Path | What |
|---|---|
| `module/` | `nsx-face-blur`: public API in `includes-api/nsx_face_blur.h`, target `nsx::face_blur` |
| `app/` | Boots the pipeline and streams frames over USB |
| `web/`, `tools/serve.py` | WebUSB viewer page |
| `tools/view.py` | Headless USB check |
| `tests/run.sh` | Host tests |

## Boards

| Board | Core | USB output | Camera IOM | Status |
|---|---|---|---|---|
| `apollo330mP_evb` | M55 Helium | Full speed, 160x120 | 0 | Tested on hardware |
| `apollo510_evb`, `apollo510b_evb` | M55 Helium | High speed, 320x240 | 5 | Builds |
| `apollo510dL_evb` | M55 Helium | Full speed, 160x120 | 0 | Builds |
| `apollo4p_evb` | M4 + DSP | High speed, 320x240 | 0 | Builds, not run |

Add a board in the table at the top of `module/CMakeLists.txt`. Apollo2/3 lack USB and enough SRAM; Apollo4 Lite and
Apollo5B have no `nsx-usb` support.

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
    /* frame.pixels: 320x240 RGB565, already blurred */
    nsx_face_blur_release(&frame);
}
```
