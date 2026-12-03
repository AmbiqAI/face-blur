# face-blur

On-device face blurring for the Ambiq Apollo330P EVB. The board captures frames from an Arducam Mega camera, finds
faces with an INT8 segmentation model and blurs them before any frame leaves the chip. The blurred video streams over
USB to a web page.

**Try it:** open **https://ambiqai.github.io/face-blur/** in Chrome or Edge on a desktop computer. The page flashes
the firmware onto the EVB and shows the video. Wiring, jumpers and supported computers:
[docs/hardware-setup.md](docs/hardware-setup.md).

## What it does

The firmware is built in one of two variants. The **JPEG-domain build** is the default and the one the web page
flashes:

1. Captures a 320x240 JPEG frame from the camera.
2. Reads the JPEG's DCT coefficients (the compressed 8x8 blocks) without decoding the image to pixels, and runs the
   model on them. The model outputs a **blur weight** from 0 (keep) to 1 (blur fully) for each 8x8 block, a 40x30 grid.
3. Blurs the blocks with a non-zero weight and re-encodes only those blocks.
4. Sends the frame as a 320x240 JPEG over USB to the web page.

The **pixel build** (`NSX_FB_DCT=OFF`, see [build-from-source.md](docs/build-from-source.md#build-options)) decodes
the JPEG to 320x240 RGB565 pixels, runs a 256x256 RGB model that outputs a 128x128 blur-weight map, and mixes each
pixel between blurred and original by its weight. It is slower; see [performance.md](docs/performance.md).

Both variants fail closed: when the model or the blur fails, the firmware blurs the whole frame or drops it, and
never sends an unblurred frame.

## What it does not do

- It does not detect or track faces with boxes. It blurs connected areas of non-zero blur weight ("regions"). A face
  the model misses stays sharp; see the accuracy table below.
- It does not store or send the camera's original frames.
- It does not run on Apollo4 or earlier parts.

## Hardware

| Board | Board ID in this repository | Status |
|---|---|---|
| Apollo330P EVB | `apollo330mP_evb` | Tested on hardware; the web page flashes this board |
| Apollo510 EVB | `apollo510_evb` | Builds; not tested on hardware |
| Apollo510B EVB | `apollo510b_evb` | Builds; not tested on hardware |
| Apollo510L EVB | `apollo510dL_evb` | Builds; not tested on hardware |

Camera: Arducam Mega (OV5640 sensor, SPI). Wiring: [docs/hardware-setup.md](docs/hardware-setup.md).

## Performance

Apollo330P EVB, JPEG-domain build, camera streaming to a viewer. Measured 2026-12-01; method and per-stage numbers in
[docs/performance.md](docs/performance.md).

| CPU clock | Inference | Frame period | Frame rate |
|---|---|---|---|
| 250 MHz (default) | 73.0 ms | 80.1 ms | 12.5 fps |
| 192 MHz (`NSX_FB_HP1=ON`) | 93.6 ms | 102.6 ms | 9.75 fps |

## Accuracy

JPEG-domain build at its default blur threshold of 0.20, on WIDER FACE validation images scaled to 320x240. Each face
is scored by its **coverage**: the mean blur weight over the face's pixels, taken from a face-parsing mask (a
per-pixel face outline). "Whole face" means coverage of at least 0.98, "at least half" means at least 0.5. Faces are
24 px or larger (longer side, in the 320x240 frame) unless the row says otherwise.

| Metric | Result |
|---|---|
| Whole face blurred | 72.3 % |
| At least half of the face blurred | 93.1 % |
| Whole face blurred, faces of 38 px and larger | 83.6 % |
| At least half of the face blurred, faces of 10 to 23 px | 79.3 % |
| Share of the frame blurred (mean blur weight) | 9.1 % |
| COCO validation images, whole face blurred | 87.3 % |

Measured on the INT8 model with LiteRT (Google's TensorFlow Lite runtime) on a computer. The firmware's compiled model
gives bit-identical outputs to LiteRT's reference kernels ([docs/performance.md](docs/performance.md#accuracy)).

## Repository

| Path | Contents |
|---|---|
| `module/` | The `nsx-face-blur` module: public API `module/includes-api/nsx_face_blur.h` ([docs/api.md](docs/api.md)), models, compiled model code |
| `app/` | The firmware application: initializes the board and streams blurred frames over USB ([app/README.md](app/README.md)) |
| `web/` | The web page, a Vite + React app on the HELIA web-app template: a live video dashboard, with board setup and flashing in a dialog ([web/README.md](web/README.md)) |
| `tools/` | Build, model-generation, viewing and profiling scripts |
| `tests/` | Tests that run on a computer (`tests/run.sh`) |
| `docs/` | Hardware setup, building from source, API and performance |

The firmware is built with NSX (`neuralspotx`), Ambiq's build tool for Apollo applications. The models are compiled
to C with heliaAOT, Ambiq's ahead-of-time model compiler. To build the firmware yourself, see
[docs/build-from-source.md](docs/build-from-source.md).

## Licences

- **This repository:** licensed for use on Ambiq hardware only ([LICENSE](LICENSE)), except the directories below
  that carry their own licence.
- **Model:** the models in `module/model/` were trained on labels from a CelebAMask-HQ face-parsing model. CelebAMask-HQ
  is licensed for non-commercial research only, and the models carry the same restriction.
- **Compiled model code:** `module/aot/face_blur_dct_aot/` and `module/aot/face_blur_v2_aot/` are generated by
  heliaAOT and licensed for use on Ambiq hardware only (`LICENSE` in each directory).
- **Third-party code:** `module/third_party/arducam/` (MIT) and `module/third_party/jpegdec/` (Apache-2.0), each with
  its `LICENSE`. The web page's flasher, `web/public/vendor/helia-flash/`, is Apache-2.0 with the notices in that directory.
