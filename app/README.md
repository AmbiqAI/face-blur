# face-blur firmware application

`app/` is the NSX application the web page flashes. It initializes the board, runs the face-blur pipeline from
`../module` and streams the blurred frames over USB. Building and flashing: [../docs/build-from-source.md](../docs/build-from-source.md).

## What it does at start-up

1. Sets the CPU clock to 250 MHz, or to 192 MHz on the Apollo330P and Apollo510L with `NSX_FB_HP1=ON`.
2. Starts USB as device `CAFE:4013` ("NSX Face Blur") with serial number `FB-<firmware version>` and a WebUSB
   landing page (`NSX_FB_WEBUSB_URL`).
3. Loads the model and checks the CRC32 of its weights. On failure no frames are produced: the app only sends a
   status message once a second with the "model failed" flag set.
4. Starts the camera. On failure it retries every 10 s and sends a "camera down" status once a second.
5. Loops: captures a frame, blurs it, and sends it if a viewer is connected. Without a viewer, frames are blurred
   and discarded.

## SWO output

Every 5 s the app prints one line on the SWO debug output, which SEGGER's J-Link SWO Viewer shows through the
J-Link USB port:

```text
fps <fps> frames <n> dropped <n> fallback <n> infer_err <n> cam_err <n> arena <bytes> bus <Hz> sent <n> aborted <n>
```

| Field | Meaning |
|---|---|
| `fps` | Frames blurred per second |
| `frames` | Frames blurred since start-up |
| `dropped` | Frames not delivered: they could not be blurred, or two frames were already held (see [docs/api.md](../docs/api.md#rules-for-callers)) |
| `fallback` | Frames sent fully blurred because the model or the blur failed |
| `infer_err` | Model run failures |
| `cam_err` | Camera capture failures |
| `arena` | Bytes of model working memory in use |
| `bus` | Camera SPI clock, Hz |
| `sent`, `aborted` | Frames sent to the viewer, and transfers abandoned (USB write failure, or no progress for 250 ms) |

## USB stream

The board sends on a vendor bulk IN endpoint. Each message is an 80-byte little-endian header followed by
`payload_bytes` of payload. The web page parses it in `web/src/device/protocol.ts`; `tools/view.py` does the same from Python.

| Offset | Field | Type | Meaning |
|---|---|---|---|
| 0 | `magic` | u32 | `0x33564246` ("FBV3") |
| 4 | `width`, `height` | u16, u16 | Frame size; 0 for a status message |
| 8 | `sequence` | u32 | Message counter |
| 12 | `payload_bytes` | u32 | Payload length; 0 for a status message |
| 16 | `payload_crc32` | u32 | CRC32 of the payload |
| 20 | `fps_x100` | u16 | Frame rate x 100 |
| 22 | `regions` | u8 | Blurred regions in the frame |
| 23 | `flags` | u8 | `0x01` whole frame blurred (fallback), `0x02` payload is JPEG, `0x40` camera down, `0x80` model failed |
| 24 | timings | 14 x u32 | Microseconds: capture wait, camera transfer, decode, preprocess, inference, postprocess, blur, pipeline, downsample, CRC, previous USB send, frame period, encode, frame age |

The payload is a baseline JPEG when flag `0x02` is set (the default JPEG-domain build), otherwise RGB565
little-endian pixels.

## Layout

| Path | Contents |
|---|---|
| `src/main.c` | The application |
| `nsx.yml` | Boards and modules |
| `nsx.lock` | Exact module commits and content hashes; `nsx sync` fetches them, `--frozen` builds check them |
| `boards/` | NSX board definitions, as vendored by nsx; `nsx.lock` records their hashes, so leave them unchanged |
| `cmake/nsx/`, `modules/` | Filled in by `nsx sync`; not committed |
