# Building from source

The web page flashes a firmware image that the repository's GitHub Actions workflow builds. Build it yourself to
change the firmware, to target another board, or to flash with J-Link Commander.

These steps are tested on macOS, and the GitHub Actions workflow runs them on Ubuntu 24.04. They are not tested on
Windows.

## Tools

| Tool | Version | Used for |
|---|---|---|
| Arm GNU toolchain | xPack `arm-none-eabi-gcc` 15.2.1-1.1 | Compiling the firmware |
| Python | 3.10 or later (the workflow uses 3.13) | NSX, scripts, tests |
| NSX (`neuralspotx` on PyPI) | 0.7.8 | Ambiq's build tool: fetches the pinned modules and builds |
| CMake and Ninja | Installed by the `pip install` command below | Building |
| Git | Any recent version | Fetching modules |
| SEGGER J-Link Software | One that knows the device `AP330MPA-CBR` (see [Flash](#flash)) | Flashing with J-Link Commander |

Get the toolchain from the xPack release
[v15.2.1-1.1](https://github.com/xpack-dev-tools/arm-none-eabi-gcc-xpack/releases/tag/v15.2.1-1.1): download the
archive for your system, unpack it and put its `bin/` directory on your `PATH`. The workflow uses
`xpack-arm-none-eabi-gcc-15.2.1-1.1-linux-x64.tar.gz` with SHA-256
`da6a49ad4003944b823c6c93702a8787c922ab34bd7e918ec0eaf6933a9b1ff6`. Check it:

```bash
arm-none-eabi-gcc --version
```

The first line shows version `15.2.1`.

NSX fetches the firmware's other dependencies at the exact commits recorded in `app/nsx.lock`, among them
ns-cmsis-nn v7.47.2 (the neural-network kernels) and nsx-ambiq-sdk (Ambiq's HAL, board support and USB stack).

## Build

From the repository root:

```bash
python3 -m venv .venv-nsx
```

```bash
.venv-nsx/bin/pip install "neuralspotx==0.7.8" cmake ninja
```

```bash
export PATH="$PWD/.venv-nsx/bin:$PATH"
```

```bash
cd app
```

```bash
nsx sync
```

```bash
nsx build --frozen --board apollo330mP_evb --build-dir build/apollo330mP_evb
```

Run every `nsx` and `cmake` command on this page from the `app/` directory: NSX finds the face-blur module at
`../module` relative to the working directory.

- `nsx sync` fetches the pinned modules into `app/modules/`. It must leave `app/nsx.lock` unchanged; if
  `git status` shows `app/nsx.lock` modified, your checkout differs from the repository.
- `--frozen` makes the build fail rather than change a dependency.

The image is `app/build/apollo330mP_evb/nsx_face_blur_app.bin`, about 350 KB. The first build prints the firmware
version it embeds, for example:

```text
-- nsx-face-blur firmware 129b624b9c43, WebUSB landing page https://ambiqai.github.io/face-blur/
```

For another board, use its board ID (`apollo510_evb`, `apollo510b_evb` or `apollo510dL_evb`) in place of
`apollo330mP_evb` in both places.

## Build options

Options are CMake cache variables. Set one by re-running CMake on a configured build directory, then build again.
From `app/`:

```bash
cmake -B build/apollo330mP_evb -DNSX_FB_HP1=ON
```

```bash
nsx build --frozen --board apollo330mP_evb --build-dir build/apollo330mP_evb
```

An option stays set in that build directory until you change it. To keep a variant in its own directory, create the
directory with `nsx configure` first, then set the option and build:

```bash
nsx configure --frozen --board apollo330mP_evb --build-dir build/pixel
```

```bash
cmake -B build/pixel -DNSX_FB_DCT=OFF
```

```bash
nsx build --frozen --board apollo330mP_evb --build-dir build/pixel
```

That image is `app/build/pixel/nsx_face_blur_app.bin`.

| Option | Default | Effect |
|---|---|---|
| `NSX_FB_DCT` | `ON` | `ON`: JPEG-domain build (`face_blur_dct_int8.tflite`). `OFF`: pixel build (`face_blur_soft256_v2_int8.tflite`). The pixel build sends 160x120 RGB565 frames on the boards with full-speed USB (Apollo330P, Apollo510L) and 320x240 on the others. |
| `NSX_FB_HP1` | `OFF` | Apollo330P and Apollo510L only. `OFF`: the CPU runs at 250 MHz (the HP2 power mode). `ON`: 192 MHz (HP1). The Apollo510 and 510B always run at 250 MHz. |
| `NSX_FB_SELFTEST` | `OFF` | At start-up, run the model on a fixed input and compare its output CRC32 with the one LiteRT's reference kernels produce. On a mismatch, initialization fails and no frames are produced. |
| `NSX_FB_WEBUSB_URL` | `https://ambiqai.github.io/face-blur/` | The page the board advertises to Chrome when it is plugged in. `http://` or `https://`, at most 127 bytes. For a local server (`npm run dev -- --port 8010` in `web/`, or `python3 tools/serve.py` for the built page) use `http://localhost:8010/`. |
| `NSX_FB_VERSION` | `git describe --always --dirty --abbrev=12`, or `unknown` outside a git checkout | The firmware version. The board reports it as its USB serial number `FB-<version>`, and the web page compares it with the image it offers. Letters, digits, `.`, `_` and `-`, at most 28 characters. |
| `NSX_FB_CAMERA_IOM` | 0 (Apollo330P, Apollo510L), 5 (Apollo510, Apollo510B) | The IOM (SPI controller) the camera is wired to. |
| `NSX_FB_CAMERA_JIT_TRIGGER` | `ON` | `ON`: time each camera capture so its frame is ready just before the pipeline needs it (lower frame age; 0.5 to 0.8 s longer start-up). `OFF`: capture continuously and use the newest frame. See [performance.md](performance.md#frame-rate-and-latency). |
| `NSX_FB_POWER_BENCH` | `OFF` | Power measurement build: no USB or SWO output; the pipeline stage is driven onto GPIO 0 and 1. |
| `NSX_FB_BENCH_IMAGE` | empty | With `NSX_FB_POWER_BENCH=ON`: path of a JPEG file to process in a loop instead of camera frames. |

## Flash

### Apollo330P EVB

Flash with J-Link Commander (`JLinkExe`; `JLink.exe` on Windows). It needs the device name `AP330MPA-CBR`. Check that
your J-Link software knows it:

```bash
JLinkExe -device AP330MPA-CBR -if SWD -speed 4000 -autoconnect 1
```

It connects and shows a `J-Link>` prompt; type `exit`. If it reports an unknown device, your J-Link software has no
Apollo330P support yet: install Ambiq's J-Link device package for the Apollo330P / Apollo510L, which Ambiq provides
on request, and check again.

In `app/`, create the command file `flash.jlink` with these lines:

```text
r
h
loadbin build/apollo330mP_evb/nsx_face_blur_app.bin,0x00410000
verifybin build/apollo330mP_evb/nsx_face_blur_app.bin,0x00410000
r
g
exit
```

Then, from `app/`:

```bash
JLinkExe -device AP330MPA-CBR -if SWD -speed 4000 -autoconnect 1 -CommandFile flash.jlink
```

The output must contain `Verify successful`. With more than one J-Link connected, add `-USB <J-Link serial number>`.
For an image in another build directory, change the two paths in `flash.jlink`.

The board restarts and runs the new firmware. Open the web page and click Connect to view it. After Connect,
the page warns that the board runs a different version from the image it offers; flash from the page only if you want
to replace your build.

`nsx flash` is not supported on the Apollo330P EVB; use J-Link Commander as above.

### Other boards

Not tested. `nsx flash --board <board ID> --build-dir build/<board ID>` flashes with the J-Link device name in
`app/boards/<board ID>/debug.cmake`.

## Changing the code

### Tests

The tests build and run the pipeline code, the compiled models (against the LiteRT reference) and the web page's
parser on your computer. They need a C and C++ compiler (`cc`, `c++`), Node.js 22.12 or newer and `app/modules/` from
`nsx sync`. From the repository root:

```bash
python3 -m venv tools/.venv
```

```bash
tools/.venv/bin/pip install -r tools/requirements.txt pytest
```

```bash
python3 -m venv tools/.venv-aot
```

```bash
tools/.venv-aot/bin/pip install -r tools/requirements-aot.txt
```

```bash
tests/run.sh
```

### Model code

The models in `module/model/` are compiled to C with heliaAOT 1.13.0 (`helia-aot` on PyPI, pinned in
`tools/requirements-aot.txt`). The generated code is committed in `module/aot/face_blur_dct_aot/` and
`module/aot/face_blur_v2_aot/`, so building the firmware needs no model tools. After changing a model or its
`module/aot/*.yaml`, regenerate from the repository root:

```bash
tools/gen_aot.sh
```

`tools/gen_aot.sh --check` fails when the committed code differs from what the models generate; the workflow runs it.

### The lock file

`--frozen` builds check every module against the content hash recorded in `app/nsx.lock`. After changing anything
under `module/` or `app/nsx.yml`, record the new hashes from the repository root:

```bash
.venv-nsx/bin/python tools/refresh_lock.py
```

Then run `nsx sync` in `app/` again; it copies `module/` into `app/modules/nsx-face-blur/`, which is what the build
compiles. Leave `app/boards/` unchanged: those board definitions come from NSX and are checked against the lock too.
