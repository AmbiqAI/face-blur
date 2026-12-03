#!/usr/bin/env bash
# Host tests: pipeline kernels, the public API's fail-closed behaviour, and the viewer parser.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/module/src"
OUT="$ROOT/tests/.build"
mkdir -p "$OUT"
cd "$ROOT"

cc -std=c11 -Wall -Wextra -Werror -I"$SRC" "$SRC/jpeg_scan.c" tests/jpeg_scan_test.c -o "$OUT/jpeg_scan_test"
"$OUT/jpeg_scan_test"
cc -std=c11 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -I"$SRC" "$SRC/camera_jit.c" \
  tests/camera_jit_test.c -o "$OUT/camera_jit_test"
"$OUT/camera_jit_test"
cc -std=c11 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -I"$SRC" "$SRC/crc32.c" \
  tests/crc32_test.c -o "$OUT/crc32_test"
"$OUT/crc32_test"
cc -std=c11 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -I"$SRC" "$SRC/face_blur.c" \
  "$SRC/face_seg.c" "$SRC/frame_resample.c" tests/face_pipeline_test.c -lm -o "$OUT/face_pipeline_test"
"$OUT/face_pipeline_test" tests/fixtures/face_golden.bin

cc -std=c11 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -I"$SRC" "$SRC/face_blur.c" \
  "$SRC/face_seg.c" tests/soft_blend_test.c -lm -o "$OUT/soft_blend_test"
"$OUT/soft_blend_test"

cc -std=c11 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -I"$SRC" \
  "$SRC/frame_resample.c" tests/frame_patch_test.c -o "$OUT/frame_patch_test"
"$OUT/frame_patch_test"

CRC=$(python3 -c "import zlib; print('0x%08Xu' % zlib.crc32(bytes(range(1, 17))))")
for f in crc32.c face_blur.c face_seg.c frame_resample.c; do
  cc -c -std=c11 -O1 -fsanitize=undefined -I"$SRC" "$SRC/$f" -o "$OUT/${f%.c}.o"
done
# An isolated copy, so the sources' quoted includes find the stubbed model_runner.h.
UNIT="$OUT/unit"
rm -rf "$UNIT"
mkdir -p "$UNIT"
cp "$SRC"/*.h "$SRC/nsx_face_blur.cc" "$SRC/face_mode.cc" "$UNIT/"
rm "$UNIT/model_runner.h" "$UNIT/fast_conv.h"
c++ -std=c++17 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
  -DNSX_FB_FAULT_INJECT=1 -DNSX_FB_MODEL_SIZE=16u "-DNSX_FB_MODEL_CRC32=$CRC" -DNSXV_CPU_MHZ=250 \
  -Itests/stubs -I"$UNIT" -Imodule/includes-api \
  "$UNIT/nsx_face_blur.cc" "$UNIT/face_mode.cc" tests/face_blur_api_test.cc \
  "$OUT/crc32.o" "$OUT/face_blur.o" "$OUT/face_seg.o" "$OUT/frame_resample.o" -lm -o "$OUT/face_blur_api_test"
"$OUT/face_blur_api_test"

c++ -std=c++17 -O1 -Wall -Wextra -Werror -Wno-unused-function -fsanitize=undefined -fno-sanitize-recover=all -DEXPECT_MODEL_CRC_FAILURE \
  -DNSX_FB_FAULT_INJECT=1 -DNSX_FB_MODEL_SIZE=16u -DNSX_FB_MODEL_CRC32=0xDEADBEEFu -DNSXV_CPU_MHZ=250 \
  -Itests/stubs -I"$UNIT" -Imodule/includes-api \
  "$UNIT/nsx_face_blur.cc" "$UNIT/face_mode.cc" tests/face_blur_api_test.cc \
  "$OUT/crc32.o" "$OUT/face_blur.o" "$OUT/face_seg.o" "$OUT/frame_resample.o" -lm -o "$OUT/face_blur_crc_test"
c++ -std=c++17 -O1 -Wall -Wextra -Werror -Wno-unused-function -fsanitize=undefined -fno-sanitize-recover=all \
  -DSOFT_MODEL_TESTS -DNSX_FB_FAULT_INJECT=1 -DNSX_FB_MODEL_SIZE=16u "-DNSX_FB_MODEL_CRC32=$CRC" -DNSXV_CPU_MHZ=250 \
  -Itests/stubs -I"$UNIT" -Imodule/includes-api \
  "$UNIT/nsx_face_blur.cc" "$UNIT/face_mode.cc" tests/face_blur_api_test.cc \
  "$OUT/crc32.o" "$OUT/face_blur.o" "$OUT/face_seg.o" "$OUT/frame_resample.o" -lm -o "$OUT/face_blur_soft_test"
c++ -std=c++17 -O1 -Wall -Wextra -Werror -Wno-unused-function -fsanitize=undefined -fno-sanitize-recover=all \
  -DSOFT_MODEL_TESTS -DSOFT_DIV=2 -DNSX_FB_FAULT_INJECT=1 -DNSX_FB_MODEL_SIZE=16u "-DNSX_FB_MODEL_CRC32=$CRC" -DNSXV_CPU_MHZ=250 \
  -Itests/stubs -I"$UNIT" -Imodule/includes-api \
  "$UNIT/nsx_face_blur.cc" "$UNIT/face_mode.cc" tests/face_blur_api_test.cc \
  "$OUT/crc32.o" "$OUT/face_blur.o" "$OUT/face_seg.o" "$OUT/frame_resample.o" -lm -o "$OUT/face_blur_soft2_test"
"$OUT/face_blur_soft_test"
"$OUT/face_blur_crc_test"

cc -std=c11 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -I"$SRC" "$SRC/jpeg_dct.c" \
  tests/jpeg_dct_test.c -o "$OUT/jpeg_dct_test"
"$OUT/jpeg_dct_test" tests/fixtures/camera/*.jpg

# dct_mode against the stub runner, in its own copy so the quoted includes find the stub model_runner.h.
DCTU="$OUT/dctunit"
rm -rf "$DCTU"
mkdir -p "$DCTU"
cp "$SRC"/*.h "$SRC/dct_mode.cc" "$DCTU/"
rm "$DCTU/model_runner.h" "$DCTU/fast_conv.h"
cc -c -std=c11 -O1 -Wall -Wextra -Werror -fsanitize=undefined -I"$SRC" "$SRC/jpeg_dct.c" -o "$OUT/jpeg_dct.o"
c++ -std=c++17 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
  -DNSX_FB_FAULT_INJECT=1 -DNSXV_CPU_MHZ=250 -Itests/stubs -I"$DCTU" \
  "$DCTU/dct_mode.cc" tests/dct_mode_test.cc "$OUT/jpeg_dct.o" "$OUT/face_seg.o" -lm -o "$OUT/dct_mode_test"
"$OUT/dct_mode_test" tests/fixtures/camera/ov5640_0.jpg tests/fixtures/camera/ov5640_1.jpg

# The pixel model's stem as the firmware runs it (scalar kernel, real generated context and constants) against
# LiteRT on the full model, and the split body against the full model.
NCN="${NCN:-$ROOT/app/modules/ns-cmsis-nn}"
AOT_PY="${AOT_PY:-$ROOT/tools/.venv-aot/bin/python}"
if [[ ! -f "$NCN/Include/arm_nnfunctions.h" ]]; then
  echo "ns-cmsis-nn not found at $NCN: run nsx sync in app/ (or set NCN)" >&2
  exit 1
fi
if [[ ! -x "$AOT_PY" ]]; then
  echo "$AOT_PY not found: create tools/.venv-aot (see tools/gen_aot.sh) or set AOT_PY" >&2
  exit 1
fi
V2="$ROOT/module/aot/face_blur_v2_aot"
read -r V2_SIZE V2_CRC < <(python3 -I module/aot/blob_crc.py "$V2" fbv2 module/aot/face_blur_v2_stem.h)
mkdir -p "$OUT/v2"
for f in "$V2"/src/fbv2_{context,tensors,constants}.c tests/stubs/fbv2/fbv2_model_standin.c; do
  cc -c -std=c11 -O1 -Wall -Werror -fsanitize=undefined -fno-sanitize-recover=all -DHELIA_AOT_SKIP_TARGET_CHECK \
    -I"$V2/includes-api" -I"$NCN/Include" "$f" -o "$OUT/v2/$(basename "$f" .c).o"
done
cc -c -std=c11 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -I"$SRC" "$SRC/nn_patchconv.c" \
  -o "$OUT/nn_patchconv.o"
for SELFTEST in 0 1; do
  c++ -std=c++17 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -DNSX_FB_DCT=0 \
    -DNSX_FB_SELFTEST=$SELFTEST -DHELIA_AOT_SKIP_TARGET_CHECK "-DNSX_FB_MODEL_SIZE=${V2_SIZE}u" \
    "-DNSX_FB_MODEL_CRC32=${V2_CRC}u" -I"$SRC" -Imodule/aot -Imodule/includes-api -I"$V2/includes-api" -I"$NCN/Include" \
    "$SRC/aot_runner.cc" tests/v2_stem_test.cc "$OUT/nn_patchconv.o" "$OUT/crc32.o" "$OUT"/v2/*.o -lm \
    -o "$OUT/v2_stem_test_$SELFTEST"
  "$OUT/v2_stem_test_$SELFTEST" tests/fixtures/v2_stem_expected.bin
done
"$AOT_PY" -I tests/check_v2_split.py

# The web page's device, firmware and flasher tests; Node strips the TypeScript types, so no npm install is needed.
node --experimental-strip-types --disable-warning=ExperimentalWarning --test "web/tests/unit/*.test.ts"
"$ROOT/tools/.venv/bin/python" -m pytest -q tests/test_view.py tests/test_jpegdct.py tests/test_stage_firmware.py tests/test_power_capture.py
