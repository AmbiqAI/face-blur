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

# The DTCM weight pool at the 330P size (benefit rule needs > 16 KB) and disabled.
for POOL in 110592 0; do
  c++ -std=c++17 -O1 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -DNSX_FB_WEIGHT_POOL_BYTES=${POOL}u \
    -I"$SRC" "$SRC/weight_pool.cc" tests/weight_pool_test.cc -o "$OUT/weight_pool_test_$POOL"
  "$OUT/weight_pool_test_$POOL"
done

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

node --test tests/web_parser.test.mjs
"$ROOT/tools/.venv/bin/python" -m pytest -q tests/test_view.py tests/test_jpegdct.py tests/test_power_capture.py
