#!/usr/bin/env bash
# Regenerate the committed heliaAOT modules in module/aot/ from module/model/*.tflite. The pixel model's stem runs
# in the firmware (fused with the camera frame), so tools/split_v2_stem.py first splits it into
# module/model/face_blur_v2_body_int8.tflite (converted here) and the table module/aot/face_blur_v2_stem.h.
# tools/selftest_ref.py writes module/aot/selftest_expected.h (LiteRT's output CRCs for the NSX_FB_SELFTEST check).
#
#   tools/gen_aot.sh           regenerate in place
#   tools/gen_aot.sh --check   regenerate into a temporary directory and fail if it differs from what is committed
#
# Needs helia-aot 1.13.0 (python3 -m venv tools/.venv-aot && tools/.venv-aot/bin/pip install -r tools/requirements-aot.txt),
# or HELIA_AOT pointing at that executable.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
AOT_DIR="$ROOT/module/aot"
HELIA_AOT=${HELIA_AOT:-$ROOT/tools/.venv-aot/bin/helia-aot}
PYTHON=${PYTHON:-$(dirname "$HELIA_AOT")/python}
V2_SOURCE="$ROOT/module/model/face_blur_soft256_v2_int8.tflite"
V2_BODY=face_blur_v2_body_int8.tflite
V2_STEM=face_blur_v2_stem.h
WANT_VERSION=1.13.0
# Fixed date stamped into the generated headers, so regeneration is byte-for-byte reproducible.
export SOURCE_DATE_EPOCH=1764547200
MODELS=(face_blur_dct face_blur_v2)

check=0
case "${1:-}" in
  "") ;;
  --check) check=1 ;;
  *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac

if [[ ! -x "$HELIA_AOT" ]]; then
  echo "helia-aot not found at $HELIA_AOT (see the header of $0)" >&2
  exit 1
fi
version=$("$HELIA_AOT" version 2>/dev/null | sed -n "s/.*version: *\([0-9.]*\).*/\1/p" | head -1)
if [[ "$version" != "$WANT_VERSION" ]]; then
  echo "helia-aot $WANT_VERSION required, found '$version'" >&2
  exit 1
fi

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
"$PYTHON" -I "$ROOT/tools/split_v2_stem.py" "$V2_SOURCE" "$out/split" || { echo "splitting the v2 stem failed" >&2; exit 1; }
"$PYTHON" -I "$ROOT/tools/selftest_ref.py" "$out/split" || { echo "the self-test reference failed" >&2; exit 1; }
for m in "${MODELS[@]}"; do
  # The YAML paths are relative to module/aot/; the v2 body comes from this run's split.
  model=()
  [[ "$m" == face_blur_v2 ]] && model=(--model.path "$out/split/$V2_BODY")
  (cd "$AOT_DIR" && "$HELIA_AOT" convert --path "$m.yaml" ${model[@]+"${model[@]}"} --module.path "$out" \
    >"$out/$m.log" 2>&1) || {
    cat "$out/$m.log" >&2
    echo "conversion of $m failed" >&2
    exit 1
  }
  [[ -f "$out/${m}_aot/CMakeLists.txt" ]] || { echo "conversion of $m produced no module" >&2; exit 1; }
  rm -f "$out/$m.log"
done

status=0
for f in "module/model/$V2_BODY:$out/split/$V2_BODY" "module/aot/$V2_STEM:$out/split/$V2_STEM" \
         "module/aot/selftest_expected.h:$out/split/selftest_expected.h"; do
  committed="$ROOT/${f%%:*}"
  if (( check )); then
    if ! cmp -s "$committed" "${f#*:}"; then
      echo "${f%%:*} is stale: run tools/gen_aot.sh" >&2
      status=1
    fi
  else
    cp "${f#*:}" "$committed"
    echo "wrote ${f%%:*}"
  fi
done
for m in "${MODELS[@]}"; do
  if (( check )); then
    if ! diff -r "$AOT_DIR/${m}_aot" "$out/${m}_aot" >/dev/null; then
      echo "module/aot/${m}_aot is stale: run tools/gen_aot.sh" >&2
      diff -r "$AOT_DIR/${m}_aot" "$out/${m}_aot" | head -40 >&2 || true
      status=1
    fi
  else
    rm -rf "$AOT_DIR/${m}_aot"
    cp -R "$out/${m}_aot" "$AOT_DIR/${m}_aot"
    echo "wrote module/aot/${m}_aot"
  fi
done
exit $status
