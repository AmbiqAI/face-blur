"""Checks the v2 stem split (tools/split_v2_stem.py) against LiteRT's reference kernels:
- the committed body model and stem table are what the script makes from the committed full model;
- the body, fed the full model's stem output (tests/fixtures/v2_stem_expected.bin), gives the full model's output;
- a corrupt or non-matching model is refused.

  tools/.venv-aot/bin/python tests/check_v2_split.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/split_v2_stem.py"
FULL = ROOT / "module/model/face_blur_soft256_v2_int8.tflite"
BODY = ROOT / "module/model/face_blur_v2_body_int8.tflite"
STEM = ROOT / "module/aot/face_blur_v2_stem.h"
FIXTURE = ROOT / "tests/fixtures/v2_stem_expected.bin"
STEM_BYTES = 32 * 32 * 32
OUT_BYTES = 128 * 128

failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print(f"FAIL: {what}", file=sys.stderr)


def split(model, out_dir):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), str(model), str(out_dir)], capture_output=True,
                          text=True)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    r = split(FULL, tmp / "ok")
    check(r.returncode == 0, f"split failed: {r.stderr.strip()}")
    if r.returncode == 0:
        check((tmp / "ok" / BODY.name).read_bytes() == BODY.read_bytes(), f"{BODY.name} is stale")
        check((tmp / "ok" / STEM.name).read_bytes() == STEM.read_bytes(), f"{STEM.name} is stale")

    # Refusals: not a flatbuffer, truncated, and a model whose first op is not the stem (the body itself).
    (tmp / "junk.tflite").write_bytes(b"\0" * 64)
    (tmp / "short.tflite").write_bytes(FULL.read_bytes()[: len(FULL.read_bytes()) // 2])
    for bad in (tmp / "junk.tflite", BODY):
        r = split(bad, tmp / "bad")
        check(r.returncode != 0 and "split_v2_stem:" in r.stderr, f"{bad.name} was not refused cleanly: {r.stderr}")
    r = split(tmp / "short.tflite", tmp / "bad")
    check(r.returncode != 0, "a truncated model was accepted")
    check(not (tmp / "bad").exists() or not any((tmp / "bad").iterdir()), "a refused split wrote output")

body = Interpreter(model_path=str(BODY), experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
body.allocate_tensors()
inp = body.get_input_details()[0]
out = body.get_output_details()[0]
check(tuple(inp["shape"]) == (1, 32, 32, 32), f"body input shape {inp['shape']}")
fixture = np.frombuffer(FIXTURE.read_bytes(), dtype=np.int8)
check(fixture.size == 2 * (STEM_BYTES + OUT_BYTES), "fixture size")
for kind in range(2):
    base = kind * (STEM_BYTES + OUT_BYTES)
    stem = fixture[base:base + STEM_BYTES].reshape(1, 32, 32, 32)
    want = fixture[base + STEM_BYTES:base + STEM_BYTES + OUT_BYTES].reshape(1, 128, 128, 1)
    body.set_tensor(inp["index"], stem)
    body.invoke()
    got = body.get_tensor(out["index"])
    check(np.array_equal(got, want), f"pattern {kind}: body output differs from the full model in "
                                     f"{int(np.count_nonzero(got != want))} values")

if failures:
    sys.exit(f"check_v2_split: {len(failures)} failures")
print("check_v2_split: ok")
