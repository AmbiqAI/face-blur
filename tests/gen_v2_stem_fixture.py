"""Write tests/fixtures/v2_stem_expected.bin: the LiteRT reference (BUILTIN_REF kernels) of face_blur_soft256_v2 on
the synthetic inputs that tests/v2_stem_test.cc builds, for each input the stem output (operator 0, 32x32x32 int8)
followed by the model output (128x128 int8).

  tools/.venv-aot/bin/python tests/gen_v2_stem_fixture.py
"""
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "module/model/face_blur_soft256_v2_int8.tflite"
OUT = ROOT / "tests/fixtures/v2_stem_expected.bin"
H = W = 256
C = 3


def pattern(kind):
    """Same values as make_input() in v2_stem_test.cc."""
    if kind == 0:
        state = 12345
        values = np.empty(H * W * C, dtype=np.int8)
        for i in range(values.size):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            values[i] = np.int8(np.uint8(state >> 24).view(np.int8))
        return values.reshape(1, H, W, C)
    y, x, c = np.meshgrid(np.arange(H), np.arange(W), np.arange(C), indexing="ij")
    # A bright disc on a ramp: smooth regions and one strong edge.
    disc = ((y - 120) ** 2 + (x - 136) ** 2) < 70 ** 2
    v = np.where(disc, 200 - 20 * c, (x + y) // 2 + 30 * c) % 256
    return (v - 128).astype(np.int8).reshape(1, H, W, C)


def main():
    it = Interpreter(model_path=str(MODEL), experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
                     experimental_preserve_all_tensors=True)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    out = it.get_output_details()[0]["index"]
    model = schema.ModelT.InitFromPackedBuf(MODEL.read_bytes(), 0)
    stem = int(model.subgraphs[0].operators[0].outputs[0])
    assert tuple(it.get_tensor_details()[stem]["shape"]) == (1, 32, 32, 32)
    data = b""
    for kind in (0, 1):
        it.set_tensor(inp, pattern(kind))
        it.invoke()
        s = it.get_tensor(stem)
        o = it.get_tensor(out)
        print(f"pattern {kind}: stem {s.min()}..{s.max()}, output {o.min()}..{o.max()} "
              f"({len(np.unique(o))} distinct)")
        data += s.tobytes() + o.tobytes()
    OUT.write_bytes(data)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
