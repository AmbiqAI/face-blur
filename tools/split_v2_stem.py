"""Split the stem off face_blur_soft256_v2 so the firmware can run it fused with the camera frame.

The first operator of the model (CONV_2D 256x256x3 -> 32x32x32, 8x8 kernel, stride 8, VALID, RELU6) is removed:
  <out_dir>/face_blur_v2_body_int8.tflite  the rest of the graph; its input is the stem's output tensor, with that
                                           tensor's quantization
  <out_dir>/face_blur_v2_stem.h            the stem as a C table for nn_patchconv_s8(): OHWI int8 filter, bias with
                                           the input offset folded in, per-channel multiplier and shift as TFLite
                                           computes them, and the quantization of both ends

  python3 split_v2_stem.py module/model/face_blur_soft256_v2_int8.tflite <out_dir>

The output is a pure function of the input model (tools/gen_aot.sh runs this and checks both files).
"""
import math
import sys
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema

BODY_NAME = "face_blur_v2_body_int8.tflite"
STEM_NAME = "face_blur_v2_stem.h"
PREFIX = "fbv2_stem"
EXPECT = {"in": (1, 256, 256, 3), "filter": (32, 8, 8, 3), "out": (1, 32, 32, 32)}


def fail(msg):
    raise ValueError(msg)


def tensor_quant(t):
    q = t.quantization
    if q is None or q.scale is None or q.zeroPoint is None:
        fail(f"tensor {t.name!r} is not quantized")
    return [float(np.float32(s)) for s in q.scale], [int(z) for z in q.zeroPoint]


def quantize_multiplier(m):
    """tflite::QuantizeMultiplier (quantization_util.cc): Q31 multiplier and left shift."""
    if m == 0.0:
        return 0, 0
    q, shift = math.frexp(m)
    q_fixed = math.floor(q * (1 << 31) + 0.5)  # TfLiteRound: half away from zero (q > 0 here)
    if q_fixed > (1 << 31):
        fail("multiplier rounding overflow")
    if q_fixed == (1 << 31):
        q_fixed //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    if q_fixed > 0x7FFFFFFF:
        fail("multiplier out of int32")
    return q_fixed, shift


def buffer_array(model, tensor, dtype):
    data = model.buffers[tensor.buffer].data
    if data is None:
        fail(f"tensor {tensor.name!r} has no constant data")
    arr = np.frombuffer(bytes(bytearray(data)), dtype=dtype)
    if arr.size != int(np.prod(tensor.shape)):
        fail(f"tensor {tensor.name!r}: {arr.size} values for shape {list(tensor.shape)}")
    return arr.reshape(tuple(int(d) for d in tensor.shape))


def stem_of(model):
    if len(model.subgraphs) != 1:
        fail("expected one subgraph")
    sg = model.subgraphs[0]
    if len(sg.inputs) != 1 or not sg.operators:
        fail("expected one model input")
    op = sg.operators[0]
    code = model.operatorCodes[op.opcodeIndex]
    builtin = max(code.builtinCode, code.deprecatedBuiltinCode)
    if builtin != schema.BuiltinOperator.CONV_2D or len(op.inputs) != 3 or len(op.outputs) != 1:
        fail("first operator is not a CONV_2D with bias")
    x, w, b = (int(i) for i in op.inputs)
    y = int(op.outputs[0])
    if x != int(sg.inputs[0]):
        fail("first operator does not read the model input")
    for i, other in enumerate(sg.operators):
        if i != 0 and (x in other.inputs or w in other.inputs or b in other.inputs):
            fail("the model input or the stem weights feed another operator")
    if x in sg.outputs or y in sg.outputs:
        fail("the stem tensors must not be model outputs")
    o = op.builtinOptions
    if (o.padding != schema.Padding.VALID or o.strideH != 8 or o.strideW != 8 or o.dilationHFactor != 1 or
            o.dilationWFactor != 1 or o.fusedActivationFunction != schema.ActivationFunctionType.RELU6):
        fail("stem is not an 8x8 stride-8 VALID RELU6 convolution")
    tx, tw, tb, ty = (sg.tensors[i] for i in (x, w, b, y))
    for name, t in (("in", tx), ("filter", tw), ("out", ty)):
        if tuple(int(d) for d in t.shape) != EXPECT[name]:
            fail(f"stem {name} shape {list(t.shape)}, expected {list(EXPECT[name])}")
    if (tx.type, tw.type, tb.type, ty.type) != (schema.TensorType.INT8,) * 2 + (schema.TensorType.INT32,
                                                                                 schema.TensorType.INT8):
        fail("stem is not int8 with an int32 bias")
    return sg, (x, w, b, y), (tx, tw, tb, ty)


def stem_table(model, tensors):
    tx, tw, tb, ty = tensors
    (in_scale,), (in_zp,) = tensor_quant(tx)
    w_scales, w_zps = tensor_quant(tw)
    (out_scale,), (out_zp,) = tensor_quant(ty)
    oc = EXPECT["filter"][0]
    if len(w_scales) != oc or any(z != 0 for z in w_zps) or tw.quantization.quantizedDimension != 0:
        fail("filter is not symmetric per output channel")
    filt = buffer_array(model, tw, np.int8)
    bias = buffer_array(model, tb, np.int32).astype(np.int64)
    folded = bias - in_zp * filt.reshape(oc, -1).astype(np.int64).sum(axis=1)
    if folded.min() < -(1 << 31) or folded.max() >= (1 << 31):
        fail("folded bias out of int32")
    mult, shift = [], []
    for s in w_scales:
        # PopulateConvolutionQuantizationParams: float scales widened to double.
        m, sh = quantize_multiplier(in_scale * s / out_scale)
        mult.append(m)
        shift.append(sh)

    def quantize(f):
        return out_zp + int(math.floor(float(np.float32(f) / np.float32(out_scale)) + 0.5))

    act_min = max(-128, quantize(0.0))
    act_max = min(127, quantize(6.0))
    return {
        "in_scale": in_scale, "in_zp": in_zp, "out_scale": out_scale, "out_zp": out_zp,
        "act_min": act_min, "act_max": act_max,
        "filter": filt.reshape(-1).tolist(), "bias": folded.tolist(), "mult": mult, "shift": shift,
    }


def body_model(model, sg, ids):
    x, w, b, y = ids
    del sg.operators[0]
    keep = sorted({int(i) for op in sg.operators for i in list(op.inputs) + list(op.outputs) if i >= 0} |
                  {int(i) for i in sg.outputs} | {y})
    if any(i in keep for i in (x, w, b)):
        fail("stem tensors still referenced after removing the stem")
    tmap = {old: new for new, old in enumerate(keep)}
    sg.tensors = [sg.tensors[i] for i in keep]
    for op in sg.operators:
        op.inputs = [tmap[int(i)] if i >= 0 else int(i) for i in op.inputs]
        op.outputs = [tmap[int(i)] for i in op.outputs]
        if op.intermediates is not None and len(op.intermediates):
            fail("operators with intermediates are not handled")
    sg.inputs = [tmap[y]]
    sg.outputs = [tmap[int(i)] for i in sg.outputs]
    for sd in model.signatureDefs or []:
        if len(sd.inputs) != 1 or int(sd.inputs[0].tensorIndex) != x:
            fail("signature input is not the stem input")
        sd.inputs[0].tensorIndex = tmap[y]
        sd.inputs[0].name = b"stem_output"
        for t in sd.outputs:
            t.tensorIndex = tmap[int(t.tensorIndex)]
    # Buffer 0 is the empty sentinel every tensor without data points at.
    used = sorted({0} | {t.buffer for t in sg.tensors} | {md.buffer for md in model.metadata or []})
    bmap = {old: new for new, old in enumerate(used)}
    model.buffers = [model.buffers[i] for i in used]
    for t in sg.tensors:
        t.buffer = bmap[t.buffer]
    for md in model.metadata or []:
        md.buffer = bmap[md.buffer]
    if model.metadataBuffer is not None and len(model.metadataBuffer):
        model.metadataBuffer = [bmap[int(i)] for i in model.metadataBuffer]
    builder = flatbuffers.Builder(1 << 20)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


def c_rows(values, per_row):
    rows = [", ".join(str(v) for v in values[i:i + per_row]) for i in range(0, len(values), per_row)]
    return ",\n    ".join(rows)


def c_float(v):
    return float(np.float32(v)).hex() + "f"


def header(t, source_name):
    n_in = EXPECT["in"]
    oc, kh, kw, ic = EXPECT["filter"]
    out = EXPECT["out"]
    lines = [
        f"/* Generated by tools/split_v2_stem.py from {source_name}: do not edit. */",
        "/* The stem of face_blur_soft256_v2 (operator 0, CONV_2D 8x8 stride 8 VALID RELU6) as a table for",
        " * nn_patchconv_s8(). The bias includes the input offset; multiplier and shift are as TFLite computes them.",
        " * Define FBV2_STEM_STORAGE (for example `static`) before including. */",
        "#pragma once",
        "",
        "#include <stdint.h>",
        "",
        "#ifndef FBV2_STEM_STORAGE",
        "#error define FBV2_STEM_STORAGE before including face_blur_v2_stem.h",
        "#endif",
        "",
        f"#define FBV2_STEM_IN_H {n_in[1]}",
        f"#define FBV2_STEM_IN_W {n_in[2]}",
        f"#define FBV2_STEM_IN_C {n_in[3]}",
        f"#define FBV2_STEM_KH {kh}",
        f"#define FBV2_STEM_KW {kw}",
        f"#define FBV2_STEM_OUT_H {out[1]}",
        f"#define FBV2_STEM_OUT_W {out[2]}",
        f"#define FBV2_STEM_OUT_C {oc}",
        f"#define FBV2_STEM_INPUT_SCALE {c_float(t['in_scale'])} /* {t['in_scale']:.9g} */",
        f"#define FBV2_STEM_INPUT_ZERO_POINT ({t['in_zp']})",
        f"#define FBV2_STEM_OUTPUT_SCALE {c_float(t['out_scale'])} /* {t['out_scale']:.9g} */",
        f"#define FBV2_STEM_OUTPUT_ZERO_POINT ({t['out_zp']})",
        f"#define FBV2_STEM_ACT_MIN ({t['act_min']})",
        f"#define FBV2_STEM_ACT_MAX ({t['act_max']})",
        "",
        "/* Constant table, in the order the weights CRC covers it (module/aot/blob_crc.py). */",
        f"FBV2_STEM_STORAGE int8_t {PREFIX}_filter[{len(t['filter'])}] __attribute__((aligned(16))) = {{",
        f"    {c_rows(t['filter'], kw * ic * 2)}}};",
        f"FBV2_STEM_STORAGE int32_t {PREFIX}_bias[{oc}] __attribute__((aligned(16))) = {{",
        f"    {c_rows(t['bias'], 8)}}};",
        f"FBV2_STEM_STORAGE int32_t {PREFIX}_mult[{oc}] __attribute__((aligned(16))) = {{",
        f"    {c_rows(t['mult'], 8)}}};",
        f"FBV2_STEM_STORAGE int32_t {PREFIX}_shift[{oc}] __attribute__((aligned(16))) = {{",
        f"    {c_rows(t['shift'], 16)}}};",
        "",
    ]
    return "\n".join(lines)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    buf = src.read_bytes()
    if len(buf) < 8 or buf[4:8] != b"TFL3":
        fail(f"{src} is not a TFLite flatbuffer")
    model = schema.ModelT.InitFromPackedBuf(buf, 0)
    sg, ids, tensors = stem_of(model)
    table = stem_table(model, tensors)
    body = body_model(model, sg, ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / BODY_NAME).write_bytes(body)
    (out_dir / STEM_NAME).write_text(header(table, src.name), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"split_v2_stem: {error}")
