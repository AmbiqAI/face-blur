#!/usr/bin/env python3
"""Per-stage and per-layer latency of the running face-blur app, read over SWD.

Reads the firmware's g_fb_profile (module) and g_app_profile (app) running sums twice, --seconds
apart, and prints the per-frame averages of the difference. With --model, every model layer is
listed with its MACs and cycles per MAC (needs tensorflow or ai_edge_litert in this Python).

  python tools/profile.py --elf app/build/apollo330mP_evb/nsx_face_blur_app \\
      --model module/model/face_blur_soft256_int8.tflite --device AP330MPA-CBR --usb 1160003406
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FB_FIELDS = ["capture_wait_us", "transfer_us", "decode_us", "preprocess_us", "inference_us", "postprocess_us",
             "blur_us", "encode_us", "process_us", "hook_cycles"]
FB_OPS = 32
FB_BYTES = 8 + 8 * len(FB_FIELDS) + 8 * FB_OPS
APP_FIELDS = ["loop_cycles", "next_cycles", "downsample_cycles", "crc_cycles", "pump_cycles", "pump_calls"]
APP_BYTES = 8 + 8 * len(APP_FIELDS)


def symbols(elf):
    out = subprocess.run(["arm-none-eabi-nm", "-S", elf], check=True, capture_output=True, text=True).stdout
    syms = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 4:
            syms[parts[3]] = (int(parts[0], 16), int(parts[1], 16))
    for name, size in (("g_fb_profile", FB_BYTES), ("g_app_profile", APP_BYTES)):
        if name not in syms:
            sys.exit(f"{name} not found in {elf}: build with the profiling counters")
        if syms[name][1] != size:
            sys.exit(f"{name} is {syms[name][1]} bytes, expected {size}: tools/profile.py is out of date")
    return syms["g_fb_profile"][0], syms["g_app_profile"][0]


def read_words(args, regions):
    script = "".join(f"mem32 0x{addr:08X},{size // 4}\n" for addr, size in regions) + "Exit\n"
    with tempfile.NamedTemporaryFile("w", suffix=".jlink", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        cmd = ["JLinkExe", "-NoGui", "1", "-device", args.device, "-if", "SWD", "-speed", "4000", "-autoconnect",
               "1", "-CommandFile", path]
        if args.usb:
            cmd[1:1] = ["-USB", args.usb]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    finally:
        os.unlink(path)
    words = {}
    for m in re.finditer(r"^([0-9A-F]{8}) = ((?:[0-9A-F]{8} ?)+)", out, re.M):
        base = int(m.group(1), 16)
        for i, w in enumerate(m.group(2).split()):
            words[base + 4 * i] = int(w, 16)
    blobs = []
    for addr, size in regions:
        try:
            blobs.append(b"".join(struct.pack("<I", words[addr + 4 * i]) for i in range(size // 4)))
        except KeyError:
            sys.exit("J-Link read failed:\n" + out[-800:])
    return blobs


def parse(fb, app):
    f = {"frames": struct.unpack_from("<I", fb, 0)[0], "op_count": struct.unpack_from("<I", fb, 4)[0]}
    vals = struct.unpack_from(f"<{len(FB_FIELDS)}Q", fb, 8)
    f.update(zip(FB_FIELDS, vals))
    f["ops"] = list(struct.unpack_from(f"<{FB_OPS}Q", fb, 8 + 8 * len(FB_FIELDS)))
    a = {"loops": struct.unpack_from("<I", app, 0)[0], "offered": struct.unpack_from("<I", app, 4)[0]}
    a.update(zip(APP_FIELDS, struct.unpack_from(f"<{len(APP_FIELDS)}Q", app, 8)))
    return f, a


def model_layers(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter
        from tensorflow.lite.python.interpreter import OpResolverType
        it = Interpreter(model_path=str(path),
                         experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    else:
        from ai_edge_litert.interpreter import OpResolverType
        it = Interpreter(model_path=str(path),
                         experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    shape = {t["index"]: tuple(t["shape"]) for t in it.get_tensor_details()}
    layers = []
    for op in it._get_ops_details():
        name = op["op_name"]
        out = shape[op["outputs"][0]]
        inp = shape[op["inputs"][0]]
        macs = 0
        desc = f"{inp[1]}x{inp[2]}x{inp[3]} -> {out[1]}x{out[2]}x{out[3]}"
        if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w = shape[op["inputs"][1]]
            out_elems = out[1] * out[2] * out[3]
            macs = out_elems * (w[1] * w[2] * (w[3] if name == "CONV_2D" else 1))
            desc += f" k{w[1]}x{w[2]}"
        layers.append((name, desc, macs))
    return layers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elf", required=True)
    ap.add_argument("--model")
    ap.add_argument("--device", default="AP330MPA-CBR")
    ap.add_argument("--usb", help="J-Link serial number")
    ap.add_argument("--mhz", type=float, default=250.0)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    if not 1.0 <= args.seconds <= 600.0:
        sys.exit("--seconds must be in [1, 600]")
    fb_addr, app_addr = symbols(args.elf)
    regions = [(fb_addr, FB_BYTES), (app_addr, APP_BYTES)]
    f0, a0 = parse(*read_words(args, regions))
    t0 = time.monotonic()
    time.sleep(args.seconds)
    f1, a1 = parse(*read_words(args, regions))
    wall = time.monotonic() - t0
    n = f1["frames"] - f0["frames"]
    loops = a1["loops"] - a0["loops"]
    if n <= 0 or loops <= 0:
        sys.exit(f"no frames processed in {wall:.1f} s (camera or model not running?)")
    us = lambda key: (f1[key] - f0[key]) / n / 1000.0
    cyc = lambda key, d=a1, s=a0, cnt=loops: (d[key] - s[key]) / cnt / args.mhz / 1000.0
    period = wall * 1000.0 / n
    hook = (f1["hook_cycles"] - f0["hook_cycles"]) / n / args.mhz / 1000.0
    pump_total = cyc("pump_cycles")
    rows = [
        ("Camera wait (next frame)", us("capture_wait_us")),
        ("JPEG decode (pixels, or DCT coefficients)", us("decode_us")),
        ("Model input preparation", us("preprocess_us")),
        ("Inference (all)", us("inference_us")),
        ("  of which op-boundary hooks", hook),
        ("Post-process (weights, components)", us("postprocess_us")),
        ("Blur", us("blur_us")),
        ("JPEG re-encode (DCT builds)", us("encode_us")),
        ("Downsample to 160x120", cyc("downsample_cycles")),
        ("CRC32 of the sent frame", cyc("crc_cycles")),
        ("USB send pump (all calls)", pump_total),
    ]
    sent = a1["offered"] - a0["offered"]
    print(f"{n} frames in {wall:.1f} s: {n / wall:.2f} fps, {period:.1f} ms per frame; "
          f"{sent} sent to a viewer ({sent / wall:.2f} fps)")
    print(f"last camera batch SPI wire time {f1['transfer_us'] / 1000.0:.1f} ms (DMA, overlaps other work)\n")
    print(f"{'stage':38s} {'ms/frame':>9s} {'share':>6s}")
    for name, ms in rows:
        share = "" if name.startswith("  ") or name.startswith("USB") else f"{100 * ms / period:5.1f}%"
        print(f"{name:38s} {ms:9.2f} {share:>6s}")
    accounted = sum(ms for name, ms in rows if not name.startswith("  ") and not name.startswith("USB"))
    print(f"{'Other (loop, stats, pumps outside hooks)':38s} {period - accounted:9.2f} {100 * (period - accounted) / period:5.1f}%")
    print(f"\nmain loop per frame {cyc('loop_cycles'):.2f} ms, of which nsx_face_blur_next {cyc('next_cycles'):.2f} ms")
    ops = [(f1["ops"][i] - f0["ops"][i]) / n for i in range(FB_OPS)]
    count = min(f1["op_count"], FB_OPS)
    layers = model_layers(args.model) if args.model else [("op", "", 0)] * count
    if len(layers) != f1["op_count"]:
        print(f"\nwarning: model has {len(layers)} ops, firmware ran {f1['op_count']}")
    total = sum(ops[:count])
    print(f"\n{'#':>2s} {'op':18s} {'shape':32s} {'MMACs':>6s} {'ms':>6s} {'share':>6s} {'cyc/MAC':>7s}")
    for i in range(count):
        name, desc, macs = layers[i] if i < len(layers) else ("?", "", 0)
        ms = ops[i] / args.mhz / 1000.0
        cpm = f"{ops[i] / macs:7.2f}" if macs else ""
        print(f"{i:2d} {name:18s} {desc:32s} {macs / 1e6:6.2f} {ms:6.2f} {100 * ops[i] / total:5.1f}% {cpm}")
    print(f"{'':2s} {'ops total':18s} {'':32s} {sum(l[2] for l in layers) / 1e6:6.2f} "
          f"{total / args.mhz / 1000.0:6.2f}")


if __name__ == "__main__":
    main()
