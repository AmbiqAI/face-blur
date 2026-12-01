#!/usr/bin/env python3
"""Per-stage and per-layer latency of the running face-blur app, read over SWD.

Reads the firmware's g_fb_profile (module) and g_app_profile (app) running sums twice, --seconds
apart, and prints the per-frame averages of the difference. Every model layer is listed with its
kernel, MACs and cycles per MAC, from the heliaAOT module the firmware was built with (--aot: its
<prefix>_plan.json and <prefix>_report.json). The pixel model's stem, which the firmware runs itself,
is layer 0 of those builds.

  python3 tools/profile.py --elf app/build/apollo330mP_evb/nsx_face_blur_app --usb <J-Link serial>
  python3 tools/profile.py --elf app/build/v2/nsx_face_blur_app --aot module/aot/face_blur_v2_aot
"""
import argparse
import json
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


def stem_layer(module_dir):
    """The v2 stem (module/aot/face_blur_v2_stem.h): name, description and MACs."""
    header = (Path(module_dir).parent / "face_blur_v2_stem.h").read_text(encoding="utf-8")
    v = {k: int(n) for k, n in re.findall(r"#define FBV2_STEM_(IN_H|IN_W|IN_C|KH|KW|OUT_H|OUT_W|OUT_C) (\d+)", header)}
    if len(v) != 8:
        sys.exit("face_blur_v2_stem.h: stem dimensions not found")
    macs = v["OUT_H"] * v["OUT_W"] * v["OUT_C"] * v["KH"] * v["KW"] * v["IN_C"]
    desc = f"{v['IN_H']}x{v['IN_W']}x{v['IN_C']} -> {v['OUT_H']}x{v['OUT_W']}x{v['OUT_C']} nn_patchconv_s8"
    return ("CONV_2D (stem)", desc, macs)


def model_layers(module_dir):
    """Layers of a heliaAOT module in run order: (op type, kernel, MACs)."""
    module_dir = Path(module_dir)
    plans = sorted(module_dir.glob("*_plan.json"))
    if len(plans) != 1:
        sys.exit(f"{module_dir}: expected one *_plan.json, found {len(plans)}")
    prefix = plans[0].name[: -len("_plan.json")]
    plan = json.loads(plans[0].read_text(encoding="utf-8"))
    report = json.loads((module_dir / f"{prefix}_report.json").read_text(encoding="utf-8"))
    macs = {o["id"]: int(o.get("macs") or 0) for o in report.get("operators", [])}
    layers = []
    for op in sorted(plan["operators"], key=lambda o: o["index"]):
        kernel = (op.get("kernel") or {}).get("entry") or ""
        layers.append((op["op_type"], kernel, macs.get(op["id"], 0)))
    if prefix == "fbv2":
        layers.insert(0, stem_layer(module_dir))
    return layers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elf", required=True)
    ap.add_argument("--aot", default=str(Path(__file__).resolve().parents[1] / "module/aot/face_blur_dct_aot"),
                    help="heliaAOT module the firmware was built with (default: the DCT model)")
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
    layers = model_layers(args.aot)
    if len(layers) != f1["op_count"]:
        print(f"\nwarning: {args.aot} has {len(layers)} layers, the firmware ran {f1['op_count']} (wrong --aot?)")
    total = sum(ops[:count])
    print(f"\n{'#':>2s} {'op':18s} {'kernel':32s} {'MMACs':>6s} {'ms':>6s} {'share':>6s} {'cyc/MAC':>7s}")
    for i in range(count):
        name, desc, macs = layers[i] if i < len(layers) else ("?", "", 0)
        ms = ops[i] / args.mhz / 1000.0
        cpm = f"{ops[i] / macs:7.2f}" if macs else ""
        print(f"{i:2d} {name:18s} {desc:32s} {macs / 1e6:6.2f} {ms:6.2f} {100 * ops[i] / total:5.1f}% {cpm}")
    print(f"{'':2s} {'ops total':18s} {'':32s} {sum(l[2] for l in layers) / 1e6:6.2f} "
          f"{total / args.mhz / 1000.0:6.2f}")


if __name__ == "__main__":
    main()
