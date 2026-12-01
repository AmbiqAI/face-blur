#!/usr/bin/env python3
"""Per-stage power of the face-blur power bench (-DNSX_FB_POWER_BENCH=ON), from a Joulescope.

The firmware drives the pipeline stage onto the power-monitor GPIOs (Apollo330P EVB: GPIO 0 = bit 0, GPIO 1 = bit 1),
wired to the Joulescope's GPI0/GPI1:

  0 idle (capture wait, loop)   1 entropy decode + model input
  2 weights, blur, re-encode    3 inference

A frame starts at every 0 -> 1 edge. Energy per frame is the energy over whole frames divided by their count.

  python tools/power_capture.py --seconds 10 --io-voltage 1.8V --json out.json

Needs `pip install joulescope` (close the Joulescope UI first: only one program can hold the device).
Use a fixed current range: auto-ranging steps the supply on every range switch, and on the 330P EVB those steps
upset the camera (VDD_MCU also feeds the VDDH1/VDDH2 I/O), stalling or killing the stream.
"""
import argparse
import json
import sys

import numpy as np

I_RANGES = ("10 A", "180 mA", "18 mA", "auto")
STAGES = {0: "idle", 1: "decode", 2: "post+blur+encode", 3: "inference"}


def analyze(current, voltage, gpi0, gpi1, fs):
    """Per-stage and per-frame statistics. Raises ValueError on unusable captures."""
    current = np.asarray(current, dtype=np.float64)
    voltage = np.asarray(voltage, dtype=np.float64)
    g0 = np.asarray(gpi0)
    g1 = np.asarray(gpi1)
    n = current.size
    if not (fs > 0 and np.isfinite(fs)):
        raise ValueError(f"bad sample rate {fs}")
    if n == 0 or voltage.size != n or g0.size != n or g1.size != n:
        raise ValueError("signal arrays are empty or of different lengths")
    valid = np.isfinite(current) & np.isfinite(voltage)
    if valid.mean() < 0.99:
        raise ValueError(f"{100 * (1 - valid.mean()):.1f} % of samples are missing (dropped USB data?)")
    current = np.where(valid, current, 0.0)
    voltage = np.where(valid, voltage, 0.0)
    state = (g0 != 0).astype(np.int8) | ((g1 != 0).astype(np.int8) << 1)
    power = current * voltage
    dt = 1.0 / fs

    starts = np.flatnonzero((state[1:] == 1) & (state[:-1] == 0)) + 1
    if starts.size < 2:
        raise ValueError(f"{starts.size} frame start(s) seen: is the bench firmware running and GPI0/GPI1 wired?")
    first, last = int(starts[0]), int(starts[-1])
    frames = starts.size - 1
    window = slice(first, last)
    window_s = (last - first) * dt
    energy = float(power[window].sum() * dt)

    stages = {}
    for code, name in STAGES.items():
        mask = state[window] == code
        count = int(mask.sum())
        stages[name] = {
            "share": count / (last - first),
            "ms_per_frame": count * dt * 1e3 / frames,
            "mean_current_mA": float(current[window][mask].mean() * 1e3) if count else 0.0,
            "mean_power_mW": float(power[window][mask].mean() * 1e3) if count else 0.0,
            "energy_per_frame_mJ": float(power[window][mask].sum() * dt * 1e3 / frames),
        }
    return {
        "sample_rate_hz": fs,
        "frames": frames,
        "fps": frames / window_s,
        "ms_per_frame": window_s * 1e3 / frames,
        "mean_voltage_V": float(voltage[window].mean()),
        "mean_current_mA": float(current[window].mean() * 1e3),
        "mean_power_mW": energy / window_s * 1e3,
        "energy_per_frame_mJ": energy * 1e3 / frames,
        "stages": stages,
    }


def capture(seconds, io_voltage, i_range):
    from joulescope import scan_require_one

    with scan_require_one(config="auto") as js:
        js.parameter_set("sensor_power", "on")
        js.parameter_set("i_range", i_range)
        js.parameter_set("v_range", "15V")
        js.parameter_set("io_voltage", io_voltage)
        # pyjoulescope v1 returns GPI0/GPI1 as the current/voltage LSB streams.
        fields = ["current", "voltage", "current_lsb", "voltage_lsb"]
        data = js.read(contiguous_duration=seconds, out_format="samples_get", fields=fields)
        sig = data["signals"]
        missing = [f for f in fields if f not in sig]
        if missing:
            raise RuntimeError(f"Joulescope returned no {', '.join(missing)}")
        fs = data["time"]["output_sampling_frequency"]["value"]
        return (sig["current"]["value"], sig["voltage"]["value"], sig["current_lsb"]["value"],
                sig["voltage_lsb"]["value"], float(fs))


def report(r, label):
    print(f"{label}{r['frames']} frames, {r['fps']:.2f} fps, {r['ms_per_frame']:.1f} ms/frame at "
          f"{r['mean_voltage_V']:.3f} V: {r['mean_current_mA']:.2f} mA, {r['mean_power_mW']:.2f} mW, "
          f"{r['energy_per_frame_mJ']:.3f} mJ/frame")
    print(f"  {'stage':<18}{'ms/frame':>9}{'share':>8}{'mA':>9}{'mW':>9}{'mJ/frame':>10}")
    for name, s in r["stages"].items():
        print(f"  {name:<18}{s['ms_per_frame']:9.2f}{100 * s['share']:7.1f}%{s['mean_current_mA']:9.2f}"
              f"{s['mean_power_mW']:9.2f}{s['energy_per_frame_mJ']:10.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--io-voltage", required=True, help="Joulescope GPI logic level matching the EVB, e.g. 1.8V")
    ap.add_argument("--i-range", default="180 mA", choices=I_RANGES,
                    help="Joulescope current range (default 180 mA; 18 mA clips the ~40 mA inference peaks)")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", help="write the result here")
    args = ap.parse_args()
    if not 1.0 <= args.seconds <= 120.0:
        sys.exit("--seconds must be in [1, 120]")
    try:
        result = analyze(*capture(args.seconds, args.io_voltage, args.i_range))
    except (ValueError, RuntimeError, KeyError) as error:
        sys.exit(f"capture failed: {error}")
    result["label"] = args.label
    report(result, f"{args.label}: " if args.label else "")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
