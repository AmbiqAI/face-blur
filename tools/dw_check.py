#!/usr/bin/env python3
"""On-device check of the fast 3x3 depthwise kernel (nn_dwconv3x3_s8) against TFLM's stock kernel.

Needs firmware built with -DNSX_FB_DW_CHECK=ON and running on the board. Sets g_fast_dw_check over SWD so every
fast layer also runs the stock kernel and counts differing output bytes, waits, reads the counters, and turns the
check off again. Exit status 0 only when layers were checked and no byte differed.

  python tools/dw_check.py app/build/apollo330mP_evb-dwcheck/nsx_face_blur_app --seconds 20 --usb 1160003406
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

SYMBOLS = ("g_fast_dw_check", "g_fast_dw_mismatch", "g_fast_dw_layers", "g_fast_dw_checked")


def symbols(elf):
    out = subprocess.run(["arm-none-eabi-nm", elf], check=True, capture_output=True, text=True).stdout
    found = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] in SYMBOLS:
            found[parts[2]] = int(parts[0], 16)
    missing = [s for s in SYMBOLS if s not in found]
    if missing:
        sys.exit(f"{', '.join(missing)} not in {elf}: is it an Apollo5 (Helium) build?")
    return found


def jlink(args, commands):
    with tempfile.NamedTemporaryFile("w", suffix=".jlink", delete=False) as f:
        f.write("".join(c + "\n" for c in commands) + "Exit\n")
        path = f.name
    try:
        cmd = ["JLinkExe", "-NoGui", "1", "-device", args.device, "-if", "SWD", "-speed", "4000", "-autoconnect",
               "1", "-CommandFile", path]
        if args.usb:
            cmd[1:1] = ["-USB", args.usb]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    finally:
        os.unlink(path)


def read(args, addrs):
    out = jlink(args, [f"mem32 0x{a:08X},1" for a in addrs])
    words = {int(m.group(1), 16): int(m.group(2), 16) for m in re.finditer(r"^([0-9A-F]{8}) = ([0-9A-F]{8})", out, re.M)}
    if any(a not in words for a in addrs):
        sys.exit("J-Link read failed:\n" + out[-800:])
    return [words[a] for a in addrs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("elf")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--device", default="AP330MPA-CBR")
    ap.add_argument("--usb", help="J-Link serial number")
    args = ap.parse_args()
    if not 1.0 <= args.seconds <= 600.0:
        sys.exit("--seconds must be in [1, 600]")
    s = symbols(args.elf)
    check, mismatch, layers, checked = (s[n] for n in SYMBOLS)
    base_mismatch, base_checked = read(args, [mismatch, checked])
    jlink(args, [f"w4 0x{check:08X} 1"])
    try:
        time.sleep(args.seconds)
    finally:
        jlink(args, [f"w4 0x{check:08X} 0"])
    n_layers, total_mismatch, total_checked = read(args, [layers, mismatch, checked])
    runs = total_checked - base_checked
    bad = total_mismatch - base_mismatch
    print(f"fast depthwise layers {n_layers}, layer runs compared {runs}, differing bytes {bad}")
    if runs == 0:
        sys.exit("no layer was compared: build with -DNSX_FB_DW_CHECK=ON and check the firmware is running")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
