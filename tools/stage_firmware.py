#!/usr/bin/env python3
"""Copy a firmware image into web/public/firmware/ with the build-info.json the web page flashes from.

  python3 tools/stage_firmware.py app/build/apollo330mP_evb/nsx_face_blur_app.bin --version <firmware version>

The version must be the one the firmware reports (its USB serial number is "FB-<version>"; the build prints it as
"nsx-face-blur firmware <version>"), so the page can tell whether a board already runs this image.
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "public" / "firmware"
BOARD = "apollo330mP_evb"
DEVICE = "AP330MPA-CBR"
ADDRESS = 0x00410000
MRAM_END = 0x00600000  # 2 MB MRAM at 0x00400000
IMAGE = f"face-blur-{BOARD}.bin"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bin", type=Path)
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", type=Path, default=OUT, help="output directory (default: web/public/firmware)")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,28}", args.version):
        sys.exit("--version: 1 to 28 letters, digits, '.', '_' or '-'")
    data = args.bin.read_bytes()
    if not data or len(data) > MRAM_END - ADDRESS:
        sys.exit(f"{args.bin}: {len(data)} bytes does not fit MRAM from 0x{ADDRESS:08X}")
    serial = f"FB-{args.version}".encode() + b"\0"  # the C string, so a version prefix does not match
    if serial not in data:
        sys.exit(f"{args.bin} does not report version {args.version} (USB serial FB-{args.version} not in the image)")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / IMAGE).write_bytes(data)
    info = {
        "board": BOARD,
        "device": DEVICE,
        "address": ADDRESS,
        "image": IMAGE,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "version": args.version,
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (args.out / "build-info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"staged {IMAGE} ({len(data)} bytes, sha256 {info['sha256']}, version {args.version})")


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        sys.exit(f"stage_firmware: {error}")
