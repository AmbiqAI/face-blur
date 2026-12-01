"""Print '<bytes> 0x<CRC32>' of all constant weights of a heliaAOT-generated module, plus an optional stem table.

The constant regions are the <prefix>_arena_const_* entries of the arena enum in <prefix>_tensors.h, taken in enum
order; each one's bytes are its in-image array in <prefix>_constants.c (__blob when read in place, __source when
staged into RAM at init). A stem table (tools/split_v2_stem.py) follows: its int8_t and int32_t arrays in
declaration order, int32 little-endian. The firmware computes the same CRC after init (aot_runner.cc).

  python3 blob_crc.py module/aot/face_blur_dct_aot fbdct
  python3 blob_crc.py module/aot/face_blur_v2_aot fbv2 module/aot/face_blur_v2_stem.h
"""
import re
import struct
import sys
import zlib
from pathlib import Path


def array_bytes(source, name):
    m = re.search(r"\b" + re.escape(name) + r"\[(\d+)\]\s*=\s*\{(.*?)\};", source, re.S)
    if m is None:
        return None
    declared = int(m.group(1))
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", m.group(2), flags=re.S)
    values = [int(v) for v in body.replace(",", " ").split()]
    if len(values) != declared:
        raise ValueError(f"{name}: {len(values)} initializers for {declared} bytes")
    if any(v < -128 or v > 127 for v in values):
        raise ValueError(f"{name}: value outside int8")
    return bytes(v & 0xFF for v in values)


def constant_regions(header, prefix):
    regions = [(int(n), r) for r, n in re.findall(r"\b" + re.escape(prefix) + r"_arena_(\w+)\s*=\s*(\d+)\s*,", header)]
    names = [r for _, r in sorted(regions) if r.startswith("const_")]
    if not names:
        raise ValueError(f"no {prefix}_arena_const_* region in the tensors header")
    return names


def weights(module_dir, prefix):
    module_dir = Path(module_dir)
    header = (module_dir / "includes-api" / f"{prefix}_tensors.h").read_text(encoding="utf-8")
    source = (module_dir / "src" / f"{prefix}_constants.c").read_text(encoding="utf-8")
    data = b""
    for region in constant_regions(header, prefix):
        found = [b for b in (array_bytes(source, f"{prefix}_arena_{region}__{kind}") for kind in ("blob", "source"))
                 if b is not None]
        if len(found) != 1:
            raise ValueError(f"{prefix}_arena_{region}: expected one __blob or __source array, found {len(found)}")
        data += found[0]
    return data


def table_bytes(path):
    source = Path(path).read_text(encoding="utf-8")
    found = re.findall(r"^\w+\s+(int8_t|int32_t)\s+(\w+)\[(\d+)\][^={;]*=\s*\{(.*?)\};", source, re.S | re.M)
    if not found:
        raise ValueError(f"{path}: no int8_t or int32_t table")
    data = b""
    for ctype, name, count, body in found:
        values = [int(v) for v in re.sub(r"/\*.*?\*/", "", body, flags=re.S).replace(",", " ").split()]
        if len(values) != int(count):
            raise ValueError(f"{name}: {len(values)} initializers for {count} values")
        if ctype == "int8_t":
            if any(v < -128 or v > 127 for v in values):
                raise ValueError(f"{name}: value outside int8")
            data += bytes(v & 0xFF for v in values)
        else:
            if any(v < -(1 << 31) or v >= (1 << 31) for v in values):
                raise ValueError(f"{name}: value outside int32")
            data += struct.pack(f"<{len(values)}i", *values)
    return data


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    data = weights(sys.argv[1], sys.argv[2])
    if len(sys.argv) == 4:
        data += table_bytes(sys.argv[3])
    print(f"{len(data)} 0x{zlib.crc32(data):08X}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"blob_crc: {error}")
