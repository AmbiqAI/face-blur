"""ctypes binding of module/src/jpeg_dct.c, the codec the firmware runs.

The host library is built on first use into tests/.build (or $JPEGDCT_BUILD_DIR), so training and
the firmware decode the same coefficients from the same source.
"""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "module" / "src"
INPUT_CHANNELS = 66
MAX_BLOCKS = 64 * 64

STATUS = {0: "OK", 1: "ARG", 2: "MARKER", 3: "UNSUPPORTED", 4: "TABLE", 5: "HUFFMAN", 6: "TRUNCATED", 7: "RANGE",
          8: "SPACE"}


class JpegDctError(ValueError):
    def __init__(self, where, status):
        super().__init__(f"{where}: {STATUS.get(status, status)}")
        self.status = status


class _Spec(ctypes.Structure):
    _fields_ = [("bits", ctypes.c_uint8 * 17), ("vals", ctypes.c_uint8 * 256), ("count", ctypes.c_uint16)]


class _Info(ctypes.Structure):
    _fields_ = [("width", ctypes.c_uint16), ("height", ctypes.c_uint16), ("blocks_w", ctypes.c_uint16),
                ("blocks_h", ctypes.c_uint16), ("qt", (ctypes.c_uint8 * 64) * 2), ("comp_qt", ctypes.c_uint8 * 3),
                ("comp_dc", ctypes.c_uint8 * 3), ("comp_ac", ctypes.c_uint8 * 3), ("dc", _Spec * 2),
                ("ac", _Spec * 2), ("header", ctypes.c_void_p), ("header_len", ctypes.c_uint32),
                ("scan", ctypes.c_void_p), ("scan_len", ctypes.c_uint32)]


class _Planes(ctypes.Structure):
    _fields_ = [("y", ctypes.c_void_p), ("cb", ctypes.c_void_p), ("cr", ctypes.c_void_p),
                ("y_capacity", ctypes.c_uint32), ("c_capacity", ctypes.c_uint32), ("mcu_bits", ctypes.c_void_p),
                ("mcu_capacity", ctypes.c_uint32), ("input", ctypes.c_void_p), ("input_len", ctypes.c_uint32)]


_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    out = Path(os.environ.get("JPEGDCT_BUILD_DIR", ROOT / "tests" / ".build"))
    out.mkdir(parents=True, exist_ok=True)
    so = out / "libjpegdct.so"
    srcs = [SRC / "jpeg_dct.c", SRC / "jpeg_dct.h"]
    if not so.exists() or so.stat().st_mtime < max(s.stat().st_mtime for s in srcs):
        tmp = so.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["cc", "-std=c11", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", f"-I{SRC}",
                        str(SRC / "jpeg_dct.c"), "-o", str(tmp)], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    vp, u32 = ctypes.c_void_p, ctypes.c_uint32
    lib.jpeg_dct_parse.argtypes = [vp, u32, vp]
    lib.jpeg_dct_decode.argtypes = [vp, vp, vp]
    lib.jpeg_dct_encode.argtypes = [vp, vp, vp, vp, vp, u32, vp]
    lib.jpeg_dct_to_input_i8.argtypes = [vp, vp, vp, vp, u32]
    lib.jpeg_dct_blur.argtypes = [vp, vp, vp, vp, u32, vp, u32]
    for f in (lib.jpeg_dct_parse, lib.jpeg_dct_decode, lib.jpeg_dct_encode, lib.jpeg_dct_to_input_i8,
              lib.jpeg_dct_blur):
        f.restype = ctypes.c_int
    _lib = lib
    return lib


class Frame:
    """A parsed and entropy-decoded baseline 4:2:2 JPEG. Coefficients are quantized, natural order."""

    def __init__(self, jpeg: bytes):
        lib = _load()
        self._jpeg = ctypes.create_string_buffer(bytes(jpeg), len(jpeg))
        self._info = _Info()
        st = lib.jpeg_dct_parse(self._jpeg, len(jpeg), ctypes.byref(self._info))
        if st:
            raise JpegDctError("parse", st)
        bh, bw = self._info.blocks_h, self._info.blocks_w
        if bh * bw > MAX_BLOCKS:
            raise JpegDctError("parse", 8)
        self.y = np.zeros((bh, bw, 64), np.int16)
        self.cb = np.zeros((bh, bw // 2, 64), np.int16)
        self.cr = np.zeros((bh, bw // 2, 64), np.int16)
        self.mcu_bits = np.zeros(bh * bw // 2 + 1, np.uint32)
        self._dec = ctypes.create_string_buffer(64 * 1024)
        st = lib.jpeg_dct_decode(ctypes.byref(self._info), self._dec, ctypes.byref(self._planes()))
        if st:
            raise JpegDctError("decode", st)

    def _planes(self):
        for a in (self.y, self.cb, self.cr):
            if not (a.flags.c_contiguous and a.dtype == np.int16):
                raise ValueError("coefficient planes must stay C-contiguous int16")
        n = self.y.shape[0] * self.y.shape[1]
        return _Planes(self.y.ctypes.data, self.cb.ctypes.data, self.cr.ctypes.data, n, n // 2,
                       self.mcu_bits.ctypes.data, self.mcu_bits.size, None, 0)

    @property
    def size(self):
        return self._info.width, self._info.height

    @property
    def qtables(self):
        return [np.array(self._info.qt[i][:], np.uint8).reshape(8, 8) for i in range(2)]

    @property
    def comp_qt(self):
        return list(self._info.comp_qt)

    def to_input(self) -> np.ndarray:
        """Model input (blocks_h, blocks_w, 66) int8: identity LUT, i.e. coefficients clamped to int8."""
        lut = np.arange(-128, 128, dtype=np.int8)
        out = np.zeros((self.y.shape[0], self.y.shape[1], INPUT_CHANNELS), np.int8)
        st = _load().jpeg_dct_to_input_i8(ctypes.byref(self._info), ctypes.byref(self._planes()), lut.ctypes.data,
                                          out.ctypes.data, out.size)
        if st:
            raise JpegDctError("to_input", st)
        return out

    def blur(self, weights: np.ndarray, radius: int, radii: np.ndarray = None) -> None:
        w = np.ascontiguousarray(weights, np.uint8)
        if w.shape != self.y.shape[:2]:
            raise ValueError(f"weights must be {self.y.shape[:2]}, got {w.shape}")
        r = None
        if radii is not None:
            r = np.ascontiguousarray(radii, np.uint8)
            if r.shape != w.shape:
                raise ValueError("radii must match weights")
        scratch = np.zeros((w.shape[0] + 1) * (w.shape[1] + 1), np.int32)
        st = _load().jpeg_dct_blur(ctypes.byref(self._info), ctypes.byref(self._planes()), w.ctypes.data,
                                   None if r is None else r.ctypes.data, radius, scratch.ctypes.data, scratch.size)
        if st:
            raise JpegDctError("blur", st)

    def encode(self, dirty: np.ndarray = None) -> bytes:
        """dirty: uint8 per MCU (raster), True where coefficients changed; None re-encodes every MCU."""
        cap = self._info.header_len + 2 + 2 * 64 * 4 * self.y.shape[0] * self.y.shape[1]
        out = ctypes.create_string_buffer(cap)
        n = ctypes.c_uint32(0)
        enc = ctypes.create_string_buffer(3 * 256 * 4)
        d = None
        if dirty is not None:
            d = np.ascontiguousarray(dirty, np.uint8).reshape(-1)
            if d.size != self.mcu_bits.size - 1:
                raise ValueError("dirty must have one entry per MCU")
        st = _load().jpeg_dct_encode(ctypes.byref(self._info), enc, ctypes.byref(self._planes()),
                                     None if d is None else d.ctypes.data, out, cap, ctypes.byref(n))
        if st:
            raise JpegDctError("encode", st)
        return out.raw[: n.value]


_IDCT = np.array([[(np.sqrt(0.125) if u == 0 else 0.5) * np.cos((2 * x + 1) * u * np.pi / 16) for u in range(8)]
                  for x in range(8)])


def blocks_to_plane(coefs: np.ndarray, qtable: np.ndarray) -> np.ndarray:
    """Dequantize and inverse-DCT (float) a (bh, bw, 64) plane to (8 bh, 8 bw) samples, level shift included."""
    bh, bw, _ = coefs.shape
    blocks = coefs.reshape(bh, bw, 8, 8).astype(np.float64) * qtable
    pix = np.einsum("xu,hwuv,yv->hwxy", _IDCT, blocks, _IDCT) + 128.0
    return pix.transpose(0, 2, 1, 3).reshape(8 * bh, 8 * bw)
