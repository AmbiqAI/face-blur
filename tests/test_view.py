"""Viewer stream parser: valid frames, resync, corruption and bounds."""
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import view  # noqa: E402


def packet(w=2, h=1, payload=b"\x00\xf8\xe0\x07", seq=1, flags=0, crc=None):
    crc = zlib.crc32(payload) if crc is None else crc
    timings = [1000 * (i + 1) + 500 for i in range(len(view.TIMING_FIELDS))]
    return view.HEADER.pack(view.MAGIC, w, h, seq, len(payload), crc, 1234, 2, flags, *timings) + payload


ZERO_TIMINGS = (0,) * len(view.TIMING_FIELDS)


def test_frame():
    frames = view.FrameParser().feed(packet())
    assert len(frames) == 1
    f = frames[0]
    assert (f["width"], f["height"], f["sequence"], f["regions"]) == (2, 1, 1, 2)
    assert f["fps"] == 12.34
    assert view.HEADER.size == 72
    assert f["timings_ms"] == {k: i + 1.5 for i, k in enumerate(view.TIMING_FIELDS)}


def test_old_fbv1_magic_is_rejected():
    data = bytearray(packet())
    data[0:4] = struct.pack("<I", 0x31564246)
    p = view.FrameParser()
    assert p.feed(bytes(data)) == []
    assert p.resyncs >= 1


def test_split_across_reads():
    data, p = packet(), view.FrameParser()
    assert p.feed(data[:7]) == []
    assert p.feed(data[7:20]) == []
    assert len(p.feed(data[20:])) == 1


def test_resync_after_garbage():
    p = view.FrameParser()
    frames = p.feed(b"\x01\x02garbage" + packet())
    assert len(frames) == 1
    assert p.resyncs == 1


def test_crc_error_rejected_then_recovers():
    p = view.FrameParser()
    assert p.feed(packet(crc=1)) == []
    assert p.crc_errors == 1
    assert len(p.feed(packet(seq=2))) == 1


def test_oversized_and_inconsistent_headers_are_skipped():
    p = view.FrameParser()
    bad = view.HEADER.pack(view.MAGIC, 2, 1, 1, view.MAX_PAYLOAD + 2, 0, 0, 0, 0, *ZERO_TIMINGS)
    assert p.feed(bad) == []
    assert len(p.feed(packet())) == 1
    p = view.FrameParser()
    assert p.feed(view.HEADER.pack(view.MAGIC, 3, 3, 1, 4, 0, 0, 0, 0, *ZERO_TIMINGS)) == []


def test_status_packet_has_no_payload():
    frames = view.FrameParser().feed(packet(w=0, h=0, payload=b"", flags=view.FLAG_CAMERA_DOWN, crc=0))
    assert len(frames) == 1
    assert view.status_text(frames[0]) == "Camera unavailable: retrying"
    assert view.status_text({"flags": view.FLAG_MODEL_FAILED}).startswith("Model failed")
    assert view.status_text({"flags": 0}) is None


def test_rgb565_conversion():
    image = view.rgb565_to_bgr(struct.pack("<HH", 0xF800, 0x001F), 2, 1)
    assert image[0, 0].tolist() == [0, 0, 255]
    assert image[0, 1].tolist() == [255, 0, 0]
