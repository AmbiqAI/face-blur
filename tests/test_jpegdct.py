"""jpeg_dct through ctypes: coefficients agree with libjpeg, round trip, blur and input layout."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import jpegdct  # noqa: E402

FIXTURES = sorted((Path(__file__).resolve().parent / "fixtures" / "camera").glob("*.jpg"))


@pytest.fixture(params=FIXTURES, ids=lambda p: p.name)
def jpeg(request):
    return request.param.read_bytes()


def test_luma_matches_libjpeg(jpeg):
    f = jpegdct.Frame(jpeg)
    ours = np.clip(np.round(jpegdct.blocks_to_plane(f.y, f.qtables[f.comp_qt[0]])), 0, 255)
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).astype(np.float64)
    theirs = 0.299 * bgr[..., 2] + 0.587 * bgr[..., 1] + 0.114 * bgr[..., 0]
    diff = np.abs(ours - theirs)
    # The reference passes through clipped, rounded RGB (worst block ~4.3); one swapped coefficient gives ~100.
    assert diff.mean() < 0.5
    assert diff.reshape(30, 8, 40, 8).mean(axis=(1, 3)).max() < 8.0


def test_round_trip_is_byte_exact(jpeg):
    assert jpegdct.Frame(jpeg).encode() == jpeg


def test_input_layout(jpeg):
    f = jpegdct.Frame(jpeg)
    x = f.to_input()
    assert x.shape == (30, 40, 66) and x.dtype == np.int8
    assert np.array_equal(x[..., :64], np.clip(f.y, -128, 127))
    assert np.array_equal(x[..., 64], np.clip(np.repeat(f.cb[..., 0], 2, axis=1), -128, 127))
    assert np.array_equal(x[..., 65], np.clip(np.repeat(f.cr[..., 0], 2, axis=1), -128, 127))


def test_full_blur_removes_detail(jpeg):
    f = jpegdct.Frame(jpeg)
    w = np.zeros((30, 40), np.uint8)
    w[8:20, 12:24] = 255
    f.blur(w, 2)
    out = f.encode()
    g = jpegdct.Frame(out)
    assert not g.y[8:20, 12:24, 1:].any()
    assert np.array_equal(g.y[:8], jpegdct.Frame(jpeg).y[:8])
    assert cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR).shape == (240, 320, 3)


def test_rejects_bad_streams(jpeg):
    with pytest.raises(jpegdct.JpegDctError) as e:
        jpegdct.Frame(jpeg[:-2])
    assert e.value.status == 2
    with pytest.raises(jpegdct.JpegDctError):
        jpegdct.Frame(b"\xff\xd8\xff\xd9")
    f = jpegdct.Frame(jpeg)
    with pytest.raises(ValueError):
        f.blur(np.zeros((30, 39), np.uint8), 2)
    with pytest.raises(jpegdct.JpegDctError) as e:
        f.blur(np.zeros((30, 40), np.uint8), 17)
    assert e.value.status == 1
