"""tools/power_capture.analyze on synthetic Joulescope captures."""
import importlib.util
import pathlib

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "power_capture", pathlib.Path(__file__).resolve().parents[1] / "tools" / "power_capture.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

FS = 100_000.0
# (state, ms, mA) for one frame
FRAME = [(1, 5.0, 20.0), (3, 75.0, 30.0), (2, 2.0, 25.0), (0, 1.0, 10.0)]


def synth(frames=5, volts=1.8, lead_ms=3.0):
    seg = [(0, lead_ms, 10.0)] + FRAME * frames + [(1, 1.0, 20.0)]
    state = np.concatenate([np.full(int(ms * FS / 1e3), s, np.int8) for s, ms, _ in seg])
    cur = np.concatenate([np.full(int(ms * FS / 1e3), ma / 1e3) for _, ms, ma in seg])
    return cur, np.full(cur.size, volts), state & 1, state >> 1


def test_stage_split_and_frame_energy():
    r = pc.analyze(*synth(), FS)
    assert r["frames"] == 5
    assert r["ms_per_frame"] == pytest.approx(83.0, rel=1e-3)
    assert r["stages"]["inference"]["ms_per_frame"] == pytest.approx(75.0, rel=1e-3)
    assert r["stages"]["inference"]["mean_current_mA"] == pytest.approx(30.0)
    want_mj = sum(ms * ma for _, ms, ma in FRAME) * 1.8 / 1e3
    assert r["energy_per_frame_mJ"] == pytest.approx(want_mj, rel=1e-3)
    assert sum(s["energy_per_frame_mJ"] for s in r["stages"].values()) == pytest.approx(want_mj, rel=1e-3)
    assert sum(s["share"] for s in r["stages"].values()) == pytest.approx(1.0)


def test_partial_frames_at_the_edges_are_excluded():
    a = pc.analyze(*synth(lead_ms=3.0), FS)
    b = pc.analyze(*synth(lead_ms=40.0), FS)
    assert a["energy_per_frame_mJ"] == pytest.approx(b["energy_per_frame_mJ"], rel=1e-6)


def test_needs_two_frame_starts():
    cur, v, g0, g1 = synth(frames=1)
    g0[:] = 0
    g1[:] = 0
    with pytest.raises(ValueError, match="frame start"):
        pc.analyze(cur, v, g0, g1, FS)


@pytest.mark.parametrize("fs", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_sample_rate(fs):
    with pytest.raises(ValueError, match="sample rate"):
        pc.analyze(*synth(), fs)


def test_length_mismatch_and_empty():
    cur, v, g0, g1 = synth()
    with pytest.raises(ValueError, match="lengths"):
        pc.analyze(cur, v[:-1], g0, g1, FS)
    with pytest.raises(ValueError, match="lengths"):
        pc.analyze([], [], [], [], FS)


def test_missing_samples_rejected_but_rare_gaps_tolerated():
    cur, v, g0, g1 = synth()
    few = cur.copy()
    few[:10] = np.nan
    assert pc.analyze(few, v, g0, g1, FS)["frames"] == 5
    many = cur.copy()
    many[: cur.size // 10] = np.nan
    with pytest.raises(ValueError, match="missing"):
        pc.analyze(many, v, g0, g1, FS)
