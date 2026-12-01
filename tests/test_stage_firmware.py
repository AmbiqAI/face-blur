"""tools/stage_firmware.py: what it stages for the web page, and what it refuses."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "stage_firmware.py"


def stage(tmp_path, data, version):
    image = tmp_path / "app.bin"
    image.write_bytes(data)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(SCRIPT), str(image), "--version", version, "--out", str(out)],
                       capture_output=True, text=True)
    return r, out


def test_stages_image_and_build_info(tmp_path):
    data = b"\x00" * 100 + b"FB-abc123def456\x00" + b"\xff" * 100
    r, out = stage(tmp_path, data, "abc123def456")
    assert r.returncode == 0, r.stderr
    info = json.loads((out / "build-info.json").read_text())
    assert info["device"] == "AP330MPA-CBR" and info["address"] == 0x00410000
    assert info["bytes"] == len(data) and info["version"] == "abc123def456"
    assert info["sha256"] == hashlib.sha256(data).hexdigest()
    assert (out / info["image"]).read_bytes() == data


def test_refuses_an_image_of_another_version(tmp_path):
    for version in ("222222222222", "1111"):  # another version, and a prefix of the real one
        r, out = stage(tmp_path, b"\x00" * 64 + b"FB-111111111111\x00", version)
        assert r.returncode != 0 and "does not report version" in r.stderr
        assert not out.exists()


def test_refuses_bad_versions_and_sizes(tmp_path):
    for data, version in ((b"FB-a b", "a b"), (b"FB-" + b"x" * 29, "x" * 29), (b"", "abc")):
        r, out = stage(tmp_path, data, version)
        assert r.returncode != 0
        assert not out.exists()
    r, _ = stage(tmp_path, b"FB-big" + b"\x00" * (0x00600000 - 0x00410000), "big")
    assert r.returncode != 0 and "does not fit" in r.stderr
