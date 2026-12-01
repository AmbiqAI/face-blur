#!/usr/bin/env python3
"""Re-record the nsx.yml hash and the local module hash in app/nsx.lock, nothing else.

`nsx configure --frozen` refuses a lock whose manifest or local-module hash is stale, and `nsx lock` would also
re-resolve the moving SDK refs. Run this (with the Python that has neuralspotx installed) after editing
app/nsx.yml or anything under module/, then check with `nsx configure --frozen`.

  python3 tools/refresh_lock.py [--check]
"""
import argparse
import re
import sys
from pathlib import Path

from neuralspotx.nsx_lock import hash_manifest
from neuralspotx.nsx_lock._hashing import hash_tree

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
LOCK = APP / "nsx.lock"
LOCAL_MODULE = "nsx-face-blur"
HASH = r"sha256:[0-9a-f]{64}"


def refresh(text, manifest_hash, module_hash):
    text, n_manifest = re.subn(r"(\n    manifest:\n      path: nsx\.yml\n      hash: )" + HASH,
                               lambda m: m.group(1) + manifest_hash, text)
    pattern = (r"(\n      " + re.escape(LOCAL_MODULE) + r":\n(?:        .*\n)*?          vendored_at: modules/"
               + re.escape(LOCAL_MODULE) + r"\n          content_hash: )" + HASH)
    text, n_module = re.subn(pattern, lambda m: m.group(1) + module_hash, text)
    if n_manifest == 0 or n_module != n_manifest:
        raise ValueError(f"unexpected lock layout: {n_manifest} manifest hashes, {n_module} {LOCAL_MODULE} hashes")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if the lock is stale instead of rewriting it")
    args = ap.parse_args()
    old = LOCK.read_text(encoding="utf-8")
    try:
        new = refresh(old, hash_manifest(APP / "nsx.yml"), hash_tree(ROOT / "module"))
    except ValueError as error:
        sys.exit(f"refresh_lock: {error}")
    if new == old:
        print("app/nsx.lock is current")
        return
    if args.check:
        sys.exit("app/nsx.lock is stale: run tools/refresh_lock.py")
    LOCK.write_text(new, encoding="utf-8")
    print("app/nsx.lock updated")


if __name__ == "__main__":
    main()
