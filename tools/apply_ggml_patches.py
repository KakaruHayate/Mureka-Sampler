# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Apply the ggml submodule patches in patches/ (idempotent).

The submodule is kept pristine; every local change to it lives in patches/ so it
is reviewable and reproducible. Run this after `git submodule update --init`:

    python tools/apply_ggml_patches.py [--check]

--check only reports status.
"""
import argparse
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GGML = os.path.join(ROOT, "third_party", "ggml")


def run(args, **kw):
    return subprocess.run(args, cwd=GGML, capture_output=True, text=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report, do not apply")
    a = ap.parse_args()

    if not os.path.isdir(GGML):
        raise SystemExit("ggml submodule missing; run: git submodule update --init --recursive")

    patches = sorted(glob.glob(os.path.join(ROOT, "patches", "*.patch")))
    if not patches:
        print("no patches found")
        return 0

    pending = 0
    for p in patches:
        name = os.path.relpath(p, ROOT)
        # already applied?
        rev = run(["git", "apply", "--reverse", "--check", p])
        if rev.returncode == 0:
            print("applied   ", name)
            continue
        chk = run(["git", "apply", "--check", p])
        if chk.returncode != 0:
            print("CONFLICT  ", name)
            print(chk.stderr.strip())
            pending += 1
            continue
        if a.check:
            print("not applied", name)
            pending += 1
            continue
        out = run(["git", "apply", p])
        if out.returncode != 0:
            print("FAILED    ", name)
            print(out.stderr.strip())
            pending += 1
        else:
            print("patched   ", name)

    if pending:
        print("\n%d patch(es) not applied. Run: python tools/apply_ggml_patches.py" % pending)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
