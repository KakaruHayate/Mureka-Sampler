#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Fail if a file we author is missing the MPL-2.0 SPDX tag.

Only our own sources are checked. Vendored third-party code keeps its own license and
is intentionally excluded (see THIRD_PARTY_NOTICES.md).
"""
import os
import sys

ROOTS = ("src", "tools", "bench", "tests", "include")
EXTS = (".cpp", ".h", ".hpp", ".cc", ".py")
TAG = "SPDX-License-Identifier: MPL-2.0"
# The tag must be near the top, before any real code.
HEAD_BYTES = 700


def main():
    missing = []
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            if "__pycache__" in dirpath:
                continue
            for fn in sorted(filenames):
                if not fn.endswith(EXTS):
                    continue
                path = os.path.join(dirpath, fn)
                with open(path, encoding="utf-8", errors="replace") as f:
                    head = f.read(HEAD_BYTES)
                if TAG not in head:
                    missing.append(path)
    if missing:
        print("missing '%s':" % TAG)
        for p in missing:
            print("  " + p)
        return 1
    print("all authored files carry %s" % TAG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
