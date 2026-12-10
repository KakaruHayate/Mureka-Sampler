#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Documentation hygiene: relative links resolve, no link rot, no mojibake.

Documentation rots silently when files move, so this checks the things a reader would
otherwise discover by clicking a dead link. Run from the repository root.
"""
import os
import re
import subprocess
import sys

LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
MOJIBAKE = "\u9515\u9400\u93c8\u93cc\u7487\u93a4\u93a3\u93c9"  # classic GBK->UTF8 garbage


def tracked_markdown():
    out = subprocess.run(["git", "ls-files", "*.md"], capture_output=True, text=True)
    for line in out.stdout.splitlines():
        line = line.strip()
        if line and "third_party/" not in line:
            yield line


def main():
    errors = []
    files = list(tracked_markdown())
    for path in files:
        try:
            text = open(path, encoding="utf-8").read()
        except UnicodeDecodeError as e:
            errors.append("%s: not valid UTF-8 (%s)" % (path, e))
            continue
        if any(ch in MOJIBAKE for ch in text):
            errors.append("%s: contains mojibake characters" % path)
        if not text.endswith("\n"):
            errors.append("%s: missing trailing newline" % path)

        base = os.path.dirname(path)
        for lineno, line in enumerate(text.splitlines(), 1):
            for target in LINK.findall(line):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                clean = target.split("#", 1)[0]
                if not clean:
                    continue
                resolved = os.path.normpath(os.path.join(base, clean))
                if not os.path.exists(resolved):
                    errors.append("%s:%d: broken link -> %s" % (path, lineno, target))

    if errors:
        print("documentation problems:")
        for e in errors:
            print("  " + e)
        return 1
    print("documentation clean: %d markdown file(s), links resolve, encoding ok" % len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
