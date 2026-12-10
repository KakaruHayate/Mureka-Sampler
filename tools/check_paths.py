#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Find local absolute paths and machine-specific details in tracked files.

The point of the pass is that the repository should not carry the author's directory
layout, Python environments or SDK install paths: they are noise for readers and leak
more than they need to.
"""
import os
import re
import subprocess

SKIP_DIRS = {"third_party", "build", "_research", ".git", "__pycache__"}
# These two files necessarily contain the patterns they look for.
SKIP_FILES = {"tools/check_paths.py", "tools/check_docs.py"}
PATTERNS = [
    # Uppercase drive letter only: printf formats such as "s:\n%s" are not paths.
    (re.compile(r"[A-Z]:\\[A-Za-z0-9_.$-]+(?:\\[A-Za-z0-9_.$-]+)*"), "windows absolute path"),
    (re.compile(r"/mnt/[a-z]/"), "wsl mount path"),
    (re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+"), "home directory"),
    (re.compile(r"\b(?:anaconda3|miniconda3|miniforge3)\b"), "conda install"),
    (re.compile(r"\bSoulX-Singer-main\b"), "sibling checkout name"),
    # Product/vendor names on their own are fine (Visual Studio "Build Tools" is a
    # distribution, not a path); only flag things that imply a concrete install layout.
    (re.compile(r"\bStrawberry\b"), "toolchain install"),
    (re.compile(r"Program Files[\\/]"), "program files path"),
]


def tracked_files():
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True)
    for line in out.stdout.splitlines():
        path = line.strip()
        if not path:
            continue
        parts = set(path.replace("\\", "/").split("/"))
        if parts & SKIP_DIRS or path.replace("\\", "/") in SKIP_FILES:
            continue
        yield path


def main():
    hits = {}
    for path in tracked_files():
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat, label in PATTERNS:
                for m in pat.finditer(line):
                    tok = m.group(0)
                    # the MPL notice URL is not a local path
                    if tok.startswith("https:/") or tok.startswith("http:/"):
                        continue
                    hits.setdefault(path, []).append((lineno, label, tok))
    if not hits:
        print("clean: no local absolute paths or machine-specific details found")
        return 0
    total = 0
    for path in sorted(hits):
        print(path)
        for lineno, label, tok in hits[path]:
            print("  %4d  %-22s %s" % (lineno, label, tok))
            total += 1
    print("\n%d occurrence(s) in %d file(s)" % (total, len(hits)))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
