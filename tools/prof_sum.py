# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Aggregate a GGML_VK_PERF_LOGGER log by op type.

The logger prints one line per unique (op, shape) as
    NAME(sig): N x PER us = TOTAL us (GFLOPS/s)
and wraps long lines, so entries are re-joined before parsing.
"""
import collections
import re
import sys

ENTRY = re.compile(r"^([A-Z_0-9]+)[^:]*:\s*(\d+) x [\d.]+ us = ([\d.]+) us")


def main(path: str) -> int:
    raw = open(path, encoding="utf-8", errors="replace").read().replace("\r", "")
    lines = raw.split("\n")
    joined: list[str] = []
    for ln in lines:
        if joined:
            prev = joined[-1]
            # a wrapped entry ends with "= " or "us = " and the tail is indented
            if prev.rstrip().endswith("=") or re.search(r"us = $", prev):
                joined[-1] = prev + " " + ln.strip()
                continue
        joined.append(ln)

    tot: collections.Counter = collections.Counter()
    cnt: collections.Counter = collections.Counter()
    for ln in joined:
        m = ENTRY.match(ln.strip())
        if m:
            tot[m.group(1)] += float(m.group(3))
            cnt[m.group(1)] += int(m.group(2))

    grand = sum(tot.values())
    print("%-24s %10s %7s %7s" % ("op", "ms", "calls", "share"))
    for op, us in tot.most_common(20):
        print("%-24s %10.1f %7d %6.1f%%" % (op, us / 1000.0, cnt[op], 100.0 * us / grand))
    print("%-24s %10.1f %7d" % ("TOTAL", grand / 1000.0, sum(cnt.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else r"build\vocprof.log"))
