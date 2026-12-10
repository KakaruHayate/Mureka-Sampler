#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Aggregate `GGML_VK_PERF_LOGGER` output by op class and by matmul shape.

The logger wraps every op in a timestamp query pair plus a sync, so absolute times are
inflated and small ops suffer most. Read it for the *split*, and cross-check magnitudes
against FLOP/TFLOPS arithmetic.

Also note: a short run keeps the GPU at low clocks on this machine, so use enough steps
for it to reach steady state before quoting anything.

  GGML_VK_PERF_LOGGER=1 svs_cli ... --steps 8
  python tools/prof_by_op.py build/prof_dit.log --steps 8
"""
import argparse
import collections
import re
import sys

# "MUL_MAT f16 m=1024 n=2868 k=4096: 1 x 14065.1 us = 14065.1 us (1710.3 GFLOPS/s)"
SHAPE = re.compile(r"(?P<op>[A-Z_0-9]+)(?:\s+\S+)?\s+m=(?P<m>\d+)\s+n=(?P<n>\d+)\s+k=(?P<k>\d+):"
                   r"\s*\d+\s*x\s*[\d.]+\s*us\s*=\s*(?P<us>[\d.]+)\s*us")
# "ADD: 47 x 10.557 us = 496.192 us"
PLAIN = re.compile(r"(?P<op>[A-Z_][A-Z_0-9 ]*?):\s*\d+\s*x\s*[\d.]+\s*us\s*=\s*(?P<us>[\d.]+)\s*us")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--steps", type=int, default=0, help="divide by this to get per-step")
    a = ap.parse_args()

    by_class = collections.Counter()
    by_shape = collections.Counter()
    for line in open(a.log, encoding="utf-8", errors="replace"):
        m = SHAPE.search(line)
        if m:
            op = m.group("op")
            us = float(m.group("us"))
            by_class[op] += us
            # FLOPs for a matmul: 2 * m * n * k
            flops = 2.0 * int(m.group("m")) * int(m.group("n")) * int(m.group("k"))
            cnt = 1
            by_shape[(op, int(m.group("m")), int(m.group("n")), int(m.group("k")))] += us
            continue
        m = PLAIN.search(line)
        if m:
            by_class[m.group("op").strip()] += float(m.group("us"))

    if not by_class:
        print("no timing lines recognised")
        return 1

    total = sum(by_class.values())
    div = a.steps if a.steps else 1
    print("== by op class (logger-inflated; compare shares, not absolutes) ==")
    print("%-24s %12s %8s" % ("op", "total_ms", "share"))
    for name, us in by_class.most_common():
        print("%-24s %12.1f %7.1f%%" % (name, us / 1000.0 / div, 100.0 * us / total))
    print("%-24s %12.1f %7.1f%%" % ("TOTAL", total / 1000.0 / div, 100.0))

    # --- matmul shapes with arithmetic efficiency ---
    print("\n== MUL_MAT by shape (per run, logger-inflated) ==")
    print("%-6s %6s %6s %6s %10s %10s %8s" % ("op", "m", "n", "k", "GFLOP", "GFLOPS", "ms"))
    rows = []
    for (op, m, n, k), us in by_shape.items():
        flops = 2.0 * m * n * k
        rows.append((us, op, m, n, k, flops))
    rows.sort(reverse=True)
    for us, op, m, n, k, flops in rows[:14]:
        gflops = flops / (us * 1000.0) if us else 0.0
        print("%-6s %6d %6d %6d %10.2f %10.1f %8.2f"
              % (op, m, n, k, flops / 1e9, gflops, us / 1000.0 / div))
    return 0


if __name__ == "__main__":
    sys.exit(main())
