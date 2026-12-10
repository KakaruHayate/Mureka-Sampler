# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Print the op profile of ONE graph submission from a GGML_VK_PERF_LOGGER log.

Each `Vulkan Timings:` block corresponds to one graph compute. The vocoder graph is
the last one the CLI runs, so `--section last` isolates it from the DiT steps; the
conditioner graphs come first, so `--section 0,1` isolates those.
"""
import argparse
import re
import sys

LINE = re.compile(r"^([A-Za-z_0-9 =]+?):\s+(\d+) x ([\d.]+) us = ([\d.]+) us")
TOTAL = re.compile(r"^Total time: ([\d.]+) us")


def sections(path):
    out, cur = [], None
    for ln in open(path, encoding="utf-8", errors="replace"):
        ln = ln.rstrip("\n")
        if ln.startswith("Vulkan Timings:"):
            cur = []
            out.append(cur)
        elif TOTAL.match(ln):
            cur = None
        elif cur is not None:
            m = LINE.match(ln)
            if m:
                cur.append((m.group(1).strip(), int(m.group(2)), float(m.group(4))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--section", default="last")
    a = ap.parse_args()
    secs = sections(a.log)
    print("sections: %d  (ops per section: %s)" % (len(secs), [len(s) for s in secs]))
    pick = []
    if a.section == "last":
        pick = [len(secs) - 1]
    else:
        pick = [int(x) for x in a.section.split(",")]
    for si in pick:
        ops = secs[si]
        print("\n=== section %d ===" % si)
        tot = sum(o[2] for o in ops)
        agg = {}
        for name, calls, us in ops:
            base = name.split()[0]
            e = agg.setdefault(base, [0, 0.0, []])
            e[0] += calls
            e[1] += us
            e[2].append((name, calls, us))
        for base, (calls, us, detail) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
            print("%-16s %9.1f us  %5d calls  %5.1f%%" % (base, us, calls, 100 * us / tot))
            for name, c, u in sorted(detail, key=lambda d: -d[2])[:3]:
                print("      %-52s %d x %8.1f = %9.1f us" % (name, c, u / max(1, c), u))
        print("%-16s %9.1f us" % ("TOTAL", tot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
