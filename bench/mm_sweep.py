# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Sweep ggml's matmul pipeline choice over the shapes this project actually runs.

Uses the probe overrides from patches/0002 (GGML_VK_FORCE_MATMUL_SIZE,
GGML_VK_FORCE_SPLIT_K). Two stages: which tile-size class, then which split_k.

Every configuration is measured in interleaved rounds and the minimum is kept: this GPU
ramps clocks hard, so a single sequential pass would let whichever config ran last look
better. Minimum is the right statistic for "how fast can this kernel go".

  python bench/mm_sweep.py --mm build/mm_pinned/mm_bench.exe --reps 20 --rounds 2
"""
import argparse
import os
import re
import subprocess
import sys

ROW = re.compile(r"^(?P<name>.+?)\s+(?P<gflops>[\d.]+)\s+(?P<ms>[\d.]+)\s*$")


def run(mm, reps, size, split_k):
    env = dict(os.environ)
    for key in ("GGML_VK_FORCE_MATMUL_SIZE", "GGML_VK_FORCE_SPLIT_K"):
        env.pop(key, None)
    if size:
        env["GGML_VK_FORCE_MATMUL_SIZE"] = size
    if split_k:
        env["GGML_VK_FORCE_SPLIT_K"] = str(split_k)
    # ggml builds shared libraries into <build>/bin next to the exe, which is not on
    # PATH by default; without this the process dies with STATUS_DLL_NOT_FOUND.
    extra = [os.path.join(os.path.dirname(os.path.abspath(mm)), "bin")]
    sdk = env.get("VULKAN_SDK")
    if sdk:
        extra.append(os.path.join(sdk, "Bin"))
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    r = subprocess.run([mm, "Vulkan0", str(reps)], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit("mm_bench failed (%s,%s):\n%s" % (size, split_k, r.stdout + r.stderr[-800:]))
    out = {}
    for line in r.stdout.splitlines():
        m = ROW.match(line)
        if m and "GFLOPS" not in line:
            out[m.group("name").strip()] = float(m.group("ms"))
    if not out:
        raise SystemExit("no rows parsed from:\n" + r.stdout[:800])
    return out


def sweep(mm, reps, rounds, configs, label):
    best = {}
    for _ in range(rounds):
        for cfg in configs:
            got = run(mm, reps, cfg[0], cfg[1])
            for name, ms in got.items():
                key = (name, cfg)
                if key not in best or ms < best[key]:
                    best[key] = ms
    names = sorted({k[0] for k in best})
    headers = [" ".join(str(p) for p in c if p) or "auto" for c in configs]
    print("\n== %s ==" % label)
    print("%-40s %s" % ("shape", " ".join("%9s" % h for h in headers)))
    for name in names:
        base = best.get((name, configs[0]))
        cells = []
        for cfg, h in zip(configs, headers):
            ms = best.get((name, cfg))
            if ms is None:
                cells.append("%9s" % "-")
                continue
            if base and cfg != configs[0]:
                rel = base / ms
                cells.append("%6.1f %+4.0f%%" % (ms, (rel - 1.0) * 100.0))
            else:
                cells.append("%9.1f" % ms)
        print("%-40s %s" % (name, " ".join(cells)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mm", default=os.path.join("build", "mm_pinned", "mm_bench.exe"))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()

    size_cfgs = [(None, None), ("l", None), ("m", None), ("s", None)]
    best = sweep(a.mm, a.reps, a.rounds, size_cfgs, "stage A: tile-size class (split_k auto)")
    # pick the class with the lowest total ms across shapes
    totals = {}
    for cfg in size_cfgs:
        vals = [v for (n, c), v in best.items() if c == cfg]
        totals[cfg] = sum(vals) if vals else float("inf")
    winner = min(totals, key=totals.get)
    print("\ntotal ms per class: " + ", ".join(
        "%s=%.1f" % (" ".join(str(p) for p in c if p) or "auto", t) for c, t in totals.items()))
    print("best class: %s" % (" ".join(str(p) for p in winner if p) or "auto"))

    split_cfgs = [(winner[0], None), (winner[0], 1), (winner[0], 2), (winner[0], 3)]
    sweep(a.mm, a.reps, a.rounds, split_cfgs,
          "stage B: split_k with class '%s'" % (winner[0] or "auto"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
