# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""ggml/SVS benchmark: cache on vs off, per-stage time, peak VRAM, wav, RTF.

RTF convention (per request): 1x means wall time == generated audio + reference
audio. speedup = total_audio / wall.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

# The SoulX-Singer checkout is external: it holds the weights and the example assets
# this repository does not redistribute. Point SOULX_SINGER_DIR at it.
REPO = os.environ.get("SOULX_SINGER_DIR", "")
if not REPO:
    raise SystemExit("set SOULX_SINGER_DIR to a SoulX-Singer checkout")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "svs", "svs_cli.exe")
MODEL = os.path.join(ROOT, "models", "svs-f16c.guq.gguf")
SX = REPO
OUT = os.path.join(ROOT, "build", "bench")

ARGS = [
    "--model", MODEL,
    "--phoneset", os.path.join(SX, "soulxsinger", "utils", "phoneme", "phone_set.json"),
    "--prompt-meta", os.path.join(SX, "example", "audio", "zh_prompt.json"),
    "--target-meta", os.path.join(SX, "example", "audio", "music.json"),
    "--prompt-wav", os.path.join(OUT, "zh_prompt_24k.wav"),
    "--backend", "Vulkan0",
    "--stage", "full",
    "--noise", os.path.join(ROOT, "build", "ref2", "noise.npy"),
    "--steps", "32",
    "--cfg", "3",
]

STAGE = {
    "backend": re.compile(r"backend init: ([\d.]+) ms"),
    "load": re.compile(r"model loaded in ([\d.]+) ms"),
    "score": re.compile(r"\] score: ([\d.]+) ms"),
    "mel": re.compile(r"\] mel: ([\d.]+) ms"),
    "conditioning": re.compile(r"conditioning: ([\d.]+) ms"),
    "denoise": re.compile(r"denoise: \d+ steps in ([\d.]+) ms"),
    "vocos": re.compile(r"vocos: ([\d.]+) ms, (\d+) samples"),
    "total": re.compile(r"\] total: ([\d.]+) ms"),
    "hits": re.compile(r"full=(\d+) cached=(\d+)"),
}


def gpu_mem_mb():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout.strip().split("\n")[0]
        return int(o)
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = False

    def run(self):
        while not self.stop:
            m = gpu_mem_mb()
            if m:
                self.peak = max(self.peak, m)
            time.sleep(0.05)


def one_run(extra, wav_path, log_path):
    base = gpu_mem_mb() or 0
    s = Sampler()
    s.start()
    t0 = time.perf_counter()
    r = subprocess.run([EXE] + ARGS + extra + ["--out", wav_path],
                       capture_output=True, text=True, errors="replace")
    wall = time.perf_counter() - t0
    s.stop = True
    s.join()
    open(log_path, "w", encoding="utf-8").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit("ggml run failed:\n" + (r.stdout + r.stderr)[-3000:])
    d = {"wall_s": wall, "vram_base_mb": base, "vram_peak_mb": s.peak}
    for k, rx in STAGE.items():
        m = rx.search(r.stdout)
        if not m:
            continue
        if k == "vocos":
            d["vocos_ms"] = float(m.group(1))
            d["out_samples"] = int(m.group(2))
        elif k == "hits":
            f, c = int(m.group(1)), int(m.group(2))
            d["full_steps"], d["cached_steps"] = f, c
            d["hit_pct"] = 100.0 * c / max(1, f + c)
        else:
            d[k + "_ms"] = float(m.group(1))
    return d


def summarize(runs, prompt_dur):
    med = lambda k: statistics.median([r[k] for r in runs if k in r])
    out_dur = runs[0]["out_samples"] / 24000.0
    total_audio = out_dur + prompt_dur
    wall = statistics.median([r["wall_s"] for r in runs])
    stage_keys = ["backend_ms", "load_ms", "score_ms", "mel_ms", "conditioning_ms",
                  "denoise_ms", "vocos_ms", "total_ms"]
    res = {k: med(k) for k in stage_keys if any(k in r for r in runs)}
    res.update({
        "runs": len(runs),
        "wall_s": wall,
        "vram_peak_mb": max(r["vram_peak_mb"] for r in runs),
        "vram_base_mb": runs[0]["vram_base_mb"],
        "out_dur_s": out_dur,
        "prompt_dur_s": prompt_dur,
        "audio_total_s": total_audio,
        "rtf": wall / total_audio,
        "speedup_x": total_audio / wall,
        "hit_pct": runs[0].get("hit_pct"),
        "full_steps": runs[0].get("full_steps"),
        "cached_steps": runs[0].get("cached_steps"),
    })
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--prompt-dur", type=float, default=256512 / 24000.0)
    ap.add_argument("--out", default=os.path.join(OUT, "ggml_results.json"))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    out = {}
    configs = [("cache_off", []), ("cache_on", ["--cache"])]
    runs = {tag: [] for tag, _ in configs}
    # Interleave the configs: this box throttles under sustained load, so running
    # one config to completion and then the other biases whichever goes second.
    for i in range(a.reps):
        for tag, extra in configs:
            wav = os.path.join(OUT, "ggml_%s_r%d.wav" % (tag, i))
            d = one_run(extra, wav, os.path.join(OUT, "ggml_%s_r%d.log" % (tag, i)))
            runs[tag].append(d)
            print("  rep%d %-9s wall %.2fs denoise %.0f ms vocos %.0f ms hits %s"
                  % (i, tag, d["wall_s"], d.get("denoise_ms", 0), d.get("vocos_ms", 0),
                     d.get("hit_pct")), flush=True)
    for tag, _ in configs:
        out[tag] = summarize(runs[tag], a.prompt_dur)
        out[tag]["runs_list"] = [{"wall_s": r["wall_s"], "denoise_ms": r.get("denoise_ms")}
                                 for r in runs[tag]]
        print(json.dumps({k: v for k, v in out[tag].items() if k != "runs_list"}, indent=2), flush=True)

    json.dump(out, open(a.out, "w"), indent=2)
    print("\nwrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
