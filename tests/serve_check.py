# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Contract check for the resident HTTP service (docs/API.md).

Two modes, because the contract makes different promises in each:

  default          numerically equivalent, NOT bit-reproducible (the tensor-core matmul
                   reduction order drifts between runs), so two identical requests are
                   compared by cosine, not by bytes.
  deterministic    --deterministic routes through the conservative matmul path, where
                   two identical requests must be bit-identical. That is the assertion
                   a regression test can rely on.

Also measures request #2/#3 against #1: the whole reason for a resident service is that
model load + backend init are paid once.

  python tests/serve_check.py --port 7701 --mode default
  python tests/serve_check.py --port 7702 --mode deterministic
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def call(base, method, path, body=None, timeout=1800):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(base + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def synth_request(steps, tag):
    return {
        "api": "svs/v1",
        "prompt": {"audio": "build/ref2_new/prompt_24k.wav",
                   "meta": "build/ref2_new/prompt_meta.json"},
        "target": {"meta": "build/ref2_new/target_meta.json"},
        "params": {"steps": steps, "cfg": 3.0, "control": "score", "cache": False},
        "noise": {"path": "build/ref2_new/noise.npy"},
        "output": {"wav": "build/serve_%s.wav" % tag, "mel": "build/serve_%s.f32" % tag},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7701)
    ap.add_argument("--mode", choices=("default", "deterministic"), default="default")
    a = ap.parse_args()
    base = "http://127.0.0.1:%d" % a.port
    ok = True

    print("== %s mode (port %d) ==" % (a.mode, a.port))
    st, health = call(base, "GET", "/v1/health")
    print("[health] %d %s deterministic=%s"
          % (st, health.get("api"), health.get("deterministic")))
    if st != 200 or not health.get("ok"):
        print("FAIL: health"); ok = False
    if health.get("abi_version") != 1:
        print("FAIL: abi_version"); ok = False

    if a.mode == "default":
        st, b = call(base, "POST", "/v1/synthesize", {"api": "svs/v1"})
        print("[err missing]  %d %s" % (st, b.get("error", {}).get("code")))
        ok &= (st == 400)
        st, b = call(base, "POST", "/v1/synthesize", {"api": "svs/v2"})
        print("[err api]      %d %s" % (st, b.get("error", {}).get("code")))
        ok &= (st == 415)
        st, b = call(base, "POST", "/v1/synthesize", {
            "api": "svs/v1",
            "prompt": {"audio": "../etc/passwd", "meta": "build/ref2_new/prompt_meta.json"},
            "target": {"meta": "build/ref2_new/target_meta.json"},
            "output": {"wav": "build/x.wav"}})
        print("[err escape]   %d %s" % (st, b.get("error", {}).get("code")))
        ok &= (st == 403)
        st, b = call(base, "GET", "/v1/nope")
        print("[err route]    %d %s" % (st, b.get("error", {}).get("code")))
        ok &= (st == 404)

    steps = 32 if a.mode == "default" else 6
    times = []
    for i in (1, 2):
        st, body = call(base, "POST", "/v1/synthesize", synth_request(steps, "%s%d" % (a.mode, i)))
        if st != 200 or not body.get("ok"):
            print("FAIL: synthesize -> %d %s" % (st, json.dumps(body)[:400]))
            return 1
        res = body["result"]
        t = res["timings_ms"]
        times.append(t["total"])
        print("[synth #%d] %d steps frames=%s samples=%d  cond=%.0f denoise=%.0f voc=%.0f total=%.0f ms"
              % (i, steps, res["frames"]["target"], res["wav"]["samples"],
                 t["conditioning"], t["denoise"], t["vocoder"], t["total"]))
        if res["frames"]["target"] != 2547:
            print("FAIL: target frames"); ok = False
        if res["wav"]["samples"] != res["frames"]["target"] * 480:
            print("FAIL: samples != frames*480"); ok = False

    if len(times) == 2 and times[0] > 0:
        print("[warm] request #2 total is %.2fx #1 (%.0f -> %.0f ms); model load and "
              "first-shape shader compiles are paid once, so watch conditioning "
              "rather than denoise, which is dominated by thermal drift"
              % (times[0] / times[1], times[0], times[1]))

    import numpy as np
    import soundfile as sf

    # Compare the *mel*, not the waveform. Waveform cosine is phase-sensitive: a
    # fraction of a percent of spectral drift can drop it to ~0.96 while the model
    # output is essentially identical. The mel is the thing the sampler actually
    # produces, so it is the honest measure of "same input, same result".
    def load_mel(tag):
        return np.fromfile(os.path.join(ROOT, "build", "serve_%s.f32" % tag), dtype=np.float32)

    m1, m2 = load_mel(a.mode + "1"), load_mel(a.mode + "2")
    w1 = sf.read(os.path.join(ROOT, "build", "serve_%s1.wav" % a.mode), dtype="float32")[0]
    w2 = sf.read(os.path.join(ROOT, "build", "serve_%s2.wav" % a.mode), dtype="float32")[0]

    mel_identical = len(m1) == len(m2) and np.array_equal(m1, m2)
    mel_cos = float(np.dot(m1, m2) / (np.linalg.norm(m1) * np.linalg.norm(m2)))
    wav_cos = float(np.dot(w1, w2) / (np.linalg.norm(w1) * np.linalg.norm(w2)))
    print("[reproducibility] mel: bit_identical=%s cos=%.9f | waveform cos=%.6f (phase-sensitive)"
          % (mel_identical, mel_cos, wav_cos))

    if a.mode == "deterministic":
        if not (mel_identical and len(w1) == len(w2) and np.array_equal(w1, w2)):
            print("FAIL: deterministic mode must be bit-identical between identical requests")
            ok = False
    else:
        if mel_cos < 0.999:
            print("FAIL: default mode should be numerically equivalent (mel cos >= 0.999)")
            ok = False

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
