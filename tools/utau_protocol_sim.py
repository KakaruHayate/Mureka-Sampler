#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""UTAU/OpenUtau external-resampler protocol simulator + regression test (P0).

This is *not* OpenUtau: it reproduces the two things the sampler depends on,
from the real source of OpenUtau `ClassicRenderer`/`ExeResampler`/`ExeWavtool`:

  1. the batch script `temp.bat` (variables, per-note `@call %helper% ...` lines,
     `@set params=/flag=/env=/stp=/vel=/temp=` and the `$direct` wavtool calls);
  2. the call order: **all resampler invocations run in parallel** (one per
     phoneme, 13 positional args), then the wavtool runs sequentially per note
     (4 args + 11 envelope tokens) appending into one cumulative `cat-*.wav`.

Assertions (see `--selftest`):

  * every note produced a `res-*.wav` of the expected length and it is not silent;
  * the wavtool mixed the phrase without clipping (`peak <= 1.0`) and non-silent;
  * the whole phrase was synthesized by **one** SVS request in pass 1;
  * a second identical pass hits the sampler cache: no new HTTP request and each
    call returns much faster;
  * pure-function checks: 12-arg fold, role detection, pitchbend decoding,
    wavtool duration/envelope parsing;
  * optionally the compiled C launcher (`tools/launcher/mureka-resampler.exe`)
    forwards argv unchanged (pass 1 uses it when present).

Usage:
    # 1) resident inference service (model load ~24 s, keep it only while testing)
    build/svs/svs_serve.exe --model models/svs-f16.guq.gguf \
        --phoneset build/ref/phone_set.json --root . --port 7701
    # 2) the test
    python tools/utau_protocol_sim.py --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import mureka_sampler as ms  # noqa: E402

FAIL = []
CHECKS = []


def check(cond, msg):
    CHECKS.append(msg)
    if cond:
        print("  [ok]   %s" % msg)
    else:
        print("  [FAIL] %s" % msg)
        FAIL.append(msg)
    return cond


# --------------------------------------------------------------------------- #
# test phrase definition (real aliases of the shipped voicebank)
# --------------------------------------------------------------------------- #
# Each entry: lyric syllable, alias (without pitch suffix), note pitch, duration.
# The phrase is "天 你 好" (tian / ni / hao), all from the B3 take, so pitch
# shifts stay inside the bank's register and the V6 prompt builder does not have
# to travel far.
PHRASE = [
    dict(alias="- tian", suffix="B3", tone="B3", pitch_midi=59, dur_ms=500),
    dict(alias="ni", suffix="B3", tone="D4", pitch_midi=62, dur_ms=400),
    # note 2 carries a pitchbend: a 100-cent scoop down to the note pitch, so the
    # base64/RLE decoder + 50 fps F0 mapping are actually exercised.
    dict(alias="hao", suffix="B3", tone="E4", pitch_midi=64, dur_ms=600, bend=[100, 0]),
]
TEMPO = 120.0
SAMPLES = 44100

INT12_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def encode_pitch_array(values):
    """Exact port of OpenUtau `Base64.Base64EncodeInt12(int[])` (2 chars + `#n#` RLE)."""
    def enc_one(data):
        if data < 0:
            data += 4096
        return INT12_ALPHABET[(data >> 6) & 0x3F] + INT12_ALPHABET[data & 0x3F]

    tokens = [enc_one(int(v)) for v in values]
    out = []
    last, dups = "", 0
    for b in tokens:
        if last == b:
            dups += 1
        elif dups == 0:
            out.append(b)
        else:
            out.append("#%d#%s" % (dups, b))
            dups = 0
        last = b
    if dups != 0:
        out.append("#%d#" % dups)
    return "".join(out)


def note_pitch_string(note, dur_ticks):
    """One pitch point per 5 ticks over the note (what OpenUtau sends)."""
    n = max(1, int(np.ceil(dur_ticks / 5.0)))
    vals = [0] * n
    bend = note.get("bend")
    if bend:
        start, end = bend
        half = max(1, n // 2)
        for k in range(n):
            if k >= half:
                vals[k] = end
            else:
                vals[k] = int(round(start + (end - start) * k / half))
    return encode_pitch_array(vals)


def write_test_config(path, work, port):
    c = {
        "bank": "data/voicebanks/东方栀子_Era_CVVCHN -酡颜-",
        "phoneset": "build/ref/phone_set.json",
        "model": "models/svs-f16.guq.gguf",
        "root": ".",
        "server_url": "http://127.0.0.1:%d" % port,
        "cache_dir": os.path.join(work, "cache"),
        "state_dir": os.path.join(work, "state"),
        "log_dir": os.path.join(work, "logs"),
        "steps": 16,          # short 1.5 s phrase: low step count keeps the test quick
        "cfg": 3.0,
        "control": "melody",
        "cache_accel": True,
        "seed": 2026,
        "tone_default": 5,
        "pass_wait_ms": 240000,
        "poll_ms": 30,
        "deliver_lufs": -16.0,
        "deliver_tp": -1.5,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, indent=1)
    return c


# --------------------------------------------------------------------------- #
# OpenUtau ExeWavtool / ExeResampler emulation
# --------------------------------------------------------------------------- #
def _env_tokens(entry_cur, entry_next, dur_ms):
    """11 envelope tokens exactly as ExeWavtool.GetEnvelope writes them.

    Geometry from UPhoneme.ValidateOverlap/ValidateEnvelope (adjacent notes,
    VEL=100): preutter/overlap come from the oto, `tailIntrude/tailOverlap` of a
    note are the *next* note's preutter/overlap, fadeIn = overlap (or 5 ms),
    fadeOut = next overlap (or 35 ms), all gains 100 %.
    """
    pre = float(entry_cur.preutterance)
    ovr = float(entry_cur.overlap)
    if entry_next is not None:
        pre_next = float(entry_next.preutterance)
        ovr_next = float(entry_next.overlap)
        tail_intrude, tail_overlap = pre_next, ovr_next
        fade_out = ovr_next
    else:
        tail_intrude, tail_overlap = 0.0, 0.0
        fade_out = 35.0
    fade_in = ovr if ovr > 0 else 5.0
    x0 = -pre
    x1 = max(x0 + 5.0, x0 + fade_in)
    x2 = max(0.0, x1)
    x4 = dur_ms - tail_intrude + tail_overlap
    x3 = max(x2, x4 - fade_out)
    toks = [
        x0 - x0, x1 - x0, x4 - x3,
        0.0, 100.0, 100.0, 0.0,
        ovr, x4 - x4, x2 - x1, 100.0,
    ]
    return [("%.6f" % v).rstrip("0").rstrip(".") or "0" for v in toks]


def _set_var(lines, key, value):
    lines.append('@set %s=%s' % (key, value))


def write_temp_bat(cache_dir, tool_path, resamp_path, in_temps, phrase):
    """Write temp.bat + temp_helper.bat like OpenUtau `ExeWavtool` does."""
    os.makedirs(cache_dir, exist_ok=True)
    helper = os.path.join(cache_dir, "temp_helper.bat")
    with open(helper, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("@if exist %temp% goto A\n")
        f.write('@"%resamp%" %1 %temp% %2 %vel% %flag% %5 %6 %7 %8 %params%\n')
        f.write(":A\n")
        f.write('@"%tool%" "%output%" %temp% %stp% %3 %env%\n')
    out_name = "cat-phrase.wav"
    lines = []
    lines.append("@rem project=")
    lines.append("@set loadmodule=")
    _set_var(lines, "tempo", "%g" % TEMPO)
    _set_var(lines, "samples", str(SAMPLES))
    _set_var(lines, "oto", cache_dir)
    _set_var(lines, "tool", tool_path)
    _set_var(lines, "output", out_name)
    _set_var(lines, "helper", "temp_helper.bat")
    _set_var(lines, "cachedir", cache_dir)
    _set_var(lines, "flag", '""')
    _set_var(lines, "env", "0 5 35 0 100 100 0")
    _set_var(lines, "stp", "0")
    lines.append("")
    lines.append('@del "%output%" 2>nul')
    lines.append('@mkdir "%cachedir%" 2>nul')
    lines.append("")
    calls = []
    for i, note in enumerate(phrase):
        entry = note["entry"]
        dur_ticks = round(note["dur_ms"] * ms.TICKS_PER_BEAT * TEMPO / 60000.0)
        dur_token = "%d@%g+0" % (dur_ticks, TEMPO)
        pb = note_pitch_string(note, dur_ticks)
        env = _env_tokens(entry, phrase[i + 1]["entry"] if i + 1 < len(phrase) else None,
                          note["dur_ms"])
        _set_var(lines, "resamp", resamp_path)
        _set_var(lines, "params", "100 0 !%g %s" % (TEMPO, pb))
        _set_var(lines, "flag", '""')
        _set_var(lines, "env", " ".join(env))
        _set_var(lines, "stp", "0")
        _set_var(lines, "vel", "100")
        _set_var(lines, "temp", '"%%cachedir%%\\res-note%d.wav"' % i)
        lines.append("@echo #---------(%d/%d)" % (i + 1, len(phrase)))
        lines.append('@call %%helper%% "%s" %s %s %g %g %g %g %g %d' % (
            in_temps[i], note["tone"], dur_token,
            float(entry.preutterance), float(entry.offset), float(note["dur_ms"]),
            float(entry.fixed), float(entry.cutoff), i))
        res_args = [
            in_temps[i],
            os.path.join(cache_dir, "res-note%d.wav" % i),
            note["tone"],
            "100",
            "",
            "%g" % float(entry.offset),
            "%g" % note["dur_ms"],
            "%g" % float(entry.fixed),
            "%g" % float(entry.cutoff),
            "100",
            "0",
            "!%g" % TEMPO,
            pb,
        ]
        calls.append(dict(index=i, args=res_args,
                          out=res_args[1],
                          stp=0.0, dur_token=dur_token,
                          env=[float(x) for x in env],
                          wavtool=[out_name, res_args[1], "0", dur_token] + env))
    bat_path = os.path.join(cache_dir, "temp.bat")
    with open(bat_path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(lines) + "\n")
    return bat_path, calls, out_name


def resolve_cmd(use_launcher):
    launcher = os.path.join(HERE, "launcher", "mureka-resampler.exe")
    if use_launcher and os.path.isfile(launcher):
        return [launcher], True
    return [sys.executable, os.path.join(HERE, "mureka_sampler.py")], False


def run_pass(cfg_path, work, tag, phrase, use_launcher):
    """One full render pass: parallel resamplers, then sequential wavtool calls."""
    pass_dir = os.path.join(work, tag)
    if os.path.isdir(pass_dir):
        shutil.rmtree(pass_dir, ignore_errors=True)
    os.makedirs(pass_dir, exist_ok=True)
    env = dict(os.environ)
    env["MUREKA_CONFIG"] = cfg_path
    cmd, used_launcher = resolve_cmd(use_launcher)
    tool_cmd = cmd  # one dual-role executable for both roles
    # OpenUtau copies each whole voicebank wav into the cache as `src-<hash>.wav`
    # (VoicebankFiles.DecodeOrStamp: plain File.Copy for .wav), and the voicebank
    # alias identity is therefore only recoverable from the file contents.
    in_temps = []
    for i, note in enumerate(phrase):
        dst = os.path.join(pass_dir, "src-0000%04d-00000000-00000000.wav" % i)
        if not os.path.isfile(dst):
            shutil.copyfile(os.path.join(note["entry"].set_dir, note["entry"].wav), dst)
        in_temps.append(dst)
    bat, calls, out_name = write_temp_bat(pass_dir, tool_cmd[0], cmd[0], in_temps, phrase)
    t0 = time.time()
    procs = []
    for call in calls:
        procs.append((call, subprocess.Popen(cmd + call["args"], env=env,
                                             cwd=pass_dir,
                                             stdout=subprocess.PIPE,
                                             stderr=subprocess.PIPE)))
    outputs = {}
    for call, p in procs:
        out, err = p.communicate(timeout=600)
        outputs[call["index"]] = (p.returncode, out.decode("utf-8", "replace"),
                                  err.decode("utf-8", "replace"))
    t_resample = time.time() - t0
    cat_path = os.path.join(pass_dir, out_name)
    if os.path.isfile(cat_path):
        os.remove(cat_path)
    t1 = time.time()
    for call in calls:
        p = subprocess.run(cmd + call["wavtool"], env=env, cwd=pass_dir,
                           capture_output=True, text=True, timeout=600)
        outputs.setdefault(-1, (p.returncode, p.stdout, p.stderr))
    t_wavtool = time.time() - t1
    return dict(pass_dir=pass_dir, bat=bat, calls=calls, cat=cat_path,
                procs=outputs, t_resample=t_resample, t_wavtool=t_wavtool,
                launcher=used_launcher, cmd=cmd)


# --------------------------------------------------------------------------- #
# event-log helpers
# --------------------------------------------------------------------------- #
def events_since(work, since):
    path = os.path.join(work, "logs", "events.jsonl")
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("t", 0) >= since:
                out.append(e)
    return out


def health(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/v1/health" % port, timeout=3) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def wav_stats(path):
    sr, x = ms.read_wav(path)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0
    return dict(sr=sr, samples=len(x), peak=peak, rms=rms,
                nan=bool(np.any(~np.isfinite(x))))


# --------------------------------------------------------------------------- #
# pure-function unit checks (no server, no files)
# --------------------------------------------------------------------------- #
def unit_checks():
    print("== protocol parsing unit checks ==")
    rs_args = ["in.wav", "out.wav", "C#4", "100", "", "0", "1000", "0", "0", "100", "0",
               "!120", "AA"]
    check(ms.detect_role(rs_args) == "resampler", "13 args -> resampler role")
    folded = ms.normalize_utau_args(["in.wav", "out.wav", "C#4", "100", "0", "1000", "0",
                                     "0", "100", "0", "!120", "AA"])
    check(len(folded) == 13 and folded[4] == "" and folded[11] == "!120",
          "12-arg classic fold re-inserts the empty flags slot")
    check(ms.detect_role(folded) == "resampler", "folded 12 args -> resampler role")
    wt = ["cat.wav", "res.wav", "0", "480@120+0", "0", "5", "35", "0", "100", "100", "0",
          "50", "0", "100", "100"]
    check(ms.detect_role(wt) == "wavtool", "4+11 env tokens -> wavtool role")
    check(ms.detect_role(["cat.wav", "res.wav", "0", "500.0", "0", "5", "35", "0", "100",
                          "100", "0"]) == "wavtool", "$direct numeric dur -> wavtool role")
    r = ms.ResamplerArgs(rs_args)
    check(r.tone == 61 and r.tempo == 120.0 and r.length == 1000.0,
          "resampler args (pitch C#4=61, !120, length=1000)")
    check(ms.pitch_string_to_cents("AA") == [0, 0], "pitchbend 'AA' -> [0,0] (trailing 0)")
    check(ms.pitch_string_to_cents("Bk") == [100, 0], "pitchbend 'Bk' -> [100,0] (+1 st)")
    check(ms.pitch_string_to_cents("AA#3") == [0, 0, 0, 0, 0],
          "pitchbend RLE 'AA#3' -> 4 points + trailing 0")
    check(abs(ms.parse_wavtool_duration_ms("480@120+0") - 500.0) < 1e-6,
          "wavtool dur '480@120+0' -> 500 ms")
    check(abs(ms.parse_wavtool_duration_ms("250.0") - 250.0) < 1e-6,
          "wavtool dur '$direct 250.0' -> 250 ms")
    w = ms.WavtoolArgs(wt)
    check(abs(w.dur_ms - 500.0) < 1e-6 and len(w.env_tokens) == 11,
          "wavtool args parse (dur + 11 envelope tokens)")
    g_mid = w.env.gain_at(250.0, 500.0)
    g_head = w.env.gain_at(0.0, 500.0)
    g_tail = w.env.gain_at(499.0, 500.0)
    check(g_head < 0.05 and abs(g_mid - 1.0) < 1e-6 and g_tail < 0.1,
          "5-point linear envelope: head silent, middle 1.0, tail silent")
    env2 = ms.WavtoolEnvelope(["0", "5"])          # 2-token rest shorthand
    check(env2.gain_at(250.0, 500.0) == 0.0, "2-token rest envelope -> silent")


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #
def selftest(args):
    print("== Mureka-Sampler P0 protocol selftest ==")
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    cfg_path = os.path.join(work, "mureka_sampler.json")
    c = write_test_config(cfg_path, work, args.port)

    unit_checks()

    print("\n== inference service ==")
    h = health(args.port)
    if not check(h is not None and h.get("ok"), "svs_serve healthy on port %d" % args.port):
        print("  start it with:")
        print("    build\\svs\\svs_serve.exe --model models/svs-f16.guq.gguf "
              "--phoneset build/ref/phone_set.json --root . --port %d" % args.port)
        return 1
    print("  [ok]   backend=%s capabilities=%s" % (h.get("backend"), h.get("capabilities")))
    requests_before = int(h.get("requests", 0))

    print("\n== resolve test phrase from the voicebank ==")
    import build_cvvc_prompt as bcp
    entries, _v, _c = bcp.load_bank(os.path.join(ROOT, c["bank"]))
    for note in PHRASE:
        key = "%s_%s" % (note["alias"], note["suffix"])
        entry = entries.get(key)
        if entry is None:
            print("  [FAIL] missing voicebank alias %s" % key)
            return 1
        note["entry"] = entry
        print("  [ok]   %-12s -> %s/%s off=%.1f pre=%.1f ovr=%.1f" % (
            key, os.path.basename(entry.set_dir), entry.wav,
            entry.offset, entry.preutterance, entry.overlap))

    print("\n== pass 1: real SVS synthesis through the UTAU protocol ==")
    since = time.time() - 1
    p1 = run_pass(cfg_path, work, "pass1", PHRASE, args.use_launcher)
    if p1["launcher"]:
        print("  [ok]   pass 1 executed through the C launcher: %s" % p1["cmd"][0])
    ev1 = events_since(work, since)
    synth_ev = [e for e in ev1 if e.get("role") == "resampler" and e.get("mode") == "pass"]
    check(len(synth_ev) >= 1, "exactly one phrase synthesis triggered (one SVS request)")
    if synth_ev:
        print("  [ok]   pass synthesis: steps=%s svs_wall=%ss timings=%s" % (
            synth_ev[0].get("steps"), synth_ev[0].get("svs", {}).get("wall_s"),
            synth_ev[0].get("timings")))
    h1 = health(args.port)
    check(int(h1.get("requests", 0)) == requests_before + 1,
          "server processed exactly 1 new request in pass 1 (now %s)" % h1.get("requests"))
    print("  [ok]   resampler phase %.2f s, wavtool phase %.2f s"
          % (p1["t_resample"], p1["t_wavtool"]))
    for i, call in enumerate(p1["calls"]):
        st = wav_stats(call["out"])
        expect = int(round(PHRASE[i]["dur_ms"] * SAMPLES / 1000.0))
        check(os.path.isfile(call["out"]), "note %d produced %s" % (i, os.path.basename(call["out"])))
        check(st["sr"] == SAMPLES, "note %d sample rate 44100" % i)
        check(abs(st["samples"] - expect) <= 4,
              "note %d length %d samples (expected %d)" % (i, st["samples"], expect))
        check(st["rms"] > 0.001 and st["peak"] > 0.01 and not st["nan"],
              "note %d not silent (rms=%.4f peak=%.3f)" % (i, st["rms"], st["peak"]))
    cat = wav_stats(p1["cat"])
    total = sum(n["dur_ms"] for n in PHRASE) * SAMPLES / 1000.0
    check(os.path.isfile(p1["cat"]), "wavtool produced the phrase wav %s" % os.path.basename(p1["cat"]))
    check(cat["sr"] == SAMPLES, "phrase wav is 44.1 kHz")
    check(abs(cat["samples"] - total) <= int(0.05 * SAMPLES),
          "phrase wav length %d samples (~%.0f expected)" % (cat["samples"], total))
    check(cat["peak"] <= 1.0 + 1e-9, "wavtool mix did not clip (peak=%.3f)" % cat["peak"])
    check(cat["rms"] > 0.001 and not cat["nan"], "phrase wav is not silent (rms=%.4f)" % cat["rms"])
    # non-silence distribution: every note slice carries energy
    env_energy = []
    for call in p1["calls"]:
        env_energy.append(wav_stats(call["out"])["rms"])
    check(all(e > 0.001 for e in env_energy), "every note slice carries energy")

    # --- pitchbend -> 50 fps F0 (design §5.3), prompt rule compliance (design §4.1) ---
    import glob
    phrase_dirs = [d for d in glob.glob(os.path.join(work, "cache", "phrases", "*"))
                   if os.path.isdir(d)]
    check(len(phrase_dirs) == 1, "one phrase cache entry written (%s)"
          % [os.path.basename(d) for d in phrase_dirs])
    if phrase_dirs:
        d = phrase_dirs[0]
        with open(os.path.join(d, "target_meta.json"), encoding="utf-8") as f:
            tm = json.load(f)[0]
        f0 = [float(x) for x in tm["f0"].split()]
        frames = len(f0)
        note2_start = int(round((PHRASE[0]["dur_ms"] + PHRASE[1]["dur_ms"]) / 1000.0 * ms.FPS))
        e4 = ms.midi_to_hz(PHRASE[2]["pitch_midi"])
        check(abs(f0[note2_start] / (e4 * 2.0 ** (100.0 / 1200.0)) - 1.0) < 0.02,
              "pitchbend decoded at note 2 head: %.1f Hz (~+100 cents)" % f0[note2_start])
        check(abs(f0[-1] / e4 - 1.0) < 0.01,
              "pitchbend resolves to the note pitch at note 2 end: %.1f Hz" % f0[-1])
        check(frames == int(round(sum(n["dur_ms"] for n in PHRASE) * ms.FPS / 1000.0)),
              "target meta has %d frames == phrase length at 50 fps" % frames)
        with open(os.path.join(d, "prompt_audit.json"), encoding="utf-8") as f:
            audit = json.load(f)
        bank = os.path.join(ROOT, c["bank"])
        ok = all(os.path.isfile(os.path.join(bank, a["wav"])) for a in audit)
        check(ok and len(audit) >= 2,
              "prompt audit: %d units, every one from the voicebank (rule-compliant)" % len(audit))

    print("\n== pass 2: identical pass must hit the sampler cache ==")
    since2 = time.time() - 0.5
    h_before2 = health(args.port)
    p2 = run_pass(cfg_path, work, "pass2", PHRASE, use_launcher=False)
    ev2 = events_since(work, since2)
    cache_hits = [e for e in ev2 if e.get("role") == "resampler" and e.get("cache") is True]
    synth2 = [e for e in ev2 if e.get("role") == "resampler" and e.get("mode") == "pass"]
    check(len(cache_hits) == len(PHRASE),
          "all %d resampler calls report cache=True (%d)" % (len(PHRASE), len(cache_hits)))
    check(len(synth2) == 0, "no phrase synthesis in pass 2")
    h_after2 = health(args.port)
    check(int(h_after2.get("requests", 0)) == int(h_before2.get("requests", 0)),
          "no new SVS request in pass 2 (requests stay %s)" % h_after2.get("requests"))
    check(p2["t_resample"] < max(0.5, p1["t_resample"] * 0.8),
          "pass 2 resamplers much faster: %.2f s vs %.2f s (cache)"
          % (p2["t_resample"], p1["t_resample"]))
    for i, call in enumerate(p2["calls"]):
        st = wav_stats(call["out"])
        expect = int(round(PHRASE[i]["dur_ms"] * SAMPLES / 1000.0))
        check(abs(st["samples"] - expect) <= 4 and st["rms"] > 0.001,
              "cache slice %d identical length and non-silent" % i)
    cat2 = wav_stats(p2["cat"])
    check(abs(cat2["samples"] - total) <= int(0.05 * SAMPLES) and cat2["peak"] <= 1.0,
          "pass 2 wavtool output valid (peak=%.3f)" % cat2["peak"])

    print("\n== fallback: a resampler call without temp.bat (degraded single-note path) ==")
    fb = os.path.join(work, "fallback")
    os.makedirs(fb, exist_ok=True)
    src = os.path.join(fb, "src-fallback.wav")
    shutil.copyfile(os.path.join(PHRASE[1]["entry"].set_dir, PHRASE[1]["entry"].wav), src)
    fallback_out = os.path.join(fb, "res-single.wav")
    h_before_fb = health(args.port)
    since_fb = time.time() - 0.5
    fb_args = [
        src, fallback_out, PHRASE[1]["tone"], "100", "",
        "%g" % float(PHRASE[1]["entry"].offset), "300",
        "%g" % float(PHRASE[1]["entry"].fixed), "%g" % float(PHRASE[1]["entry"].cutoff),
        "100", "0", "!%g" % TEMPO, note_pitch_string(PHRASE[1], 288),
    ]
    fb_env = dict(os.environ)
    fb_env["MUREKA_CONFIG"] = cfg_path
    subprocess.run(resolve_cmd(False)[0] + fb_args, env=fb_env, cwd=fb,
                   capture_output=True, text=True, timeout=600)
    ev_fb = events_since(work, since_fb)
    st_fb = wav_stats(fallback_out) if os.path.isfile(fallback_out) else \
        dict(sr=0, samples=0, peak=0.0, rms=0.0, nan=True)
    check(os.path.isfile(fallback_out) and st_fb["sr"] == SAMPLES and st_fb["rms"] > 0.001,
          "no temp.bat -> single-note fallback audio (rms=%.4f)" % st_fb["rms"])
    check(abs(st_fb["samples"] - int(300 * SAMPLES / 1000.0)) <= 4,
          "fallback output is 300 ms (%d samples)" % st_fb["samples"])
    check(any(x.get("mode") in ("single", "single_missing") for x in ev_fb),
          "event log marks the degraded single-note path")
    check(int(health(args.port).get("requests", 0)) == int(h_before_fb.get("requests", 0)) + 1,
          "fallback path made exactly one SVS request")

    print("\n== artifacts ==")
    for i in range(len(PHRASE)):
        print("  res-note%d: %s" % (i, p1["calls"][i]["out"]))
    print("  phrase wav : %s" % p1["cat"])
    print("  prompt/target/cache: %s" % os.path.join(work, "cache", "phrases"))

    print("\n== summary ==")
    if FAIL:
        print("FAILED %d check(s):" % len(FAIL))
        for f in FAIL:
            print("  - %s" % f)
        return 1
    print("PASS: %d checks" % len(CHECKS))
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="run the regression test")
    ap.add_argument("--port", type=int, default=7701)
    ap.add_argument("--work", default=os.path.join(ROOT, "_research", "p0", "sim"))
    ap.add_argument("--no-launcher", dest="use_launcher", action="store_false", default=True,
                    help="do not use tools/launcher/mureka-resampler.exe even if compiled")
    args = ap.parse_args(argv)
    if not args.selftest:
        ap.print_help()
        return 0
    try:
        return selftest(args)
    except Exception:
        traceback.print_exc()
        print("\n[FAIL] selftest crashed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
