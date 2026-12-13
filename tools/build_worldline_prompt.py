#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Build a reference take by *classically rendering* the score with WORLD (Worldline).

Instead of our own crossfade assembly, this runs the same kind of coarse render a
UTAU sampler would: pick the sample the CVVC phonemizer picks for each note,
time-stretch + transpose it with OpenUtau's Worldline vocoder (WORLD analysis +
resynthesis with an explicit F0 contour), and lay the notes on the target
timeline.  Consequences:

  * the prompt is exactly as long as the generated audio (`frames * 480` samples),
    so prompt/target F0 curves line up frame by frame;
  * pitch and duration are handled by WORLD, so formants do not move with
    transposition/stretching (no more "shifted down sounds male");
  * a `note_type == 3` continuation is **not** sung again: it just lengthens the
    previous note (the user's "如果发现转音则不进行转音，直接按第一个音符拉到指定长度").

The prompt is still built only from the samples the phrase uses (the rule).

Usage:
    python tools/build_worldline_prompt.py --bank <voicebank> \
        --score build/ref/target_meta.json \
        --out-wav out/wl_prompt.wav --out-meta out/wl_prompt.json \
        [--audit-json out/wl_prompt.audit.json]
"""
import argparse
import json
import math
import os
import sys
import tempfile
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_prompt as bp            # noqa: E402
import build_cvvc_prompt as cv       # noqa: E402
import worldline as wl               # noqa: E402

SR = 24000
HOP = 480
FPS = SR // HOP


def resample_linear(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x.astype(np.float32)
    n = max(2, int(round(len(x) * sr_out / sr_in)))
    idx = np.linspace(0, len(x) - 1, n)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def hz(midi):
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def build(args):
    entries, vowels, consonants = cv.load_bank(args.bank)
    suffixes = {"B3": 59.195, "D#4": 63.133, "G#4": 68.203}
    if args.suffixes:
        suffixes = {}
        for kv in args.suffixes.split(","):
            k, v = kv.split(":")
            suffixes[k] = float(v)
    w = wl.Worldline(args.worldline_dll or None)

    seg = json.load(open(args.score, encoding="utf-8"))
    if isinstance(seg, list):
        seg = seg[0]
    toks = seg["phoneme"].split()
    durs = [float(x) for x in seg["duration"].split()]
    pitches = [int(x) for x in seg["note_pitch"].split()]
    types = [int(x) for x in seg["note_type"].split()]

    # ---- frame timeline (same naive sum as the runtime) ----
    acc = 0.0
    for d in durs:
        acc += d
    frames_total = int(acc * SR / HOP)
    bounds = [0]
    acc = 0.0
    for d in durs:
        acc += d
        bounds.append(min(frames_total, int(round(acc * SR / HOP))))
    bounds[-1] = frames_total

    # ---- slots: rest or note; type-3 continuations extend the previous note ----
    slots = []
    prev_note = None
    prev_vowel = None
    after_rest = True
    for i, tok in enumerate(toks):
        fr = bounds[i + 1] - bounds[i]
        if fr <= 0:
            continue
        if tok == "<SP>":
            slots.append(dict(kind="rest", frames=fr, token="<SP>"))
            prev_note = None
            prev_vowel = None
            after_rest = True
            continue
        if types[i] == 3 and prev_note is not None:
            prev_note["frames"] += fr          # 转音: just lengthen the previous note
            continue
        syl = cv.token_syllable(tok)
        if syl is None:
            slots.append(dict(kind="rest", frames=fr, token="<SP>"))
            continue
        v = vowels.get(syl, syl)
        c = consonants.get(syl, v)
        suffix = cv.suffix_for_pitch(pitches[i], suffixes)
        cv_alias = None
        vc_alias = None
        if after_rest or prev_vowel is None:
            for a in ("- %s" % syl, "%s -" % syl, syl):
                if cv.get(entries, a, suffix) is not None:
                    cv_alias = a
                    break
        else:
            for a in ("%s %s" % (prev_vowel, c), "%s %s" % (prev_vowel, v),
                      "%s %s" % (prev_vowel, syl)):
                if cv.get(entries, a, suffix) is not None:
                    vc_alias = a
                    break
            for a in (syl, "- %s" % syl, "%s -" % syl):
                if cv.get(entries, a, suffix) is not None:
                    cv_alias = a
                    break
        slot = dict(kind="note", frames=fr, token=tok, syllable=syl, vowel=v,
                    suffix=suffix, pitch=pitches[i], cv_alias=cv_alias,
                    vc_alias=vc_alias, first=(prev_vowel is None), start_frame=bounds[i])
        slots.append(slot)
        prev_note = slot
        prev_vowel = v
        after_rest = False

    # ---- render each note with worldline and lay it on the timeline ----
    total_samples = frames_total * HOP
    out = np.zeros(total_samples, dtype=np.float32)
    cache = {}
    tmpdir = tempfile.mkdtemp(prefix="mureka_wl_")
    audit = []
    xf = int(0.008 * SR)          # 8 ms crossfade between notes
    try:
        pos_frame = 0
        for s in slots:
            slot_samples = s["frames"] * HOP
            start = pos_frame * HOP
            pos_frame += s["frames"]
            if s["kind"] == "rest":
                continue
            cv_entry = cv.get(entries, s["cv_alias"], s["suffix"])
            if cv_entry is None:
                continue
            cvy, sr = cv.cv_body(cv_entry, cache, body_ms=args.cv_body_ms,
                                 first=s["first"] and not args.no_first_inhale_keep)
            tile = cvy
            if s["vc_alias"]:
                vc_entry = cv.get(entries, s["vc_alias"], s["suffix"])
                if vc_entry is not None:
                    vcy, sr = cv.vc_part(vc_entry, cache, max_ms=args.vc_max_ms)
                    if len(vcy) > 0:
                        tile = cv.xfade_concat_two(vcy, cvy, int(0.008 * sr))
                        audit.append(dict(kind="VC",
                                          alias="%s_%s" % (s["vc_alias"], s["suffix"]),
                                          wav=os.path.relpath(
                                              os.path.join(vc_entry.set_dir, vc_entry.wav), args.bank),
                                          offset_ms=round(vc_entry.offset, 1),
                                          preutter_ms=round(vc_entry.preutterance, 1),
                                          note=s["syllable"]))
            # resample the 44.1k tile to 24k, then WORLD-stretch/transpose it to
            # exactly this note's slot length.
            tile24 = resample_linear(tile, sr, SR)
            seg24 = w.resynthesize(tile24, SR, slot_samples, target_hz=hz(s["pitch"]))
            if start > 0 and xf > 0:
                a = out[start - xf:start]
                ramp = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                out[start - xf:start] = a * (1.0 - ramp) ** 0.5 + seg24[:xf] * ramp
                out[start:start + slot_samples - xf] = seg24[xf:]
            else:
                out[start:start + slot_samples] = seg24
            audit.append(dict(kind="CV", alias="%s_%s" % (s["cv_alias"], s["suffix"]),
                              wav=os.path.relpath(os.path.join(cv_entry.set_dir, cv_entry.wav),
                                                  args.bank),
                              offset_ms=round(cv_entry.offset, 1),
                              preutter_ms=round(cv_entry.preutterance, 1),
                              note=s["syllable"]))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    peak = float(np.abs(out).max())
    if peak > 1e-6:
        out *= 10.0 ** (-1.5 / 20.0) / peak
    os.makedirs(os.path.dirname(os.path.abspath(args.out_wav)), exist_ok=True)
    bp.write_wav(args.out_wav, SR, out)

    # ---- prompt meta: same timeline as the target (rests included, continuations
    # merged into their first note) ----
    durations = [s["frames"] / float(FPS) for s in slots]

    def cpp_sum_frames(ds):
        # the runtime parses the printed strings and sums left-to-right as doubles;
        # repr() is round-trip exact, so Python and C++ see the same doubles.
        vals = [float(repr(d)) for d in ds]
        total = 0.0
        for v in vals:
            total += v
        return int(total * SR / HOP)

    guard = 0
    frames_meta = cpp_sum_frames(durations)
    while frames_meta != frames_total and guard < 1000:
        durations[-1] += (frames_total - frames_meta) / float(FPS)
        frames_meta = cpp_sum_frames(durations)
        guard += 1
    if frames_meta != frames_total:
        raise SystemExit("meta frame count mismatch: %d != %d" % (frames_meta, frames_total))
    toks_out, pitches_out, types_out = [], [], []
    for s in slots:
        if s["kind"] == "rest":
            toks_out.append("<SP>")
            pitches_out.append(0)
            types_out.append("1")
        else:
            toks_out.append(s["token"])
            pitches_out.append(int(s["pitch"]))
            types_out.append("2")
    f0 = np.zeros(frames_total, dtype=np.float64)
    pos = 0
    for s in slots:
        if s["kind"] != "rest":
            f0[pos:pos + s["frames"]] = hz(s["pitch"])
        pos += s["frames"]
    meta = [{
        "index": "mureka_worldline_prompt",
        "language": "Mandarin",
        "time": [0, round(len(out) * 1000.0 / SR, 3)],
        "duration": " ".join(repr(d) for d in durations),
        "text": " ".join(t[3:] if t.startswith("zh_") else t for t in toks_out),
        "phoneme": " ".join(toks_out),
        "note_pitch": " ".join(str(p) for p in pitches_out),
        "note_type": " ".join(types_out),
        "f0": " ".join("%.1f" % x for x in f0),
    }]
    os.makedirs(os.path.dirname(os.path.abspath(args.out_meta)), exist_ok=True)
    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    if args.audit_json:
        with open(args.audit_json, "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False, indent=1)
    print("worldline prompt: %s  %.2fs  %d notes / %d slots  frames=%d  samples=%d" % (
        args.out_wav, len(out) / SR,
        sum(1 for s in slots if s["kind"] == "note"), len(slots), frames_total, len(out)))
    print("meta: %s" % args.out_meta)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--score", required=True, help="SoulX target meta json")
    ap.add_argument("--out-wav", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--audit-json", default="")
    ap.add_argument("--worldline-dll", default="")
    ap.add_argument("--suffixes", default="")
    ap.add_argument("--cv-body-ms", type=float, default=380.0)
    ap.add_argument("--vc-max-ms", type=float, default=280.0)
    ap.add_argument("--no-first-inhale-keep", action="store_true")
    args = ap.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
