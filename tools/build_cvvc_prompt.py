#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Build a SoulX-Singer prompt the way UTAU/OpenUtau actually renders a CVVC phrase.

The old `build_prompt.py` glued one `- syll` (phrase-initial CV) sample per note:
every syllable kept its phrase-initial inhale and its breathy tail, and the
VC/VV transition samples -- the entire point of a CVVC bank -- were never used.
This tool follows `OpenUtau.Plugin.Builtin/ChineseCVVCPhonemizer.cs` and the
bank's own `presamp.ini`:

    note i (not phrase-initial):
        [VC]   "{prevVowel} {consonantClass}"      e.g. "a xy"   (cv&vc / vc_ex)
               fallback "{prevVowel} {currVowel}"  e.g. "a ang"  (v v)
        [CV]   "{syllable}"                        e.g. "xiang"  (cv&vc)
               fallback "- {syllable}"             e.g. "- xiang" (only for phrase start)

    unit = crossfade(VC_tail -> CV_vowel_body)

so the prompt is a connected, breath-free phrase built *only* from the samples
the phrase uses (the "F1-like" rule).  Optional trailing silence and a JSON
audit of every alias/wav/offset used.

Usage:
    python tools/build_cvvc_prompt.py --score build/ref/target_meta.json \
        --out-wav out/p.wav --out-meta out/p.json [--pitch-mode target|natural] \
        [--max-sec N] [--audit-json out/p.audit.json]
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_prompt as bp  # noqa: E402
import loudness  # noqa: E402

SRC_SR = 44100
SR_OUT = 24000
HOP = 480
FPS = SR_OUT // HOP


# --------------------------------------------------------------------------- #
# voicebank: all sub-banks + presamp.ini
# --------------------------------------------------------------------------- #
def load_bank(bank):
    """Return (alias -> OtoEntry, presamp vowels, presamp consonants).

    Sub-bank priority: - cv (phrase-initial CV) < cv&vc (CV + VC) < vc_ex
    (extra VC) < v v (VV).  Later banks do not overwrite earlier ones.
    """
    prio = ["- cv", "cv&vc", "v v", "vc_ex", "v R"]
    entries = {}
    for name in prio:
        p = os.path.join(bank, name, "oto.ini")
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            continue
        for e in bp.parse_oto_file(p):
            entries.setdefault(e.alias, e)
    vowels, consonants = {}, {}
    ini = os.path.join(bank, "presamp.ini")
    if os.path.isfile(ini):
        raw = open(ini, "rb").read()
        text = None
        for enc in ("utf-8-sig", "utf-8", "gbk", "shift-jis"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        section = None
        for line in (text or "").splitlines():
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line.upper()
                continue
            parts = line.split("=")
            if section == "[VOWEL]" and len(parts) >= 3:
                vowel = parts[0]
                for s in parts[2].split(","):
                    if s.strip():
                        vowels[s.strip()] = vowel
            elif section == "[CONSONANT]" and len(parts) >= 3:
                cons = parts[0]
                for s in parts[1].split(","):
                    if s.strip():
                        consonants[s.strip()] = cons
        # [VOWEL] lines also define the vowels themselves (a=a=...)
        for line in (text or "").splitlines():
            if "=" in line:
                p = line.split("=")
                if len(p) == 3 and p[0] == p[1]:
                    vowels.setdefault(p[0].strip(), p[0].strip())
    return entries, vowels, consonants


def suffix_for_pitch(pitch, suffixes):
    return min(suffixes, key=lambda k: abs(suffixes[k] - pitch))


def get(entries, alias, suffix):
    return entries.get("%s_%s" % (alias, suffix))


# --------------------------------------------------------------------------- #
# region extraction
# --------------------------------------------------------------------------- #
def read_cached(cache, entry):
    key = os.path.join(entry.set_dir, entry.wav)
    if key not in cache:
        cache[key] = bp.read_wav(key)
    return cache[key]


def region_44k(entry, cache):
    """Raw sample region [offset, offset+|cutoff|] at 44.1 kHz, plus timing."""
    sr, x = read_cached(cache, entry)
    dur_ms = len(x) * 1000.0 / sr
    t0, t1 = bp.region_bounds(entry, dur_ms)
    i0 = max(0, min(int(round(t0 * sr / 1000.0)), len(x) - 1))
    i1 = max(i0 + 1, min(int(round(t1 * sr / 1000.0)), len(x)))
    return x[i0:i1].astype(np.float32), sr, entry.offset, entry.preutterance


def energy_onset(seg, sr, thresh_db=-30.0, lead_ms=12.0):
    """First sample index whose 10ms RMS exceeds -thresh_db rel. to the peak."""
    rms, w = bp.rms_frames(seg, sr, 10)
    if len(rms) == 0:
        return 0
    thr = float(rms.max()) * (10.0 ** (thresh_db / 20.0))
    above = np.nonzero(rms >= thr)[0]
    if len(above) == 0:
        return 0
    return max(0, int(above[0]) * w - int(lead_ms * sr / 1000.0))


def cv_body(entry, cache, body_ms=380.0, first=False, fade_in_ms=0.0, fade_out_ms=0.0,
            thresh_db=-30.0):
    """CV sample shaped as a vowel body (no fades; the phrase assembly crossfades).

    first=True keeps the consonant and trims the phrase-initial silence/inhale;
    otherwise we start at the vowel onset (the consonant came from the VC sample)
    and cut `body_ms` after it, which also removes the recorded breath tail.
    """
    seg, sr, offset_ms, pre_ms = region_44k(entry, cache)
    if first:
        start = energy_onset(seg, sr, thresh_db)
        onset = int(round(pre_ms * sr / 1000.0))
        onset = max(onset, start)
        end = min(len(seg), onset + int(body_ms * sr / 1000.0))
    else:
        onset = int(round(pre_ms * sr / 1000.0))
        start = onset
        end = min(len(seg), start + int(body_ms * sr / 1000.0))
    if end <= start + int(0.02 * sr):
        start = max(0, min(start, len(seg) - int(0.05 * sr)))
        end = min(len(seg), start + int(0.12 * sr))
    y = seg[start:end].astype(np.float32).copy()
    fi = min(len(y), int(fade_in_ms * sr / 1000.0))
    fo = min(len(y), int(fade_out_ms * sr / 1000.0))
    if fi:
        y[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo:
        y[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return y, sr


def vc_part(entry, cache, max_ms=280.0, thresh_db=-30.0):
    """VC / VV transition sample, *without* the previous-vowel prefix and fades.

    In this bank the VC alias layout is [prev vowel][consonant] and its
    preutterance marks the boundary: region = offset + preutterance is where the
    consonant (or, for VV, the next vowel onset) begins.  Taking from there
    avoids repeating the previous vowel (the previous unit already sings it),
    while still using the bank's real transition recording.
    """
    seg, sr, offset_ms, pre_ms = region_44k(entry, cache)
    start = int(round(pre_ms * sr / 1000.0))
    start = max(0, min(start, len(seg) - 1))
    if len(seg) - start < int(0.02 * sr):
        start = energy_onset(seg, sr, thresh_db)
    end = min(len(seg), start + int(max_ms * sr / 1000.0))
    return seg[start:end].astype(np.float32).copy(), sr


def vc_full(entry, cache):
    """Whole VC region [offset, offset+|cutoff|]: [prev vowel][consonant].

    The previous-vowel prefix is what the classic CVVC renderer overlaps with the
    previous note, so we keep it and use it as the crossfade material at the unit
    joint (voiced vowel into voiced vowel -- no fricative swelling into silence).
    """
    seg, sr, offset_ms, pre_ms = region_44k(entry, cache)
    prefix_n = max(0, min(len(seg), int(round(pre_ms * sr / 1000.0))))
    return seg.astype(np.float32).copy(), sr, prefix_n


def assemble_units(units, joins, sr):
    """Concatenate units, crossfading each joint by `joins[i]` samples.

    The ramp is *linear*, matching OpenUtau's wavtool envelope (the envelope Y
    points are linearly interpolated); equal-power was our own invention and made
    the overlap more audible as two voices.

    Returns (audio, xfade_per_unit) where xfade_per_unit[i] is the overlap consumed
    at the head of unit i (0 for the first unit), so the per-note durations can be
    reconstructed as (len_i - xfade_i) / sr.
    """
    # clamp the joins *before* sizing the buffer: the per-joint clamp depends on
    # the running write offset, so an unclamped total made the last unit's write
    # overflow (broadcast error) whenever a join hit the off//3 limit.
    js = []
    n_total = len(units[0])
    for u, j in zip(units[1:], joins):
        j = int(max(1, min(j, n_total // 3, len(u) // 3)))
        js.append(j)
        n_total += len(u) - j
    out = np.zeros(max(1, n_total), dtype=np.float32)
    out[:len(units[0])] = units[0]
    off = len(units[0])
    xf = [0]
    for u, j in zip(units[1:], js):
        ramp = np.linspace(0.0, 1.0, j, dtype=np.float32)
        out[off - j:off] = out[off - j:off] * (1.0 - ramp) + u[:j] * ramp
        out[off:off + len(u) - j] = u[j:]
        off += len(u) - j
        xf.append(j)
    return out[:off], xf


def xfade_concat_two(a, b, xfade):
    """Equal-power crossfade of a's tail into b's head (also used for the joint)."""
    xfade = max(1, min(xfade, len(a) // 2, len(b) // 2))
    total = len(a) + len(b) - xfade
    out = np.zeros(total, dtype=np.float32)
    out[:len(a)] = a
    ramp = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
    head = out[len(a) - xfade:len(a)]
    out[len(a) - xfade:len(a)] = head * (1.0 - ramp) ** 0.5 + b[:xfade] * ramp
    out[len(a):] = b[xfade:]
    return out


# --------------------------------------------------------------------------- #
# phrase -> units
# --------------------------------------------------------------------------- #
def token_syllable(token):
    return bp.token_to_syllable(token)


def plan_units(seg, entries, vowels, consonants, suffixes, pitch_mode="target",
               max_sec=0.0, body_ms=380.0):
    """Return per-note plan: dict(alias_cv, alias_vc, suffix, pitch, token, dur).

    note_type == 3 means "same syllable continued" (e.g. 为 为 / 群 群 in the
    official meta): such a note is *not* a new sample -- it merges into the
    previous note's duration and adds nothing to the plan, otherwise the prompt
    would sing every held syllable twice.
    """
    toks = seg["phoneme"].split()
    durs = [float(x) for x in seg["duration"].split()]
    pitches = [int(x) for x in seg["note_pitch"].split()]
    types = [int(x) for x in seg["note_type"].split()]
    plan = []
    acc = 0.0
    prev_vowel = None          # None means phrase start
    after_rest = True
    for tok, dur, pitch, ty in zip(toks, durs, pitches, types):
        acc += dur
        if max_sec and acc > max_sec:
            break
        if tok == "<SP>":
            after_rest = True
            prev_vowel = None
            continue
        syl = token_syllable(tok)
        if syl is None:
            continue
        if ty == 3 and plan:
            # continuation of the previous syllable: no new sample, just longer
            plan[-1]["target_dur"] += dur
            continue
        v = vowels.get(syl, syl)
        c = consonants.get(syl, v)
        suffix = suffix_for_pitch(pitch, suffixes)
        cv_alias = None
        vc_alias = None
        if after_rest or prev_vowel is None:
            for a in ("- %s" % syl, "%s -" % syl, syl):
                if get(entries, a, suffix) is not None:
                    cv_alias = a
                    break
        else:
            for a in ("%s %s" % (prev_vowel, c),
                      "%s %s" % (prev_vowel, v),
                      "%s %s" % (prev_vowel, syl)):
                if get(entries, a, suffix) is not None:
                    vc_alias = a
                    break
            for a in (syl, "- %s" % syl, "%s -" % syl):
                if get(entries, a, suffix) is not None:
                    cv_alias = a
                    break
        plan.append(dict(token=tok, syllable=syl, vowel=v, cons=c, suffix=suffix,
                         pitch=pitch, target_dur=dur, cv_alias=cv_alias,
                         vc_alias=vc_alias, first=(prev_vowel is None)))
        prev_vowel = v
        after_rest = False
    return plan


def build(args):
    entries, vowels, consonants = load_bank(args.bank)
    suffixes = {"B3": 59.195, "D#4": 63.133, "G#4": 68.203}
    if args.suffixes:
        suffixes = {}
        for kv in args.suffixes.split(","):
            k, v = kv.split(":")
            suffixes[k] = float(v)
    phoneset = set(json.load(open(args.phoneset, encoding="utf-8"))) if args.phoneset else None

    seg = json.load(open(args.score, encoding="utf-8"))
    if isinstance(seg, list):
        seg = seg[0]
    plan = plan_units(seg, entries, vowels, consonants, suffixes,
                      pitch_mode=args.pitch_mode, max_sec=args.max_sec,
                      body_ms=args.cv_body_ms)
    if not plan:
        raise SystemExit("no notes planned")

    cache = {}
    units, joins, kept, audit = [], [], [], []
    tmpdir = tempfile.mkdtemp(prefix="mureka_cvvc_")
    try:
        for it in plan:
            if it["cv_alias"] is None:
                sys.stderr.write("  ! no CV alias for %r, skipped\n" % it["syllable"])
                continue
            cv_entry = get(entries, it["cv_alias"], it["suffix"])
            cv, sr = cv_body(cv_entry, cache, body_ms=args.cv_body_ms,
                             first=it["first"] and not args.no_first_inhale_keep)
            tile = np.zeros(0, np.float32)
            prefix_n = 0
            if it["vc_alias"]:
                vc_entry = get(entries, it["vc_alias"], it["suffix"])
                if vc_entry is not None:
                    if args.vc_prefix:
                        vc, sr, prefix_n = vc_full(vc_entry, cache)
                    else:
                        vc, sr = vc_part(vc_entry, cache, max_ms=args.vc_max_ms)
                    if len(vc) > 0:
                        tile = xfade_concat_two(vc, cv, int(args.xfade_ms * sr / 1000.0))
                        audit.append(dict(kind="VC", alias="%s_%s" % (it["vc_alias"], it["suffix"]),
                                          wav=os.path.relpath(os.path.join(vc_entry.set_dir, vc_entry.wav), args.bank),
                                          offset_ms=round(vc_entry.offset, 1),
                                          cutoff_ms=round(vc_entry.cutoff, 1),
                                          preutter_ms=round(vc_entry.preutterance, 1)))
            if len(tile) == 0:
                # no transition sample: keep the CV whole (consonant included)
                cv, sr = cv_body(cv_entry, cache, body_ms=args.cv_body_ms, first=True)
                tile = cv
            # no fades here: the phrase assembly crossfades every joint, and a
            # per-unit fade-in/out is exactly what made a little "breath" before
            # every syllable.  Only the final unit gets a fade-out (below).
            cap = int(args.unit_max_ms * sr / 1000.0)
            if len(tile) > cap:
                tile = tile[:cap].copy()
            # NO per-unit level normalization: flattening every syllable to the
            # same RMS is exactly what destroyed the dynamics.  Keep the samples'
            # relative levels and normalise the finished prompt once (below).
            # pitch
            take_pitch = suffixes[it["suffix"]]
            semi = it["pitch"] - take_pitch
            if args.pitch_mode == "natural":
                semi = 0.0
                out_pitch = take_pitch
            elif args.pitch_mode == "capped":
                # big downward shifts (short phrase sits below the bank's B3
                # register) wreck the timbre; keep the recording's pitch instead
                if abs(semi) > args.max_shift:
                    semi = 0.0
                    out_pitch = take_pitch
                else:
                    out_pitch = float(it["pitch"])
            else:
                out_pitch = float(it["pitch"])
            y = bp.pitch_shift_24k(tile, sr, semi, use_formant=True, tmpdir=tmpdir)
            units.append(y)
            # Joint width follows OpenUtau's classic renderer: the next phoneme's
            # fade-in equals its oto *overlap* and the previous note's fade-out is
            # the same number of ms (UPhoneme.GetFadeIn / Prev.tailOverlap).  With
            # the VC prefix cut away, the two sides are "previous vowel tail" and
            # "next consonant onset", so a 30-100 ms linear crossfade does not
            # double any vowel.  --no-oto-overlap falls back to a fixed width.
            if args.join_from_oto:
                ov = float(cv_entry.overlap)
                ov = min(max(ov, args.join_min_ms), args.join_max_ms)
                join = int(round(ov * SR_OUT / 1000.0))
            else:
                join = int(args.join_xfade_ms * SR_OUT / 1000.0)
            joins.append(join)
            kept.append(dict(token=it["token"], pitch=out_pitch))
            audit.append(dict(kind="CV", alias="%s_%s" % (it["cv_alias"], it["suffix"]),
                              wav=os.path.relpath(os.path.join(cv_entry.set_dir, cv_entry.wav), args.bank),
                              offset_ms=round(cv_entry.offset, 1),
                              cutoff_ms=round(cv_entry.cutoff, 1)))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if not units:
        raise SystemExit("no units rendered")

    xfade = max(1, int(args.join_xfade_ms * SR_OUT / 1000.0))
    audio, xf = assemble_units(units, joins[1:], SR_OUT)
    # phrase-level only: fade in the very start, fade out the very end
    fi = min(len(audio), int(5 * SR_OUT / 1000.0))
    if fi:
        audio[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    fo = min(len(audio), int(60 * SR_OUT / 1000.0))
    if fo:
        audio[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    tail = int(args.tail_silence_ms * SR_OUT / 1000.0)
    if tail:
        audio = np.concatenate([audio, np.zeros(tail, dtype=np.float32)])
    # one global normalisation at the very end (ITU-R BS.1770 integrated loudness,
    # default -20.7 LKFS = what the official SoulX example prompt measures, plus a
    # true-peak limiter).  No per-unit gain: dynamics stay as recorded.
    loud_info = None
    if args.normalize_mode == "lufs":
        audio, loud_info = loudness.normalize(audio, SR_OUT, target_lufs=args.target_lufs,
                                              tp_max=args.tp_max,
                                              no_limiter=args.no_limiter)
    elif args.normalize_mode == "peak":
        peak = float(np.abs(audio).max())
        if peak > 1e-6:
            audio *= 10.0 ** (-1.5 / 20.0) / peak

    os.makedirs(os.path.dirname(os.path.abspath(args.out_wav)), exist_ok=True)
    bp.write_wav(args.out_wav, SR_OUT, audio)

    # metadata
    n = len(units)
    durations = []
    for i, ln in enumerate(units):
        durations.append((len(ln) - xf[i]) / float(SR_OUT))
    if tail:
        durations.append(tail / float(SR_OUT))
    toks = [k["token"] for k in kept]
    pit = [int(round(k["pitch"])) for k in kept]
    ty = ["2"] * len(kept)
    if tail:
        toks.append("<SP>")
        pit.append(0)
        ty.append("1")
    total_dur = 0.0
    for d in durations:
        total_dur += d
    frames = int(total_dur * SR_OUT / HOP)
    f0 = np.zeros(frames)
    bounds = np.cumsum([0.0] + durations)
    for i, k in enumerate(kept):
        i0 = int(bounds[i] * FPS)
        i1 = max(i0 + 1, min(frames, int(math.ceil(bounds[i + 1] * FPS))))
        f0[i0:i1] = 440.0 * 2.0 ** ((k["pitch"] - 69) / 12.0)
    meta = [{
        "index": "mureka_cvvc_prompt",
        "language": "Mandarin",
        "time": [0, round(len(audio) * 1000.0 / SR_OUT, 3)],
        "duration": " ".join("%.12f" % d for d in durations),
        "text": " ".join(k["token"][3:] for k in kept),
        "phoneme": " ".join(toks),
        "note_pitch": " ".join(str(p) for p in pit),
        "note_type": " ".join(ty),
        "f0": " ".join("%.1f" % x for x in f0),
    }]
    if args.omit_f0:
        meta[0].pop("f0", None)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_meta)), exist_ok=True)
    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    if args.audit_json:
        with open(args.audit_json, "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False, indent=1)

    vc_count = sum(1 for a in audit if a["kind"] == "VC")
    print("prompt: %s  %.2fs  %d units (%d VC + %d CV)  frames=%d" % (
        args.out_wav, len(audio) / SR_OUT, n, vc_count, n - vc_count, frames))
    print("meta  : %s" % args.out_meta)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--score", required=True, help="SoulX target meta json")
    ap.add_argument("--out-wav", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--audit-json", default="")
    ap.add_argument("--phoneset", default="build/ref/phone_set.json")
    ap.add_argument("--suffixes", default="",
                    help="override recorded pitches, e.g. 'B3:59.195,D#4:63.133,G#4:68.203'")
    ap.add_argument("--pitch-mode", choices=["target", "natural", "capped"], default="capped",
                    help="target = shift every unit to its note pitch; natural = keep the "
                         "recorded pitch; capped = only shift when |semitones| <= --max-shift "
                         "(default: capped, because large downward shifts degrade timbre)")
    ap.add_argument("--max-shift", type=float, default=3.0,
                    help="max |semitones| to shift in --pitch-mode capped")
    ap.add_argument("--max-sec", type=float, default=0.0)
    ap.add_argument("--tail-silence-ms", type=float, default=500.0)
    ap.add_argument("--cv-body-ms", type=float, default=380.0,
                    help="vowel body kept from each CV sample (after the vowel onset)")
    ap.add_argument("--vc-max-ms", type=float, default=280.0)
    ap.add_argument("--unit-max-ms", type=float, default=900.0)
    ap.add_argument("--xfade-ms", type=float, default=8.0,
                    help="VC -> CV joint crossfade inside one unit")
    ap.add_argument("--join-xfade-ms", type=float, default=20.0,
                    help="fixed joint crossfade when --no-oto-overlap")
    ap.add_argument("--join-min-ms", type=float, default=25.0,
                    help="lower clamp for the oto-overlap joint width")
    ap.add_argument("--join-max-ms", type=float, default=100.0,
                    help="upper clamp for the oto-overlap joint width")
    ap.add_argument("--join-from-oto", action="store_true", default=True,
                    help="joint crossfade = next phoneme's oto.overlap (OpenUtau classic)")
    ap.add_argument("--no-oto-overlap", dest="join_from_oto", action="store_false",
                    help="fixed --join-xfade-ms instead of oto.overlap")
    ap.add_argument("--vc-prefix", action="store_true", default=False,
                    help="keep the VC previous-vowel prefix (old V4; causes audible doubling)")
    ap.add_argument("--no-vc-prefix", dest="vc_prefix", action="store_false",
                    help="cut the VC prefix away (default)")
    ap.add_argument("--no-first-inhale-keep", action="store_true",
                    help="(reserved) do not keep the phrase-initial consonant region")
    ap.add_argument("--omit-f0", action="store_true")
    ap.add_argument("--normalize-mode", choices=["lufs", "peak", "none"], default="lufs",
                    help="one global normalisation at the end; 'lufs' (default) uses "
                         "ITU-R BS.1770 integrated loudness")
    ap.add_argument("--target-lufs", type=float, default=-20.7,
                    help="target integrated loudness; -20.7 is what the official "
                         "SoulX example prompt measures")
    ap.add_argument("--tp-max", type=float, default=-2.0,
                    help="true-peak ceiling in dBTP for the limiter")
    ap.add_argument("--no-limiter", action="store_true")
    args = ap.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
