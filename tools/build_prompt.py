#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Build a SoulX-Singer reference ("prompt") from a UTAU / OpenUtau voicebank.

Mureka-Sampler phase 2, research line 2: a zero-shot SVS model wants a *singing*
reference take plus per-note metadata.  A UTAU voicebank is a bag of isolated
syllables, so we manufacture the take ourselves:

    oto.ini -> pick one take per syllable (nearest recorded pitch)
            -> trim to the voiced part -> pitch-shift (rubberband, formants kept)
            -> resample to 24 kHz -> cross-fade concatenate
            -> emit prompt_24k.wav + prompt_meta.json (official SoulX format)

The metadata is built so that the frame count derived from `duration` equals the
number of mel frames of the written wav (svs_cli enforces this).

Usage examples
--------------
# one sustained vowel
python tools/build_prompt.py --out-wav out/p_a.wav --out-meta out/p_a.json \
    --syllables a --pitch 59 --unit-max-ms 1500

# all CV nuclei on one pitch ("vowel bank")
python tools/build_prompt.py --out-wav out/p_bank.wav --out-meta out/p_bank.json \
    --syllables-file specs/vowels.txt --pitch 59

# follow the first seconds of a target score (rough classic-sampler take)
python tools/build_prompt.py --out-wav out/p_score.wav --out-meta out/p_score.json \
    --score build/ref/target_meta.json --max-sec 9 --fit-duration

Pure standard library + numpy.  Pitch shifting shells out to ffmpeg (rubberband).
"""
import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

SR_OUT = 24000
HOP = 480
FPS = SR_OUT // HOP
SRC_SR = 44100

# prefix.map of the shipped voicebank: note-name -> recording pitch suffix.
# The values are *measured* pitches in fractional MIDI (autocorrelation over the
# whole bank gives B3 +19.5c, D#4 +13.3c, G#4 +20.3c -- nominal MIDI would leave
# the prompt audio ~20 cents sharp of its own annotation).
DEFAULT_SUFFIXES = {"B3": 59.195, "D#4": 63.133, "G#4": 68.203}

FFMPEG = os.environ.get("FFMPEG", r"ffmpeg")


# --------------------------------------------------------------------------- #
# wav io
# --------------------------------------------------------------------------- #
def read_wav(path):
    """Read a PCM wav as float32 mono numpy array. Returns (sr, samples)."""
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        x = v.astype(np.float32) / 8388608.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError("unsupported sample width %d" % sw)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return sr, x


def write_wav(path, sr, x):
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


# --------------------------------------------------------------------------- #
# oto.ini
# --------------------------------------------------------------------------- #
def decode_text(raw):
    for enc in ("utf-8-sig", "utf-8", "gbk", "shift-jis", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _f(s):
    s = s.strip()
    return float(s) if s else 0.0


class OtoEntry:
    __slots__ = ("wav", "alias", "offset", "fixed", "cutoff", "preutterance", "overlap", "set_dir")

    def __init__(self, wav, alias, vals, set_dir):
        self.wav = wav
        self.alias = alias
        (self.offset, self.fixed, self.cutoff,
         self.preutterance, self.overlap) = vals
        self.set_dir = set_dir

    def __repr__(self):
        return "Oto(%s=%s off=%.1f cut=%.1f pre=%.1f)" % (
            self.wav, self.alias, self.offset, self.cutoff, self.preutterance)


def parse_oto_file(path):
    raw = open(path, "rb").read()
    text = decode_text(raw)
    out = []
    set_dir = os.path.dirname(path)
    for line in text.splitlines():
        line = line.strip().strip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        wav, rest = line.split("=", 1)
        parts = rest.split(",")
        if len(parts) < 6:
            continue
        try:
            vals = [_f(x) for x in parts[1:6]]
        except ValueError:
            continue
        out.append(OtoEntry(wav.strip(), parts[0].strip(), vals, set_dir))
    return out


def find_oto(bank, sub=None):
    """Return list of OtoEntry for a bank directory (sub = e.g. '- cv')."""
    if sub:
        p = os.path.join(bank, sub, "oto.ini")
        if not os.path.isfile(p):
            raise SystemExit("no oto.ini at %s" % p)
        return parse_oto_file(p), os.path.join(bank, sub)
    p = os.path.join(bank, "oto.ini")
    if os.path.isfile(p) and os.path.getsize(p) > 0:
        return parse_oto_file(p), bank
    # fall back to the richest sub-bank
    best = None
    for name in sorted(os.listdir(bank)):
        q = os.path.join(bank, name, "oto.ini")
        if os.path.isfile(q) and os.path.getsize(q) > 0:
            n = len(parse_oto_file(q))
            if best is None or n > best[0]:
                best = (n, q, os.path.join(bank, name))
    if not best:
        raise SystemExit("no non-empty oto.ini under %s" % bank)
    return parse_oto_file(best[1]), best[2]


# --------------------------------------------------------------------------- #
# syllable <-> SoulX phone token
# --------------------------------------------------------------------------- #
_UMLAUT = {"lu:": "lv", "nu:": "nv", "lu:e": "lve", "nu:e": "nve",
           "ju:": "jv", "qu:": "qv", "xu:": "xv", "yu:": "yv"}


def token_to_syllable(token):
    """'zh_xiang4' -> 'xiang'; 'zh_lu:2' -> 'lv'; 'zh_ni3' -> 'ni'."""
    if not token.startswith("zh_"):
        return None
    body = token[3:]
    body = re.sub(r"\d+$", "", body)          # tone
    if body.endswith("u:e"):
        return body[:-3] + "ve" if body[:-3] in ("l", "n") else None
    if body.endswith("u:"):
        return body[:-2] + "v" if body[:-2] in ("l", "n") else None
    return body


def syllable_to_token(syl, tone, phoneset=None):
    """'xiang', tone 4 -> 'zh_xiang4' (ü written as 'u:' by SoulX).

    SoulX does not ship every base tone; when the requested tone is missing we
    fall back over the other tones (and finally raise with a clear message).
    """
    base = syl
    if syl.endswith("ve") and syl[:-2] in ("l", "n"):
        base = syl[:-2] + "u:e"
    elif syl.endswith("v") and syl[:-1] in ("l", "n"):
        base = syl[:-1] + "u:"
    order = [tone] + [t for t in (1, 2, 3, 4, 5) if t != tone]
    if phoneset is None:
        return "zh_%s%d" % (base, order[0])
    for t in order:
        tok = "zh_%s%d" % (base, t)
        if tok in phoneset:
            return tok
    raise KeyError("no phone token for syllable %r (tried tones %s)" % (syl, order))


# --------------------------------------------------------------------------- #
# unit extraction / shaping
# --------------------------------------------------------------------------- #
def rms_frames(x, sr, win_ms=10):
    w = max(1, int(sr * win_ms / 1000))
    n = len(x) // w
    if n == 0:
        return np.zeros(0), w
    y = x[:n * w].reshape(n, w)
    return np.sqrt((y.astype(np.float64) ** 2).mean(axis=1)), w


def region_bounds(entry, file_dur_ms):
    """Sample region of an oto entry in ms: [offset, end].  OpenUtau semantics:
    cutoff < 0 -> end = offset - cutoff; cutoff >= 0 -> end = file_dur - cutoff."""
    start = max(0.0, entry.offset)
    if entry.cutoff < 0:
        end = entry.offset - entry.cutoff
    else:
        end = file_dur_ms - entry.cutoff
    end = min(end, file_dur_ms)
    if end <= start:
        end = min(file_dur_ms, start + 200.0)
    return start, end


def pick_take(entries_by_alias, syl, pitch_midi, suffixes, rule="nearest"):
    """Return (OtoEntry, take_midi) for a syllable at a requested MIDI pitch."""
    cands = []
    for suffix, take_midi in suffixes.items():
        for pat in ("- {s}_{suf}", "{s} -_{suf}", "{s}_{suf}", "{s} R_{suf}", "_{s}_{suf}"):
            alias = pat.format(s=syl, suf=suffix)
            e = entries_by_alias.get(alias)
            if e is not None:
                cands.append((e, take_midi, alias))
                break
    if not cands:
        return None
    if rule == "nearest":
        return min(cands, key=lambda c: abs(c[1] - pitch_midi))
    # prefix.map-ish: lowest take that is >= pitch, else highest
    cands.sort(key=lambda c: c[1])
    for e, m, a in cands:
        if pitch_midi <= m:
            return e, m, a
    return cands[-1]


def extract_unit(entry, cache, unit_max_ms=700, lead_ms=15.0,
                 thresh_db=-32.0, fade_in_ms=8.0, fade_out_ms=60.0,
                 target_rms_db=-20.0):
    """Cut one syllable out of its wav: trim leading silence, cap length."""
    key = os.path.join(entry.set_dir, entry.wav)
    if key not in cache:
        sr, x = read_wav(key)
        cache[key] = (sr, x)
    sr, x = cache[key]
    dur_ms = len(x) * 1000.0 / sr
    t0, t1 = region_bounds(entry, dur_ms)
    i0 = int(round(t0 * sr / 1000.0))
    i1 = int(round(t1 * sr / 1000.0))
    i0 = max(0, min(i0, len(x) - 1))
    i1 = max(i0 + 1, min(i1, len(x)))
    seg = x[i0:i1]
    rms, w = rms_frames(seg, sr)
    if len(rms) == 0:
        return np.zeros(0, np.float32), 0.0
    mx = float(rms.max())
    thr = mx * (10.0 ** (thresh_db / 20.0))
    above = np.nonzero(rms >= thr)[0]
    if len(above) == 0:
        start = 0
    else:
        start = max(0, int(above[0]) * w - int(lead_ms * sr / 1000.0))
    max_len = int(unit_max_ms * sr / 1000.0)
    end = min(len(seg), start + max_len)
    unit = seg[start:end].astype(np.float32).copy()
    # fades
    fi = min(len(unit), int(fade_in_ms * sr / 1000.0))
    fo = min(len(unit), int(fade_out_ms * sr / 1000.0))
    if fi > 0:
        unit[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 0:
        unit[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    # level: normalise on the voiced part
    rms2, _ = rms_frames(unit, sr)
    voiced = rms2[rms2 > (rms2.max() * 0.1)] if len(rms2) else rms2
    cur = float(np.sqrt((voiced.astype(np.float64) ** 2).mean())) if len(voiced) else 0.0
    if cur > 1e-6:
        unit *= (10.0 ** (target_rms_db / 20.0)) / cur
    return unit, dur_ms


def pitch_shift_24k(unit, sr_in, semitones, use_formant=True,
                    tempo=1.0, tmpdir=None):
    """Pitch-shift (formants kept) and resample to SR_OUT via ffmpeg/rubberband.
    Returns float32 audio at SR_OUT."""
    if abs(semitones) < 0.01 and abs(tempo - 1.0) < 1e-3 and sr_in == SR_OUT:
        return unit.astype(np.float32)
    ratio = 2.0 ** (semitones / 12.0)
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="mureka_ps_")
    fin = os.path.join(tmpdir, "in.wav")
    fout = os.path.join(tmpdir, "out.wav")
    write_wav(fin, sr_in, unit)
    rb = "rubberband=pitch=%.6f:formant=%s:transients=smooth:pitchq=quality" % (
        ratio, "preserved" if use_formant else "shifted")
    if abs(tempo - 1.0) > 1e-3:
        rb += ":tempo=%.6f" % tempo
    af = "%s,aresample=%d:resampler=soxr:precision=28" % (rb, SR_OUT)
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", fin,
           "-af", af, "-ac", "1", "-ar", str(SR_OUT), "-c:a", "pcm_s16le", fout]
    subprocess.run(cmd, check=True)
    _, y = read_wav(fout)
    try:
        os.remove(fin)
        os.remove(fout)
    except OSError:
        pass
    return y.astype(np.float32)


def crossfade_concat(units, xfade):
    """Equal-power cross-fade concatenation.  Returns (audio, unit_sample_lengths)."""
    lens = [len(u) for u in units]
    if len(units) == 1:
        return units[0].copy(), lens
    total = sum(lens) - xfade * (len(units) - 1)
    out = np.zeros(total, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, xfade, dtype=np.float32) ** 0.5
    off = 0
    for i, u in enumerate(units):
        if i == 0:
            out[:len(u)] += u
        else:
            # equal power: fade out the previous tail, fade in the new head
            a = out[off:off + xfade]
            out[off:off + xfade] = a * (1.0 - ramp) ** 0.5 + u[:xfade] * ramp
            out[off + xfade:off + len(u)] = u[xfade:]
        off = off + len(u) - xfade
    return out, lens


# --------------------------------------------------------------------------- #
# main builder
# --------------------------------------------------------------------------- #
def build(args):
    entries, set_dir = find_oto(args.bank, args.bank_sub)
    by_alias = {e.alias: e for e in entries}
    suffixes = dict(DEFAULT_SUFFIXES)
    if args.suffixes:
        suffixes = {}
        for kv in args.suffixes.split(","):
            k, v = kv.split(":")
            suffixes[k] = int(v)

    phoneset = None
    if args.phoneset:
        phoneset = set(json.load(open(args.phoneset, encoding="utf-8")))

    # ---- decide the unit list -------------------------------------------------
    # item = dict(syllable, pitch, token, target_dur, tag)
    items = []
    if args.score:
        seg = json.load(open(args.score, encoding="utf-8"))
        if isinstance(seg, list):
            seg = seg[0]
        toks = seg["phoneme"].split()
        durs = [float(x) for x in seg["duration"].split()]
        pitches = [int(x) for x in seg["note_pitch"].split()]
        acc = 0.0
        seen = set()
        for tok, dur, pitch in zip(toks, durs, pitches):
            acc += dur
            if args.max_sec and acc > args.max_sec:
                break
            if tok == "<SP>":
                continue
            syl = token_to_syllable(tok)
            if syl is None:
                continue
            if args.used_samples:
                # Rule: the prompt is *the samples this phrase actually uses*.
                # Default keeps every occurrence (no dedupe); --used-dedupe keeps
                # one entry per distinct sample instead.
                if args.used_dedupe:
                    if syl in seen:
                        continue
                    seen.add(syl)
                natural = args.used_pitch == "natural"
                items.append(dict(syllable=syl,
                                  pitch=(None if natural else pitch),
                                  take_hint=pitch, token=tok, target_dur=dur,
                                  natural=natural))
                if args.used_limit and len(items) >= args.used_limit:
                    break
            else:
                items.append(dict(syllable=syl, pitch=pitch, token=tok, target_dur=dur))
    else:
        if args.syllables_file:
            syls = []
            for line in open(args.syllables_file, encoding="utf-8"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                syls.extend(line.split())
        else:
            syls = [s.strip() for s in args.syllables.replace(",", " ").split() if s.strip()]
        if args.pitch_list:
            pitches = [int(x) for x in args.pitch_list.split(",")]
        else:
            pitches = [args.pitch] * len(syls)
        if len(pitches) != len(syls):
            raise SystemExit("--pitch-list length != number of syllables")
        for syl, pitch in zip(syls, pitches):
            items.append(dict(syllable=syl, pitch=pitch,
                              token=syllable_to_token(syl, args.tone, phoneset),
                              target_dur=None))
        if args.repeat > 1:
            items = items * args.repeat

    if not items:
        raise SystemExit("empty unit list")

    # ---- render units --------------------------------------------------------
    cache = {}
    units = []
    kept = []
    tmpdir = tempfile.mkdtemp(prefix="mureka_prompt_")
    try:
        for it in items:
            hint = it.get("take_hint", it["pitch"])
            take = pick_take(by_alias, it["syllable"], hint, suffixes, args.take_rule)
            if take is None:
                sys.stderr.write("  ! no oto entry for syllable %r, skipped\n" % it["syllable"])
                continue
            entry, take_midi, alias = take
            unit44, _ = extract_unit(entry, cache, unit_max_ms=args.unit_max_ms,
                                     target_rms_db=args.target_rms_db)
            if len(unit44) < int(0.03 * SRC_SR):
                continue
            if it.get("natural"):
                # keep the recorded pitch: no pitch shift, no time stretch
                semi = 0.0
                out_pitch = float(take_midi)
            else:
                semi = it["pitch"] - take_midi
                out_pitch = float(it["pitch"])
            tempo = 1.0
            if args.fit_duration and it["target_dur"] and not it.get("natural"):
                natural = len(unit44) / float(SRC_SR)
                tempo = max(0.5, min(2.0, natural / it["target_dur"]))
            y = pitch_shift_24k(unit44, SRC_SR, semi, use_formant=not args.no_formant,
                                tempo=tempo, tmpdir=tmpdir)
            # trim to a sane length after stretching
            if args.unit_max_ms:
                cap = int(args.unit_max_ms * SR_OUT / 1000.0)
                if len(y) > cap:
                    y = y[:cap].copy()
                    fo = min(len(y), int(60 * SR_OUT / 1000.0))
                    y[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
            units.append(y)
            kitem = dict(it)
            kitem["pitch"] = out_pitch
            kept.append(dict(item=kitem, alias=alias, take_midi=take_midi,
                             tag="%s@%.1f" % (it["syllable"], out_pitch)))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if not units:
        raise SystemExit("no units rendered")

    xfade = int(args.xfade_ms * SR_OUT / 1000.0)
    min_len = min(len(u) for u in units)
    if xfade >= min_len:
        xfade = max(1, min_len // 3)

    audio, lens = crossfade_concat(units, xfade)

    tail = int(args.tail_silence_ms * SR_OUT / 1000.0)
    if tail > 0:
        audio = np.concatenate([audio, np.zeros(tail, dtype=np.float32)])

    if args.normalize:
        peak = float(np.abs(audio).max())
        if peak > 1e-6:
            audio *= (10.0 ** (-1.5 / 20.0)) / peak

    os.makedirs(os.path.dirname(os.path.abspath(args.out_wav)), exist_ok=True)
    write_wav(args.out_wav, SR_OUT, audio)

    # ---- metadata ------------------------------------------------------------
    n = len(units)
    durations = []
    for i, ln in enumerate(lens):
        if i < n - 1:
            durations.append((ln - xfade) / float(SR_OUT))
        else:
            durations.append(ln / float(SR_OUT))
    if tail > 0:
        durations.append(tail / float(SR_OUT))
    tokens = [k["item"]["token"] for k in kept]
    pitches = [int(round(k["item"]["pitch"])) for k in kept]
    types = ["2"] * len(kept)
    syls = [k["item"]["syllable"] for k in kept]
    if tail > 0:
        tokens.append("<SP>")
        pitches.append(0)
        types.append("1")
        syls.append("<SP>")
    dur = 0.0
    for d in durations:          # same left-to-right accumulation as C++/CPython3.10
        dur += d
    frames = int(dur * SR_OUT / HOP)
    if frames * HOP > len(audio):
        # cannot happen by construction; keep the contract anyway
        raise SystemExit("internal: frames=%d audio=%d" % (frames, len(audio)))

    f0 = np.zeros(frames, dtype=np.float64)
    bounds = np.cumsum([0.0] + durations)
    for i, k in enumerate(kept):
        t0 = bounds[i]
        t1 = bounds[i + 1]
        i0 = int(t0 * FPS)
        i1 = max(i0 + 1, min(frames, int(math.ceil(t1 * FPS))))
        hz = 440.0 * 2.0 ** ((k["item"]["pitch"] - 69) / 12.0)
        f0[i0:i1] = hz

    meta = [{
        "index": "mureka_prompt",
        "language": "Mandarin",
        "time": [0, round(len(audio) * 1000.0 / SR_OUT, 3)],
        "duration": " ".join("%.12f" % d for d in durations),
        "text": " ".join(syls),
        "phoneme": " ".join(tokens),
        "note_pitch": " ".join(str(p) for p in pitches),
        "note_type": " ".join(types),
        "f0": " ".join("%.1f" % x for x in f0),
    }]
    if args.omit_f0:
        meta[0].pop("f0", None)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_meta)), exist_ok=True)
    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    # ---- report --------------------------------------------------------------
    print("prompt: %s  %.2fs  %d units  frames=%d  wav_frames=%d" % (
        args.out_wav, len(audio) / SR_OUT, n, frames, len(audio) // HOP))
    print("meta  : %s" % args.out_meta)
    if args.verbose:
        for k in kept:
            print("   %-12s <- %-22s take=%d shift=%+d" % (
                k["tag"], k["alias"], k["take_midi"], k["item"]["pitch"] - k["take_midi"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True, help="voicebank root directory")
    ap.add_argument("--bank-sub", default="- cv", help="sub-bank directory (default: '- cv')")
    ap.add_argument("--out-wav", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--suffixes", default="",
                    help="override recorded pitches, e.g. 'B3:59,D#4:63,G#4:68'")
    ap.add_argument("--phoneset", default="build/ref/phone_set.json",
                    help="phone_set.json for token validation ('' to skip)")
    ap.add_argument("--tone", type=int, default=1, help="tone used for tokens in list mode")
    ap.add_argument("--syllables", default="", help="comma/space separated pinyin")
    ap.add_argument("--syllables-file", default="")
    ap.add_argument("--pitch", type=int, default=59, help="MIDI pitch for list mode")
    ap.add_argument("--pitch-list", default="", help="per-syllable MIDI pitches, comma separated")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--score", default="", help="target meta json: follow its notes/pitches")
    ap.add_argument("--max-sec", type=float, default=0, help="stop after N seconds of score")
    ap.add_argument("--fit-duration", action="store_true",
                    help="time-stretch each unit to its score note duration")
    ap.add_argument("--take-rule", choices=["nearest", "map"], default="nearest")
    ap.add_argument("--used-samples", action="store_true",
                    help="prompt = the samples this phrase uses, in phrase order "
                         "(the 'F1-like' rule: only the used samples may feed the model)")
    ap.add_argument("--used-pitch", choices=["natural", "target"], default="target",
                    help="for --used-samples: keep recorded pitch, or shift to the note pitch")
    ap.add_argument("--used-dedupe", action="store_true",
                    help="dedupe repeated samples (default: keep every occurrence)")
    ap.add_argument("--used-limit", type=int, default=0,
                    help="cap the number of used samples (0 = all; results stay rule-abiding "
                         "only for 0)")
    ap.add_argument("--unit-max-ms", type=float, default=700)
    ap.add_argument("--xfade-ms", type=float, default=25)
    ap.add_argument("--tail-silence-ms", type=float, default=0.0,
                    help="append trailing silence (F5-TTS-style end marker)")
    ap.add_argument("--omit-f0", action="store_true",
                    help="do not write f0 (score mode; the official Python impl zeroes it)")
    ap.add_argument("--target-rms-db", type=float, default=-20.0)
    ap.add_argument("--normalize", action="store_true", default=True)
    ap.add_argument("--no-normalize", dest="normalize", action="store_false")
    ap.add_argument("--no-formant", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
