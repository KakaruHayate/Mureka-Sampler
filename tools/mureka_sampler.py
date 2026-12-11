#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Mureka-Sampler: a UTAU/OpenUtau external resampler + wavtool (P0 prototype).

One Python file, two roles, selected from `argv` (see `detect_role`):

  * RESAMPLER  -- 13 positional UTAU arguments. OpenUtau calls it once per
    phoneme, in parallel, from a batch script (`temp.bat`). We identify the
    render pass by hashing `temp.bat` (content + mtime, FNV-1a 64, the melos
    scheme), accumulate every phoneme call of the pass in a sidecar directory,
    then -- once `expected_steps` calls have arrived -- synthesize the *whole
    phrase* with one `svs/v1` request, cut the 44.1 kHz result into per-phoneme
    `res-*.wav` slices and let every waiting process copy out its own slice.

  * WAVTOOL    -- 4 positional arguments + up to 11 envelope tokens. Mixes the
    resampler slice into the cumulative phrase wav using OpenUtau's classic
    5-point linear envelope (`p1 p2 p3 v1 v2 v3 v4 ovr p4 p5 v5`).

The reference audio (prompt) is built by `tools/build_cvvc_prompt.py` (V6) from
*only the samples this phrase uses*, and the target metadata is built by
`tools/score_to_meta.py` plus the UTAU pitchbend decoder below (melody control).
See `docs/phase2/p0-protocol.md` for the full protocol notes and limitations.

Config: `$MUREKA_CONFIG` (JSON), else `mureka_sampler.json` next to cwd/script.
Nothing here needs network beyond the resident `svs_serve` on 127.0.0.1.

Exit code is 0 even on failure (a silence wav is written instead) because a
non-zero exit makes OpenUtau abort the whole phrase render; the reason goes to
`<log_dir>/last-error.log` and the event log.
"""
from __future__ import annotations

import argparse
import base64  # noqa: F401  (kept for parity with the reference tools)
import json
import math
import os
import re
import struct
import sys
import time
import traceback
import urllib.error
import urllib.request
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SR_TRANSFER = 44100           # OpenUtau transport domain
SR_MODEL = 24000              # svs/v1 output
HOP = 480
FPS = SR_MODEL / HOP          # 50.0
TICKS_PER_BEAT = 480
PITCH_GRID_TICKS = 5

MAX_PITCH_RLE_COUNT = 131072
MAX_PITCH_TOTAL_POINTS = 262144

# --------------------------------------------------------------------------- #
# default configuration (a singer package's `mureka.json` overrides these)
# --------------------------------------------------------------------------- #
DEFAULTS = {
    "bank": "data/voicebanks/东方栀子_Era_CVVCHN -酡颜-",
    "phoneset": "build/ref/phone_set.json",
    "model": "models/svs-f16.guq.gguf",
    "root": ".",                       # == svs_serve --root
    "server_url": "http://127.0.0.1:7701",
    "cache_dir": "_research/p0/cache",
    "state_dir": "_research/p0/state",
    "log_dir": "_research/p0/logs",
    "sampler_version": "p0-0.1",
    # rendering request (svs/v1 params)
    "steps": 24,
    "cfg": 3.0,
    "control": "melody",
    "cache_accel": True,
    "seed": 2026,
    # front-end mapping
    "tone_default": 5,
    "suffixes": "B3:59.195,D#4:63.133,G#4:68.203",
    "pitch_mode": "capped",
    "max_shift": 3.0,
    "cv_body_ms": 380.0,
    "tail_silence_ms": 500.0,
    "prompt_lufs": -20.7,
    "deliver_lufs": -16.0,
    "deliver_tp": -1.5,
    # pass accumulation
    "pass_wait_ms": 180000,
    "poll_ms": 40,
    "http_timeout_s": 1800,
    # OOV fallback
    "fallback_token": "zh_a5",
}

_CFG = None
_PROMPT_CACHE = {}


def repo_root() -> str:
    return os.path.dirname(HERE)


def _config_candidates():
    env = os.environ.get("MUREKA_CONFIG")
    if env:
        yield env
    cwd = os.getcwd()
    yield os.path.join(cwd, "mureka_sampler.json")
    yield os.path.join(HERE, "mureka_sampler.json")
    yield os.path.join(repo_root(), "mureka_sampler.json")


def load_config(path=None) -> dict:
    cfg = dict(DEFAULTS)
    found = path
    if not found:
        for c in _config_candidates():
            if c and os.path.isfile(c):
                found = c
                break
    if found:
        try:
            with open(found, "r", encoding="utf-8-sig") as f:
                cfg.update(json.load(f))
        except Exception as exc:  # pragma: no cover - config errors must not crash
            sys.stderr.write("mureka-sampler: bad config %s: %s\n" % (found, exc))
    for key in ("bank", "phoneset", "model", "root", "cache_dir", "state_dir", "log_dir"):
        if key in cfg and cfg[key] and not os.path.isabs(str(cfg[key])):
            cfg[key] = os.path.normpath(os.path.join(repo_root(), str(cfg[key])))
    cfg["_config_path"] = found or "(defaults)"
    return cfg


def cfg() -> dict:
    global _CFG
    if _CFG is None:
        _CFG = load_config()
    return _CFG


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def _ensure_dir(path):
    if path and not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)
    return path


def log(msg: str, level: str = "info"):
    print("[mureka-sampler] %s" % msg, file=sys.stderr)
    c = cfg()
    try:
        _ensure_dir(c["log_dir"])
        with open(os.path.join(c["log_dir"], "mureka-sampler.log"), "a", encoding="utf-8") as f:
            f.write("%s %s pid=%d %s\n" % (
                time.strftime("%Y-%m-%dT%H:%M:%S"), level.upper(), os.getpid(), msg))
    except Exception:
        pass


def log_event(**kw):
    """One JSON line per meaningful event (the selftest asserts on these)."""
    c = cfg()
    try:
        _ensure_dir(c["log_dir"])
        kw["t"] = round(time.time(), 3)
        kw["pid"] = os.getpid()
        with open(os.path.join(c["log_dir"], "events.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, ensure_ascii=False) + "\n")
    except Exception:
        pass


def log_error(msg: str):
    c = cfg()
    try:
        _ensure_dir(c["log_dir"])
        with open(os.path.join(c["log_dir"], "last-error.log"), "a", encoding="utf-8") as f:
            f.write("\n=== %s pid=%d ===\n%s\n" % (
                time.strftime("%Y-%m-%dT%H:%M:%S"), os.getpid(), msg))
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# tiny wav io (PCM 16/24/32 + IEEE float32, any channel count -> mono f32)
# --------------------------------------------------------------------------- #
def _wav_fmt(path):
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError("not a RIFF/WAVE file: %s" % path)
        fmt = None
        while True:
            chunk = f.read(8)
            if len(chunk) < 8:
                break
            cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
            if cid == b"fmt ":
                data = f.read(size)
                tag, ch, sr, _br, _ba, bits = struct.unpack("<HHIIHH", data[:16])
                fmt = (tag, ch, sr, bits)
            elif cid == b"data":
                return fmt, f.tell(), size
            else:
                f.seek(size, os.SEEK_CUR)
    raise ValueError("wav has no data chunk: %s" % path)


def read_wav(path):
    """Return (sample_rate, mono float32 numpy array in [-1, 1])."""
    fmt, data_off, size = _wav_fmt(path)
    if fmt is None:
        raise ValueError("wav has no fmt chunk: %s" % path)
    tag, ch, sr, bits = fmt
    with open(path, "rb") as f:
        f.seek(data_off)
        raw = f.read(size)
    if tag == 3 and bits == 32:
        x = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif tag == 3 and bits == 64:
        x = np.frombuffer(raw, dtype="<f8").astype(np.float32)
    elif bits == 16:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        x = v.astype(np.float32) / 8388608.0
    elif bits == 32:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError("unsupported wav format tag=%d bits=%d: %s" % (tag, bits, path))
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return sr, x


def write_wav16(path, sr, x):
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2").tobytes()
    tmp = path + ".tmp"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm)
    os.replace(tmp, path)


def write_silence(path, ms, sr=SR_TRANSFER):
    n = max(1, int(round(ms * sr / 1000.0)))
    write_wav16(path, sr, np.zeros(n, dtype=np.float32))


# --------------------------------------------------------------------------- #
# UTAU pitchbend decoding (clean-room port of melos hifi_core::utau)
# --------------------------------------------------------------------------- #
def to_uint6(ch: str) -> int:
    code = ord(ch)
    if 97 <= code <= 122:      # 'a'..'z' -> 26..51
        return code - 71
    if 65 <= code <= 90:       # 'A'..'Z' -> 0..25
        return code - 65
    if 48 <= code <= 57:       # '0'..'9' -> 52..61
        return code + 4
    if code == 43:             # '+'
        return 62
    if code == 47:             # '/'
        return 63
    raise ValueError("invalid base64 pitchbend character: %r" % ch)


def to_int12_stream(b64: str):
    out = []
    i = 0
    while i + 1 < len(b64):
        u = (to_uint6(b64[i]) << 6) | to_uint6(b64[i + 1])
        out.append(u - 4096 if (u >> 11) & 1 else u)
        i += 2
    return out


def pitch_string_to_cents(s: str):
    """UTAU pitchbend (`int12 base64` + `#N` RLE) -> cents, trailing 0 appended."""
    if not s:
        return [0, 0]
    parts = s.split("#")
    res = []
    i = 0
    while i < len(parts):
        try:
            stream = to_int12_stream(parts[i])
        except ValueError:
            stream = []
        room = MAX_PITCH_TOTAL_POINTS - len(res)
        if room <= 0:
            break
        res.extend(stream[:room])
        if i + 1 < len(parts) and res and parts[i + 1].isdigit():
            cnt = min(int(parts[i + 1]), MAX_PITCH_RLE_COUNT, MAX_PITCH_TOTAL_POINTS - len(res))
            if cnt > 0:
                res.extend([res[-1]] * cnt)
        i += 2
    if not res:
        return [0, 0]
    res.append(0)
    return res


NOTE_SEMITONES = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "E#": 5, "F": 5, "F#": 6, "Gb": 6, "G": 7,
    "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
}


def note_to_midi(token: str) -> int:
    s = token.strip()
    if not s:
        raise ValueError("empty pitch token")
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    m = re.fullmatch(r"([A-G][#b]?)(-?\d+)", s)
    if not m:
        raise ValueError("invalid pitch token: %r" % token)
    return NOTE_SEMITONES[m.group(1)] + 12 * (int(m.group(2)) + 1)


def midi_to_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def tempo_tick_to_ms(tempo_bpm: float, ticks: float) -> float:
    return ticks * 60000.0 / (TICKS_PER_BEAT * float(tempo_bpm))


# --------------------------------------------------------------------------- #
# argument parsing / role detection
# --------------------------------------------------------------------------- #
def _is_number(s: str) -> bool:
    try:
        float(str(s).replace(",", "."))
        return True
    except ValueError:
        return False


def _is_pitch_token(s: str) -> bool:
    try:
        note_to_midi(s)
        return True
    except ValueError:
        return False


def normalize_utau_args(raw):
    """12-arg classic fold: an unquoted empty `@set flag=` eats slot 4."""
    if len(raw) == 12 and str(raw[10]).strip().startswith("!"):
        return raw[:4] + [""] + raw[4:]
    return raw


def detect_role(raw_argv):
    """Return 'wavtool' or 'resampler' (melos-style 6-level detection, simplified)."""
    role = os.environ.get("MUREKA_ROLE", "").strip().lower()
    if role in ("wavtool", "resampler"):
        return role
    exe = os.path.basename(sys.argv[0]).lower()
    if "wavtool" in exe:
        return "wavtool"
    raw = list(raw_argv)
    argv = normalize_utau_args(raw)
    n = len(argv)
    if n == 13:
        return "resampler"
    if n >= 14:
        return "wavtool"
    if n == 12 and str(raw[10]).strip().startswith("!"):
        return "resampler"
    if n >= 4:
        if "@" in str(argv[3]):
            return "wavtool"
        # $direct wavtool: [output, input, stp, dur, env...] with a numeric stp,
        # a numeric duration and >=7 numeric envelope tokens (no `!tempo`).
        if n >= 11 and all(_is_number(t) for t in argv[4:11]) and not (
                n >= 12 and str(argv[11]).strip().startswith("!")):
            return "wavtool"
        if n in (5, 6) and _is_number(argv[2]) and _is_number(argv[3]):
            return "wavtool"
        if n == 4 and _is_number(argv[2]) and _is_number(argv[3]) and not _is_pitch_token(argv[2]):
            return "wavtool"
        if _is_pitch_token(argv[2]) and _is_number(argv[3]):
            return "resampler"
    return "resampler"


class ResamplerArgs:
    """The 13 positional UTAU resampler arguments, with protocol defaults."""

    def __init__(self, argv):
        raw = normalize_utau_args(list(argv))
        if len(raw) < 4:
            raise ValueError("resampler needs at least 4 args, got %d" % len(raw))
        get = lambda i, d: (raw[i] if i < len(raw) else d)  # noqa: E731
        self.raw = raw
        self.in_file = get(0, "")
        self.out_file = get(1, "")
        self.pitch = get(2, "C4")
        self.velocity = int(float(get(3, "100") or 100))
        self.flags = get(4, "")
        self.offset = float(get(5, "0") or 0)
        self.length = float(get(6, "1000") or 1000)
        self.consonant = float(get(7, "0") or 0)
        self.cutoff = float(get(8, "0") or 0)
        self.volume = float(get(9, "100") or 100)
        self.modulation = float(get(10, "0") or 0)
        self.tempo = float(str(get(11, "!100")).lstrip("!")) or 100.0
        self.pitch_string = get(12, "AA")
        self.tone = note_to_midi(self.pitch)
        # OpenUtau derives `offset/consonant/cutoff` from oto + geometry; the
        # stretch ratio is only used for the reported skipOver (P1 refines it).
        self.stretch_ratio = 2.0 ** (1.0 - self.velocity * 0.01)

    def canonical(self):
        return {
            "in": os.path.basename(self.in_file).lower(),
            "tone": self.tone,
            "vel": self.velocity,
            "flags": self.flags,
            "offset": round(self.offset, 3),
            "length": round(self.length, 3),
            "consonant": round(self.consonant, 3),
            "cutoff": round(self.cutoff, 3),
            "volume": round(self.volume, 3),
            "modulation": round(self.modulation, 3),
            "tempo": round(self.tempo, 3),
            "pb": self.pitch_string,
        }


class WavtoolArgs:
    """4 positional arguments + 0/2/7..11 envelope tokens."""

    def __init__(self, argv):
        raw = list(argv)
        if len(raw) < 4:
            raise ValueError("wavtool needs at least 4 args, got %d" % len(raw))
        self.raw = raw
        self.output = raw[0]
        self.input = raw[1]
        self.stp = float(raw[2] or 0)
        self.dur_token = raw[3]
        self.env_tokens = raw[4:]
        self.dur_ms = parse_wavtool_duration_ms(self.dur_token)
        self.env = WavtoolEnvelope(self.env_tokens)


def parse_wavtool_duration_ms(token: str) -> float:
    """`ticks@tempo[±corr]` (or a plain millisecond number for `$direct`)."""
    s = str(token).strip()
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)@(-?\d+(?:\.\d+)?)([+-].*)?", s)
    if m:
        ticks = float(m.group(1))
        tempo = float(m.group(2)) or 100.0
        corr = 0.0
        if m.group(3):
            try:
                corr = float(m.group(3).replace(",", "."))
            except ValueError:
                corr = 0.0
        return tempo_tick_to_ms(tempo, ticks) + corr
    return float(s.replace(",", "."))


class WavtoolEnvelope:
    """OpenUtau classic 5-point amplitude envelope (`p1 p2 p3 v1..v4 [ovr p4 p5 v5]`).

    Same parsing/evaluation as melos `hifi_core::wavtool::WavtoolEnvelope`: gains
    are percentages, breakpoints are linearly interpolated, and the first point is
    always at the note start (`p1 == 0` as written by `ExeWavtool.GetEnvelope`).
    """

    def __init__(self, tokens):
        self.p1 = self.p2 = self.p3 = self.p4 = self.ovr = 0.0
        self.v1 = self.v2 = self.v3 = self.v4 = 100.0
        self.p5_v5 = None
        toks = [t for t in tokens]
        n = len(toks)
        try:
            if n == 0:
                pass
            elif n == 2:
                self.p1 = float(toks[0])
                self.p2 = float(toks[1])
                self.v1 = self.v2 = self.v3 = self.v4 = 0.0
            elif n >= 7:
                self.p1 = float(toks[0])
                self.p2 = float(toks[1])
                self.p3 = float(toks[2])
                self.v1 = float(toks[3])
                self.v2 = float(toks[4])
                self.v3 = float(toks[5])
                self.v4 = float(toks[6])
                if n >= 8:
                    self.ovr = float(toks[7])
                if n >= 9:
                    self.p4 = float(toks[8])
                if n >= 11:
                    self.p5_v5 = (float(toks[9]), float(toks[10]))
            else:
                raise ValueError("bad env token count %d" % n)
        except (TypeError, ValueError):
            raise ValueError("invalid wavtool envelope: %r" % (tokens,))

    def points(self, dur_ms):
        if dur_ms <= 0:
            return np.zeros(1), np.zeros(1)
        x0 = min(max(self.p1, 0.0), dur_ms)
        x4 = min(max(dur_ms - self.p4, x0), dur_ms)
        span = max(0.0, x4 - x0)
        attack = max(0.0, self.p2)
        release = max(0.0, self.p3)
        if attack + release > span and attack + release > 0:
            scale = span / (attack + release)
            x1, x3 = x0 + attack * scale, x4 - release * scale
        else:
            x1, x3 = x0 + attack, x4 - release
        y0 = max(0.0, self.v1 / 100.0)
        y1 = max(0.0, self.v2 / 100.0)
        y3 = max(0.0, self.v3 / 100.0)
        y4 = max(0.0, self.v4 / 100.0)
        if self.p5_v5 is not None:
            x2 = min(max(x1 + max(0.0, self.p5_v5[0]), x1), max(x3, x1))
            y2 = max(0.0, self.p5_v5[1] / 100.0)
            return np.array([x0, x1, x2, x3, x4]), np.array([y0, y1, y2, y3, y4])
        return np.array([x0, x1, x3, x4]), np.array([y0, y1, y3, y4])

    def gain_at(self, pos_ms, dur_ms):
        xs, ys = self.points(dur_ms)
        if len(xs) == 0 or dur_ms <= 0:
            return 0.0
        return float(max(0.0, np.interp(pos_ms, xs, ys)))


# --------------------------------------------------------------------------- #
# temp.bat inspection (FNV-1a 64 over content+mtime, like melos)
# --------------------------------------------------------------------------- #
def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def bat_batch_id(raw: bytes, mtime_ns: int) -> str:
    blob = struct.pack("<Q", len(raw)) + int(mtime_ns).to_bytes(16, "little", signed=True) + raw
    return "%016x" % fnv1a64(blob)


def _decode_bat(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gbk", "shift-jis", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", "replace")


def _expand_batch_vars(s: str, variables) -> str:
    def repl(m):
        return variables.get(m.group(1).lower(), m.group(0))
    return re.sub(r"%([A-Za-z_][A-Za-z0-9_]*)%", repl, s)


def _tokenize_batch(line: str):
    return re.findall(r'"[^"]*"|\S+', line)


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _norm_path(p: str, base_dir=None) -> str:
    p = str(p).strip().strip('"').replace("\\", "/")
    if base_dir and not os.path.isabs(p):
        p = os.path.join(base_dir, p)
    return os.path.normcase(os.path.normpath(p))


class BatStep:
    __slots__ = ("args", "out", "order", "stp", "env", "vel", "kind")

    def __init__(self, args, out, order, stp, env, vel, kind):
        self.args = args
        self.out = out
        self.order = order
        self.stp = stp
        self.env = env
        self.vel = vel
        self.kind = kind


class BatInfo:
    def __init__(self, path, batch_id, steps, output_path, mtime_ns):
        self.path = path
        self.batch_id = batch_id
        self.steps = steps                    # only OUR resampler steps, in bat order
        self.output_path = output_path
        self.mtime_ns = mtime_ns

    @property
    def expected_steps(self):
        return len(self.steps)

    def step_for_out(self, out_file):
        key = _norm_path(out_file)
        for st in self.steps:
            if _norm_path(st.out) == key:
                return st
        bn = os.path.basename(str(out_file)).lower()
        for st in self.steps:
            if os.path.basename(str(st.out)).lower() == bn:
                return st
        return None


def parse_temp_bat(path: str) -> BatInfo:
    with open(path, "rb") as f:
        raw = f.read()
    mtime_ns = os.stat(path).st_mtime_ns
    batch_id = bat_batch_id(raw, mtime_ns)
    text = _decode_bat(raw)
    base_dir = os.path.dirname(os.path.abspath(path))
    variables = {}
    steps = []
    output_path = None
    for line_no, raw_line in enumerate(text.splitlines()):
        line = raw_line.lstrip("\ufeff").strip()
        while line.startswith("@"):
            line = line[1:].strip()
        if not line or line.startswith("::") or line.startswith(":"):
            continue
        low = line.lower()
        if low.startswith("rem"):
            continue
        if low.startswith("set "):
            body = line[4:].strip()
            body = _unquote(body)
            if "=" in body:
                k, v = body.split("=", 1)
                variables[k.strip().lower()] = _expand_batch_vars(v.strip(), variables)
            continue
        if low.startswith(("if ", "del ", "mkdir ", "copy ", "echo")):
            continue
        if low.startswith("call "):
            toks = _tokenize_batch(line[5:])
            if not toks:
                continue
            target = _expand_batch_vars(_unquote(toks[0]), variables)
            is_helper = (toks[0].lower() == "%helper%"
                         or "helper" in os.path.basename(target).lower())
            if not is_helper or len(toks) < 9:
                continue
            out_raw = variables.get("temp", "")
            out = _expand_batch_vars(_unquote(out_raw), variables)
            if not os.path.isabs(out):
                out = os.path.join(base_dir, out)
            params = [p for p in variables.get("params", "").split() if p]
            volume = params[0] if len(params) > 0 else "100"
            modulation = params[1] if len(params) > 1 else "0"
            tempo = params[2] if len(params) > 2 else "!100"
            pitch_string = "".join(params[3:]) if len(params) > 3 else "AA"
            in_raw = _expand_batch_vars(_unquote(toks[1]), variables)
            if in_raw and not os.path.isabs(in_raw):
                in_raw = os.path.join(base_dir, in_raw)
            args = [
                in_raw,
                out,
                toks[2],
                variables.get("vel", "100").strip('"'),
                variables.get("flag", "").strip('"'),
                toks[5],
                toks[6],
                toks[7],
                toks[8],
                volume,
                modulation,
                tempo,
                pitch_string,
            ]
            # (pitchbend strings never contain spaces; the join above is a no-op)
            stp = variables.get("stp", "0").strip('"')
            env = variables.get("env", "").strip('"')
            steps.append(BatStep(args, out, line_no,
                                 float(stp) if _is_number(stp) else 0.0, env,
                                 variables.get("vel", "100").strip('"'), "melos"))
            continue
        # direct `%tool%` invocation (`$direct` notes) -- counted but not ours
        toks = _tokenize_batch(line)
        if toks:
            first = _expand_batch_vars(_unquote(toks[0]), variables).lower()
            tool = variables.get("tool", "").strip('"').lower()
            if toks[0].lower() == "%tool%" or (tool and os.path.basename(first) == os.path.basename(tool)):
                pass
    out_var = variables.get("output", "").strip('"')
    if out_var:
        output_path = out_var if os.path.isabs(out_var) else os.path.join(base_dir, out_var)
    return BatInfo(path, batch_id, steps, output_path, mtime_ns)


def find_temp_bat(out_file, in_file, extra=None):
    cands = []
    if extra:
        cands.append(extra)
    for p in (out_file, in_file):
        if p:
            cands.append(os.path.join(os.path.dirname(os.path.abspath(p)), "temp.bat"))
    cands.append(os.path.join(os.getcwd(), "temp.bat"))
    seen = set()
    parsed = []
    for c in cands:
        key = os.path.normcase(os.path.abspath(c))
        if key in seen or not os.path.isfile(c):
            continue
        seen.add(key)
        try:
            parsed.append(parse_temp_bat(c))
        except Exception as exc:
            log("temp.bat parse failed (%s): %s" % (c, exc), "warn")
    if not parsed:
        return None
    if out_file:
        for info in parsed:
            if info.step_for_out(out_file) is not None:
                return info
    # newest active batch as fallback
    parsed.sort(key=lambda i: i.mtime_ns, reverse=True)
    return parsed[0]


# --------------------------------------------------------------------------- #
# voicebank indexing / alias resolution
# --------------------------------------------------------------------------- #
SUBBANK_PRIO = ["- cv", "cv&vc", "v v", "vc_ex", "v R"]


def _parse_presamp_ini(path):
    """`presamp.ini` -> (syllable->vowel class, syllable->consonant class).

    Same rules as `tools/build_cvvc_prompt.py::load_bank` (which stays the
    reference implementation for the V6 prompt); duplicated here so the fast
    cache-hit path does not import scipy (build_cvvc_prompt -> loudness pulls in
    `scipy.signal`, ~2.4 s per process).
    """
    vowels, consonants = {}, {}
    if not os.path.isfile(path):
        return vowels, consonants
    raw = open(path, "rb").read()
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
    for line in (text or "").splitlines():
        if "=" in line:
            p = line.split("=")
            if len(p) == 3 and p[0] == p[1]:
                vowels.setdefault(p[0].strip(), p[0].strip())
    return vowels, consonants


def load_bank_entries(bank):
    """(alias -> OtoEntry, presamp vowels, presamp consonants) for the whole bank."""
    import build_prompt as bp
    entries = {}
    for name in SUBBANK_PRIO:
        p = os.path.join(bank, name, "oto.ini")
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            continue
        for e in bp.parse_oto_file(p):
            entries.setdefault(e.alias, e)
    vowels, consonants = _parse_presamp_ini(os.path.join(bank, "presamp.ini"))
    return entries, vowels, consonants


def _bank_index_path(bank):
    """Pickle path for the parsed oto/presamp index (keyed by file stamps).

    Parsing the five `oto.ini` files takes ~2.8 s on the shipped bank, which
    dominates a cache-hit resampler call.  The parsed index is a pure function of
    the bank files, so cache it next to the phrase cache (mtime+size stamped).
    """
    import hashlib
    h = hashlib.sha1()
    h.update(str(cfg().get("sampler_version", "")).encode())
    rels = [os.path.join(bank, "presamp.ini")]
    rels += [os.path.join(bank, sub, "oto.ini") for sub in SUBBANK_PRIO]
    for rel in rels:
        try:
            st = os.stat(rel)
            h.update(("%s|%d|%d\n" % (os.path.basename(os.path.dirname(rel)) + "/" +
                                      os.path.basename(rel), st.st_size, st.st_mtime_ns)).encode())
        except OSError:
            h.update(("%s|missing\n" % rel).encode())
    cache_dir = cfg().get("cache_dir") or os.path.join(repo_root(), "_research", "p0", "cache")
    return os.path.join(cache_dir, "bank", h.hexdigest()[:16] + ".pkl")


def load_bank_index(bank):
    global _PROMPT_CACHE
    key = os.path.normcase(os.path.abspath(bank))
    if key in _PROMPT_CACHE:
        return _PROMPT_CACHE[key]
    import pickle
    entries = None
    vowels = consonants = None
    use_cache = str(os.environ.get("MUREKA_BANK_CACHE", "1")).lower() not in ("0", "false", "no")
    pkl = _bank_index_path(bank) if use_cache else None
    if pkl and os.path.isfile(pkl):
        try:
            with open(pkl, "rb") as f:
                blob = pickle.load(f)
            entries, vowels, consonants = blob["entries"], blob["vowels"], blob["consonants"]
            if entries:
                log("bank index loaded from %s (%d aliases)" % (os.path.basename(pkl), len(entries)))
        except Exception as exc:
            log("bank index cache unreadable (%s); reparsing" % exc, "warn")
            entries = None
    if entries is None:
        entries, vowels, consonants = load_bank_entries(bank)
        if pkl:
            try:
                _ensure_dir(os.path.dirname(pkl))
                tmp = "%s.%d.tmp" % (pkl, os.getpid())
                with open(tmp, "wb") as f:
                    pickle.dump({"entries": entries, "vowels": vowels,
                                 "consonants": consonants}, f, protocol=4)
                os.replace(tmp, pkl)
                log("bank index cached to %s (%d aliases)" % (os.path.basename(pkl), len(entries)))
            except Exception as exc:
                log("could not write bank index cache: %s" % exc, "warn")
    by_path = {}
    by_name = {}
    by_size = {}
    for alias, e in entries.items():
        if e.set_dir and not os.path.isabs(e.set_dir):
            e.set_dir = os.path.join(bank, e.set_dir)
        p = os.path.normpath(os.path.join(e.set_dir, e.wav))
        by_path.setdefault(os.path.normcase(p), []).append((alias, e, p))
        by_name.setdefault(os.path.basename(p).lower(), []).append((alias, e, p))
        try:
            sz = os.path.getsize(p)
            by_size.setdefault(sz, set()).add(os.path.normcase(p))
        except OSError:
            pass
    idx = dict(entries=entries, vowels=vowels, consonants=consonants,
               by_path=by_path, by_name=by_name, by_size=by_size, bank=bank,
               size_to_entries={})
    _PROMPT_CACHE[key] = idx
    return idx


def _suffix_table(c):
    out = {}
    for kv in str(c["suffixes"]).split(","):
        if ":" in kv:
            k, v = kv.split(":", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out or {"B3": 59.195}


def strip_pitch_suffix(alias, suffixes):
    for suf in sorted(suffixes, key=len, reverse=True):
        tail = "_" + suf
        if alias.endswith(tail):
            return alias[: -len(tail)]
    return alias


def alias_kind(alias, suffixes):
    """Return (kind, syllable|None): 'start' / 'cv' / 'vc' / 'rest'."""
    base = strip_pitch_suffix(alias, suffixes)
    if base.startswith("- "):
        return "start", base[2:].strip()
    if base.startswith("-"):
        return "start", base[1:].strip()
    if base.startswith("_") and len(base) > 1:
        base = base[1:]
    if " " in base:
        a, b = base.split(" ", 1)
        a, b = a.strip(), b.strip()
        # `vowel R/R0` = release/breath tail; `prev cons|vowel` = VC/VV
        if b.upper().startswith("R"):
            return "rest", None
        return "vc", None
    return "cv", base


class AliasMatch:
    __slots__ = ("alias", "entry", "kind", "syllable", "score", "wav")

    def __init__(self, alias, entry, kind, syllable, score, wav):
        self.alias = alias
        self.entry = entry
        self.kind = kind
        self.syllable = syllable
        self.score = score
        self.wav = wav


def _wav_candidates(in_file, idx):
    if not in_file or not os.path.isfile(in_file):
        return []
    p = os.path.normcase(os.path.normpath(os.path.abspath(in_file)))
    if p in idx["by_path"]:
        return idx["by_path"][p]
    bn = os.path.basename(p).lower()
    if bn in idx["by_name"]:
        return idx["by_name"][bn]
    # `src-<hash>.wav` copies made by OpenUtau's VoicebankFiles.CopySourceTemp are
    # byte copies of the voicebank wav, so match by size + content prefix.
    try:
        size = os.path.getsize(in_file)
    except OSError:
        return []
    paths = idx["by_size"].get(size)
    if not paths:
        return []
    if len(paths) > 1:
        head = open(in_file, "rb").read(4096)
        matched = []
        for q in paths:
            try:
                with open(q, "rb") as f:
                    if f.read(4096) == head:
                        matched.append(q)
            except OSError:
                pass
        paths = set(matched) if matched else paths
    out = []
    for q in paths:
        out.extend(idx["by_path"].get(q, []))
    return out


def resolve_alias(in_file, rec: ResamplerArgs, idx, suffixes):
    cands = _wav_candidates(in_file, idx)
    if not cands:
        return None
    best = None
    for alias, e, p in cands:
        kind, syl = alias_kind(alias, suffixes)
        if kind == "rest":
            score = 60.0
        else:
            score = abs(float(e.offset) - rec.offset)
            score += 0.5 * abs(float(e.fixed) - max(0.0, rec.consonant))
            if (float(e.cutoff) < 0) == (rec.cutoff < 0):
                score += 0.5 * abs(float(e.cutoff) - rec.cutoff)
            else:
                score += 500.0
            if kind == "cv":
                score -= 8.0
            if alias == "- " + str(syl):
                score -= 4.0
        if best is None or score < best.score:
            best = AliasMatch(alias, e, kind, syl, score, p)
    if best is not None and best.score > 800:
        log("alias match is poor (score=%.0f alias=%s); continuing" % (best.score, best.alias), "warn")
    return best


def token_for_syllable(syl, phoneset, tone):
    if not syl:
        return None
    base = syl
    order = [tone, 5, 1, 2, 3, 4]
    seen = set()
    for t in order:
        if t in seen:
            continue
        seen.add(t)
        c = "zh_%s%d" % (base, t)
        if c in phoneset:
            return c
    # OOV: nearest phoneset token (difflib), documented fallback
    import difflib
    near = difflib.get_close_matches("zh_" + base, phoneset, n=3, cutoff=0.4)
    if near:
        log("OOV syllable %r -> nearest token %r" % (syl, near[0]), "warn")
        return near[0]
    return None


# --------------------------------------------------------------------------- #
# prompt (V6) + target meta
# --------------------------------------------------------------------------- #
def build_prompt(c, target_phrases, work_dir):
    """Run tools/build_cvvc_prompt.py (V6) on this phrase's notes; return paths."""
    import build_cvvc_prompt as bcp
    _ensure_dir(work_dir)
    score = {
        "index": "mureka_p0_prompt",
        "language": "Mandarin",
        "phoneme": " ".join(t for t, _d, _p in target_phrases),
        "duration": " ".join("%.3f" % (d / 1000.0) for _t, d, _p in target_phrases),
        "note_pitch": " ".join(str(int(round(p))) for _t, _d, p in target_phrases),
        "note_type": " ".join("2" for _ in target_phrases),
    }
    score_path = os.path.join(work_dir, "prompt_score.json")
    with open(score_path, "w", encoding="utf-8") as f:
        json.dump([score], f, ensure_ascii=False, indent=1)
    out_wav = os.path.join(work_dir, "prompt_24k.wav")
    out_meta = os.path.join(work_dir, "prompt_meta.json")
    audit = os.path.join(work_dir, "prompt_audit.json")
    argv = [
        "--bank", c["bank"], "--score", score_path,
        "--out-wav", out_wav, "--out-meta", out_meta, "--audit-json", audit,
        "--phoneset", c["phoneset"],
        "--pitch-mode", str(c["pitch_mode"]),
        "--max-shift", str(c["max_shift"]),
        "--cv-body-ms", str(c["cv_body_ms"]),
        "--tail-silence-ms", str(c["tail_silence_ms"]),
        "--target-lufs", str(c["prompt_lufs"]),
        "--suffixes", str(c["suffixes"]),
    ]
    rc = bcp.main(argv)
    if rc != 0 or not os.path.isfile(out_wav):
        raise RuntimeError("build_cvvc_prompt failed (rc=%r)" % rc)
    return out_wav, out_meta, audit


def build_target_meta(c, notes, step_segments, work_dir):
    """Build svs/v1 target metadata (melody control) + UTAU pitchbend F0.

    `notes`: [(token, dur_ms, pitch_midi)] in phrase order.
    `step_segments`: [(note_index, start_ms, dur_ms, pitch_midi, tempo, pitch_b64)]
    covering the same timeline (a note can own several phonemes).
    """
    import score_to_meta as s2m
    _ensure_dir(work_dir)
    score = {
        "index": "mureka_p0_target",
        "language": "Mandarin",
        "time_start_ms": 0.0,
        "notes": [],
    }
    cur = 0.0
    for token, dur_ms, pitch in notes:
        score["notes"].append({
            "start_ms": cur,
            "dur_ms": float(dur_ms),
            "pitch_midi": int(round(pitch)),
            "phone": token,
        })
        cur += float(dur_ms)
    seg = s2m.build_meta(score, phoneset_path=c["phoneset"], control="melody",
                         f0_mode="on", fill_gaps=False, dur_decimals=2, tone_default=c["tone_default"])
    # Replace score_to_meta's per-note constant f0 with the decoded pitchbend
    # curve (design §5.3): 5-tick grid -> cents -> linear interp at 50 fps.
    durs = [float(x) for x in seg["duration"].split()]
    frames = int(sum(durs) * SR_MODEL / HOP)
    if frames != len(seg["f0"].split()):
        frames = len(seg["f0"].split())
    seg["f0"] = " ".join("%.1f" % v for v in _f0_from_pitchbend(frames, durs, step_segments))
    path = os.path.join(work_dir, "target_meta.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump([seg], f, ensure_ascii=False, indent=1)
    return path, seg


def _f0_from_pitchbend(frames, durs, segments):
    """Evaluate the UTAU pitch curve on the 50 fps target grid.

    The phrase timeline is tiled by the per-phoneme segments; each segment carries
    `tone` (note pitch), `tempo` and the decoded cents stream on a 5-tick grid
    (`5 * 60000 / (480 * tempo)` ms per point), starting at the segment start.
    """
    times = np.array([(i + 0.5) * HOP / SR_MODEL for i in range(frames)], dtype=np.float64)
    starts = np.concatenate([[0.0], np.cumsum(durs)[:-1]])
    bounds = np.cumsum(durs)
    f0 = np.zeros(frames, dtype=np.float64)
    for note_idx, seg_start, seg_dur, tone, tempo, pb in segments:
        pts = pitch_string_to_cents(pb)
        grid_ms = tempo_tick_to_ms(tempo, PITCH_GRID_TICKS)
        t0 = seg_start / 1000.0
        t1 = (seg_start + seg_dur) / 1000.0
        if t1 <= t0:
            continue
        sel = (times >= t0) & (times < t1)
        if not np.any(sel):
            continue
        grid_t = t0 + np.arange(len(pts)) * (grid_ms / 1000.0)
        # the decoded stream ends with a synthetic 0-cents point at the segment end
        if len(grid_t) < 2:
            cents = np.zeros(np.count_nonzero(sel))
        else:
            cents = np.interp(times[sel], grid_t, np.asarray(pts, dtype=np.float64))
        f0[sel] = midi_to_hz(tone) * (2.0 ** (cents / 1200.0))
    # rests (note_type 1) stay 0; segments don't cover them
    return f0


# --------------------------------------------------------------------------- #
# synthesis over HTTP + 24k -> 44.1k + slicing
# --------------------------------------------------------------------------- #
def rel_to_root(c, path):
    root = os.path.abspath(c["root"])
    p = os.path.abspath(path)
    try:
        rel = os.path.relpath(p, root)
    except ValueError:
        return p.replace(os.sep, "/")
    if rel.startswith(".."):
        log("path %s is outside --root %s; passing as-is (server may deny)" % (p, root), "warn")
        return p.replace(os.sep, "/")
    return rel.replace(os.sep, "/")


def http_health(c):
    try:
        with urllib.request.urlopen(c["server_url"] + "/v1/health", timeout=3) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def synthesize(c, prompt_wav, prompt_meta, target_meta, out_wav, work_dir):
    req = {
        "api": "svs/v1",
        "prompt": {"audio": rel_to_root(c, prompt_wav), "meta": rel_to_root(c, prompt_meta)},
        "target": {"meta": rel_to_root(c, target_meta)},
        "params": {
            "steps": int(c["steps"]),
            "cfg": float(c["cfg"]),
            "control": str(c["control"]),
            "cache": bool(c["cache_accel"]),
            "seed": int(c["seed"]),
        },
        "output": {"wav": rel_to_root(c, out_wav)},
    }
    _ensure_dir(os.path.dirname(os.path.abspath(out_wav)))
    body = json.dumps(req, ensure_ascii=False).encode("utf-8")
    r = urllib.request.Request(c["server_url"] + "/v1/synthesize", data=body, method="POST",
                               headers={"Content-Type": "application/json; charset=utf-8"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=float(c["http_timeout_s"])) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError("svs_serve HTTP %d: %s" % (exc.code, detail))
    wall = time.time() - t0
    if not payload.get("ok"):
        raise RuntimeError("svs_serve error: %s" % json.dumps(payload.get("error"), ensure_ascii=False))
    res = payload.get("result", {})
    wav_info = res.get("wav", {})
    frames = (res.get("frames") or {}).get("target")
    if wav_info.get("samples") and frames and wav_info["samples"] != frames * HOP:
        log("contract violation: samples=%s frames=%s" % (wav_info["samples"], frames), "warn")
    if not os.path.isfile(out_wav):
        raise RuntimeError("svs_serve did not write %s" % out_wav)
    return dict(wall_s=round(wall, 3), frames=frames, timings=res.get("timings_ms"),
                payload=req)


def resample_24k_to_44k(x):
    try:
        from scipy.signal import resample_poly
        return resample_poly(np.asarray(x, dtype=np.float64), 147, 80).astype(np.float32)
    except Exception as exc:  # pragma: no cover - scipy is present in this project
        log("scipy resample_poly unavailable (%s); falling back to linear interp" % exc, "warn")
        n_out = int(round(len(x) * SR_TRANSFER / SR_MODEL))
        src = np.arange(len(x), dtype=np.float64)
        dst = np.linspace(0, len(x) - 1, n_out)
        return np.interp(dst, src, x).astype(np.float32)


def normalize_delivery(c, x):
    import loudness
    y, info = loudness.normalize(np.asarray(x, dtype=np.float32), SR_TRANSFER,
                                 target_lufs=float(c["deliver_lufs"]),
                                 tp_max=float(c["deliver_tp"]))
    return y, info


def slice_bounds(lengths_ms, total_samples):
    bounds = [0]
    cum = 0.0
    for ms in lengths_ms:
        cum += float(ms)
        b = int(round(cum * SR_TRANSFER / 1000.0))
        bounds.append(b)
    bounds[-1] = total_samples
    for i in range(1, len(bounds)):
        if bounds[i] < bounds[i - 1]:
            bounds[i] = bounds[i - 1]
    return bounds


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #
def model_fingerprint(c):
    p = c["model"]
    try:
        st = os.stat(p)
        return "%s|%d|%d" % (os.path.basename(p), st.st_size, st.st_mtime_ns)
    except OSError:
        return "%s|missing" % os.path.basename(str(p))


def phrase_cache_key(c, steps):
    import hashlib
    h = hashlib.sha1()
    h.update(("mureka-sampler/" + str(c["sampler_version"]) + "\n").encode())
    h.update(("bank=" + os.path.normcase(os.path.abspath(c["bank"])) + "\n").encode())
    try:
        presamp = os.path.join(c["bank"], "presamp.ini")
        st = os.stat(presamp)
        h.update(("presamp=%d|%d\n" % (st.st_size, st.st_mtime_ns)).encode())
    except OSError:
        pass
    h.update(("model=" + model_fingerprint(c) + "\n").encode())
    params = dict(steps=int(c["steps"]), cfg=float(c["cfg"]), control=c["control"],
                  seed=int(c["seed"]), tone_default=int(c["tone_default"]),
                  pitch_mode=c["pitch_mode"], max_shift=float(c["max_shift"]),
                  cv_body_ms=float(c["cv_body_ms"]), tail_silence_ms=float(c["tail_silence_ms"]),
                  prompt_lufs=float(c["prompt_lufs"]), deliver_lufs=float(c["deliver_lufs"]),
                  suffixes=str(c["suffixes"]))
    h.update(("params=" + json.dumps(params, sort_keys=True) + "\n").encode())
    for st in steps:
        item = dict(st["rec"].canonical())
        item["stp"] = round(st["stp"], 3)
        item["alias"] = st["alias"]
        item["sample"] = os.path.basename(st["sample"]) if st.get("sample") else ""
        item["oto"] = [round(float(v), 3) for v in st.get("oto", ())]
        h.update((json.dumps(item, sort_keys=True) + "\n").encode())
    return h.hexdigest()[:20]


def cache_entry_dir(c, key):
    return os.path.join(c["cache_dir"], "phrases", key)


def cache_load(c, key):
    d = cache_entry_dir(c, key)
    wav = os.path.join(d, "phrase_44k.wav")
    meta = os.path.join(d, "meta.json")
    if not (os.path.isfile(wav) and os.path.isfile(meta)):
        return None
    try:
        with open(meta, "r", encoding="utf-8") as f:
            info = json.load(f)
        sr, x = read_wav(wav)
        if sr != SR_TRANSFER:
            return None
        info["_wav"] = x
        return info
    except Exception as exc:
        log("cache entry unreadable (%s): %s" % (d, exc), "warn")
        return None


def cache_store(c, key, audio, info, artifacts=None):
    d = cache_entry_dir(c, key)
    _ensure_dir(d)
    write_wav16(os.path.join(d, "phrase_44k.wav"), SR_TRANSFER, audio)
    for name, src in (artifacts or {}).items():
        if src and os.path.isfile(src):
            try:
                with open(src, "rb") as fi, open(os.path.join(d, name), "wb") as fo:
                    fo.write(fi.read())
            except OSError:
                pass
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)


# --------------------------------------------------------------------------- #
# prompt work dir per pass
# --------------------------------------------------------------------------- #
def pass_work_dir(c, batch_id):
    return os.path.join(c["state_dir"], batch_id)


# --------------------------------------------------------------------------- #
# phrase synthesis (once per pass)
# --------------------------------------------------------------------------- #
def plan_phrase(c, steps):
    """Turn per-phoneme protocol calls into notes + prompt/target inputs.

    P0 rule: one resampler call == one phoneme of the phrase. CV/`- CV` aliases
    start a new target note; VC/VV calls merge their duration into the previous
    note (single target token per note, as required by `svs/v1`).
    """
    idx = load_bank_index(c["bank"])
    suffixes = _suffix_table(c)
    phoneset = set(json.load(open(c["phoneset"], encoding="utf-8")))
    notes = []            # [token, dur_ms, pitch]
    step_segments = []    # (note_idx, start_ms, dur_ms, pitch, tempo, pb)
    step_note = []
    prev_token = None
    prev_syl = None
    cur = 0.0
    info_steps = []
    for st in steps:
        rec = st["rec"]
        m = resolve_alias(rec.in_file, rec, idx, suffixes)
        kind, syl = ("none", None)
        if m is not None:
            kind, syl = m.kind, m.syllable
        if kind in ("vc", "rest") and notes:
            # a transition sample: it belongs to the note it leads into (or the
            # previous note's release); P0 folds its duration into the previous
            # target note instead of emitting a second token.
            n = len(notes) - 1
            notes[n][1] += float(rec.length)
            step_note.append(n)
            step_segments.append((n, cur, float(rec.length), rec.tone, rec.tempo, rec.pitch_string))
            cur += float(rec.length)
            info_steps.append(dict(step=st, alias=(m.alias if m else None), kind=kind,
                                   syllable=syl, note=n))
            continue
        token = token_for_syllable(syl, phoneset, int(c["tone_default"]))
        if token is None:
            token = str(c["fallback_token"])
            log("unresolved phoneme for in=%s alias=%s -> fallback %s"
                % (os.path.basename(rec.in_file), (m.alias if m else None), token), "warn")
        if kind == "rest" and not notes:
            # leading rest: keep as its own (silent-ish) note
            pass
        notes.append([token, float(rec.length), float(rec.tone)])
        n = len(notes) - 1
        step_note.append(n)
        step_segments.append((n, cur, float(rec.length), rec.tone, rec.tempo, rec.pitch_string))
        cur += float(rec.length)
        prev_token, prev_syl = token, syl
        info_steps.append(dict(step=st, alias=(m.alias if m else None), kind=kind,
                               syllable=syl, note=n))
    return dict(notes=notes, step_segments=step_segments, step_note=step_note,
                alias_info=info_steps, total_ms=cur)


def render_phrase(c, key, steps, batch_id):
    """Synthesize the phrase once and return cache-entry info (with 44.1k audio)."""
    t_start = time.time()
    work = os.path.join(pass_work_dir(c, batch_id), "phrase")
    _ensure_dir(work)
    plan = plan_phrase(c, steps)
    if not plan["notes"]:
        raise RuntimeError("phrase plan produced no notes")
    t_plan = time.time()
    prompt_wav, prompt_meta, prompt_audit = build_prompt(c, plan["notes"], work)
    t_prompt = time.time()
    target_meta, seg = build_target_meta(c, plan["notes"], plan["step_segments"], work)
    out24 = os.path.join(work, "phrase_24k.wav")
    synth_info = synthesize(c, prompt_wav, prompt_meta, target_meta, out24, work)
    t_synth = time.time()
    sr, x24 = read_wav(out24)
    if sr != SR_MODEL:
        log("unexpected synthesis sample rate %d (expected %d)" % (sr, SR_MODEL), "warn")
    x44 = resample_24k_to_44k(x24)
    x44, loud_info = normalize_delivery(c, x44)
    t_norm = time.time()
    lengths = [float(st["rec"].length) for st in steps]
    bounds = slice_bounds(lengths, len(x44))
    info = {
        "key": key,
        "batch_id": batch_id,
        "steps": [
            dict(
                index=i,
                out=st["out"],
                length_ms=float(st["rec"].length),
                note=int(plan["step_note"][i]),
                alias=plan["alias_info"][i]["alias"],
                kind=plan["alias_info"][i]["kind"],
                tone=int(st["rec"].tone),
                tempo=float(st["rec"].tempo),
                pitch_string=st["rec"].pitch_string,
                in_file=os.path.basename(str(st["rec"].in_file)),
            ) for i, st in enumerate(steps)
        ],
        "notes": plan["notes"],
        "bounds": bounds,
        "total_samples": int(len(x44)),
        "loudness": loud_info,
        "timings_ms": {
            "plan": round((t_plan - t_start) * 1000, 1),
            "prompt": round((t_prompt - t_plan) * 1000, 1),
            "synth": round((t_synth - t_prompt) * 1000, 1),
            "normalize": round((t_norm - t_synth) * 1000, 1),
            "total": round((t_norm - t_start) * 1000, 1),
        },
        "svs": {k: synth_info[k] for k in ("wall_s", "frames")},
        "sampler_version": c["sampler_version"],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    cache_store(c, key, x44, info, artifacts={
        "prompt_24k.wav": prompt_wav,
        "prompt_meta.json": prompt_meta,
        "prompt_audit.json": prompt_audit,
        "target_meta.json": target_meta,
        "phrase_24k.wav": out24,
    })
    info["_wav"] = x44
    return info


def write_slice_from_cache(c, info, index, out_file):
    x = info["_wav"]
    bounds = info["bounds"]
    if index >= len(bounds) - 1:
        raise IndexError("slice index %d out of range" % index)
    a, b = bounds[index], bounds[index + 1]
    write_wav16(out_file, SR_TRANSFER, x[a:b])
    return max(0, b - a)


# --------------------------------------------------------------------------- #
# single-note fallback (no temp.bat / timeout)
# --------------------------------------------------------------------------- #
def render_single(c, rec: ResamplerArgs):
    """Degraded path: synthesize one note from its own sample (design §4.8 risk 1)."""
    work = os.path.join(c["state_dir"], "single", "%d_%d" % (os.getpid(), int(time.time() * 1000)))
    _ensure_dir(work)
    idx = load_bank_index(c["bank"])
    suffixes = _suffix_table(c)
    phoneset = set(json.load(open(c["phoneset"], encoding="utf-8")))
    m = resolve_alias(rec.in_file, rec, idx, suffixes)
    syl = m.syllable if m is not None else None
    token = token_for_syllable(syl, phoneset, int(c["tone_default"])) or str(c["fallback_token"])
    notes = [[token, float(rec.length), float(rec.tone)]]
    segments = [(0, 0.0, float(rec.length), rec.tone, rec.tempo, rec.pitch_string)]
    prompt_wav, prompt_meta, _audit = build_prompt(c, notes, work)
    target_meta, _seg = build_target_meta(c, notes, segments, work)
    out24 = os.path.join(work, "single_24k.wav")
    synthesize(c, prompt_wav, prompt_meta, target_meta, out24, work)
    _sr, x24 = read_wav(out24)
    x44 = resample_24k_to_44k(x24)
    x44, _ = normalize_delivery(c, x44)
    n = int(round(float(rec.length) * SR_TRANSFER / 1000.0))
    if n > len(x44):
        x44 = np.concatenate([x44, np.zeros(n - len(x44), dtype=np.float32)])
    write_wav16(rec.out_file, SR_TRANSFER, x44[:n])
    log("single-note fallback rendered %s (%d samples, token=%s)"
        % (os.path.basename(rec.out_file), n, token), "warn")
    return dict(alias=(m.alias if m else None), token=token)


# --------------------------------------------------------------------------- #
# resampler role
# --------------------------------------------------------------------------- #
def _pending_path(c, batch_id):
    return os.path.join(pass_work_dir(c, batch_id), "pending")


def _done_path(c, batch_id):
    return os.path.join(pass_work_dir(c, batch_id), "done.json")


def _lock_path(c, batch_id):
    return os.path.join(pass_work_dir(c, batch_id), "synthesis.lock")


def _acquire_lock(path, stale_s=600.0):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            age = time.time() - os.stat(path).st_mtime
        except OSError:
            return False
        if age > stale_s:
            log("removing stale synthesis lock %s" % path, "warn")
            try:
                os.remove(path)
            except OSError:
                pass
            return _acquire_lock(path, stale_s)
        return False


def _read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json_atomic(path, obj):
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _wait_for_done(c, batch_id, wait_ms):
    done = _done_path(c, batch_id)
    deadline = time.time() + wait_ms / 1000.0
    while time.time() < deadline:
        info = _read_json(done)
        if info is not None:
            return info
        time.sleep(float(c["poll_ms"]) / 1000.0)
    return None


def run_resampler(argv):
    t0 = time.time()
    rec = ResamplerArgs(argv)
    out_file = os.path.abspath(rec.out_file)
    rec.out_file = out_file
    if os.path.basename(out_file).lower() == "nul" or out_file.strip().lower() in ("nul", "\\\\.\\nul", "/dev/null"):
        log("resampler called with a null output sink; nothing to do", "warn")
        return 0
    _ensure_dir(os.path.dirname(os.path.abspath(out_file)))
    c = cfg()
    try:
        bat = find_temp_bat(out_file, rec.in_file, c.get("temp_bat"))
        if bat is None or bat.expected_steps == 0:
            log("no temp.bat pass found -> single-note fallback", "warn")
            meta = render_single(c, rec)
            log_event(role="resampler", mode="single", out=os.path.basename(out_file),
                      wall_ms=round((time.time() - t0) * 1000), http=True,
                      alias=meta.get("alias"), token=meta.get("token"))
            return 0
        st = bat.step_for_out(out_file)
        if st is None:
            log("out file not listed in temp.bat %s -> single-note fallback" % bat.path, "warn")
            render_single(c, rec)
            log_event(role="resampler", mode="single_missing", out=os.path.basename(out_file),
                      wall_ms=round((time.time() - t0) * 1000), http=True, batch=bat.batch_id)
            return 0
        # rebuild the step list from temp.bat (it has the phrase order) but keep
        # the freshly parsed 13 args: temp.bat may be a hair stale for the
        # params we already received on the command line.
        ordered = []
        idx = load_bank_index(c["bank"])
        suffixes = _suffix_table(c)
        for s in bat.steps:
            r = ResamplerArgs(s.args)
            m = resolve_alias(r.in_file, r, idx, suffixes)
            ordered.append(dict(
                rec=r, out=os.path.abspath(s.out), stp=float(s.stp), bat_step=s,
                alias=(m.alias if m else None), kind=(m.kind if m else "none"),
                syllable=(m.syllable if m else None),
                sample=(m.wav if m else None),
                oto=((m.entry.offset, m.entry.fixed, m.entry.cutoff,
                      m.entry.preutterance, m.entry.overlap) if m else ()),
            ))
        # our own call is authoritative for its own slot
        my_index = None
        for i, s in enumerate(ordered):
            if _norm_path(s["out"]) == _norm_path(out_file):
                m_best = resolve_alias(rec.in_file, rec, idx, suffixes)
                ordered[i] = dict(rec=rec, out=out_file, stp=float(st.stp),
                                  bat_step=st, alias=(m_best.alias if m_best else None),
                                  kind=(m_best.kind if m_best else "none"),
                                  syllable=(m_best.syllable if m_best else None),
                                  sample=(m_best.wav if m_best else None),
                                  oto=((m_best.entry.offset, m_best.entry.fixed,
                                        m_best.entry.cutoff, m_best.entry.preutterance,
                                        m_best.entry.overlap) if m_best else ()),
                                  )
                my_index = i
                break
        if my_index is None:
            raise RuntimeError("could not map %s onto a temp.bat step" % out_file)
        cache_key = phrase_cache_key(c, ordered)
        cached = cache_load(c, cache_key)
        if cached is not None:
            n = write_slice_from_cache(c, cached, my_index, out_file)
            log("cache hit %s idx=%d (%d samples, %.0f ms)"
                % (cache_key, my_index, n, (time.time() - t0) * 1000))
            log_event(role="resampler", mode="cache", cache=True, http=False,
                      batch=bat.batch_id, key=cache_key, index=my_index,
                      out=os.path.basename(out_file),
                      wall_ms=round((time.time() - t0) * 1000), samples=n)
            return 0
        # register this call, then wait for the rest of the pass
        batch_dir = pass_work_dir(c, bat.batch_id)
        pending = _pending_path(c, bat.batch_id)
        _ensure_dir(pending)
        _write_json_atomic(os.path.join(pending, "%03d.json" % (my_index if my_index is not None else 99)),
                           dict(index=my_index, out=os.path.abspath(out_file),
                                arrived=round(time.time(), 3)))
        done = _read_json(_done_path(c, bat.batch_id))
        if done is None:
            deadline = time.time() + float(c["pass_wait_ms"]) / 1000.0
            while time.time() < deadline:
                done = _read_json(_done_path(c, bat.batch_id))
                if done is not None:
                    break
                arrived = len([n for n in os.listdir(pending) if n.endswith(".json")])
                if arrived >= bat.expected_steps:
                    if _acquire_lock(_lock_path(c, bat.batch_id)):
                        try:
                            done = _read_json(_done_path(c, bat.batch_id))
                            if done is None:
                                log("pass %s complete (%d/%d): synthesizing phrase"
                                    % (bat.batch_id, arrived, bat.expected_steps))
                                info = render_phrase(c, cache_key, ordered, bat.batch_id)
                                done = dict(key=cache_key, batch=bat.batch_id,
                                            bounds=info["bounds"],
                                            total_samples=info["total_samples"],
                                            timings=info["timings_ms"],
                                            svs=info["svs"], http=True)
                                _write_json_atomic(_done_path(c, bat.batch_id), done)
                                log_event(role="resampler", mode="pass", cache=False, http=True,
                                          batch=bat.batch_id, key=cache_key,
                                          steps=bat.expected_steps,
                                          wall_ms=round((time.time() - t0) * 1000),
                                          timings=info["timings_ms"], svs=info["svs"])
                        finally:
                            try:
                                os.remove(_lock_path(c, bat.batch_id))
                            except OSError:
                                pass
                        break
                time.sleep(float(c["poll_ms"]) / 1000.0)
        if done is None:
            log("pass %s timed out -> single-note fallback" % bat.batch_id, "warn")
            render_single(c, rec)
            log_event(role="resampler", mode="timeout", cache=False, http=True,
                      batch=bat.batch_id, out=os.path.basename(out_file),
                      wall_ms=round((time.time() - t0) * 1000))
            return 0
        # copy our slice out of the finished phrase
        entry = cache_load(c, done["key"])
        if entry is None:
            raise RuntimeError("phrase finished but cache entry %s is missing" % done["key"])
        n = write_slice_from_cache(c, entry, my_index, out_file)
        log("pass %s slice %d -> %s (%d samples, %.0f ms)"
            % (bat.batch_id, my_index, os.path.basename(out_file), n, (time.time() - t0) * 1000))
        log_event(role="resampler", mode="pass_wait", cache=False, http=False,
                  batch=bat.batch_id, key=done.get("key"), index=my_index,
                  out=os.path.basename(out_file), wall_ms=round((time.time() - t0) * 1000),
                  samples=n)
        return 0
    except Exception as exc:
        log_error("resampler failed: %s\n%s" % (exc, traceback.format_exc()))
        log("resampler FAILED (%s); writing silence to %s" % (exc, out_file), "error")
        try:
            write_silence(out_file, max(1.0, rec.length))
        except Exception:
            pass
        log_event(role="resampler", mode="error", error=str(exc),
                  out=os.path.basename(out_file), wall_ms=round((time.time() - t0) * 1000))
        return 0


# --------------------------------------------------------------------------- #
# wavtool role
# --------------------------------------------------------------------------- #
def _soft_clip(x):
    """melos-style transparent soft clip: identity below 0.95, tanh knee above."""
    thr, ceil = 0.95, 0.999
    ax = np.abs(x)
    out = x.copy()
    over = ax > thr
    if np.any(over):
        knee = ceil - thr
        excess = (ax[over] - thr) / knee
        shaped = thr + knee * np.tanh(excess)
        out[over] = np.sign(x[over]) * shaped.astype(np.float32)
    return out


def run_wavtool(argv):
    t0 = time.time()
    try:
        args = WavtoolArgs(argv)
        c = cfg()
        out_path = args.output
        in_path = args.input
        dur_ms = max(0.0, float(args.dur_ms))
        stp_ms = max(0.0, float(args.stp))
        out_sr = SR_TRANSFER
        if os.path.isfile(out_path):
            try:
                out_sr, out = read_wav(out_path)
            except Exception:
                out_sr, out = SR_TRANSFER, np.zeros(0, dtype=np.float32)
        else:
            out = np.zeros(0, dtype=np.float32)
        if not os.path.isfile(in_path):
            log("wavtool input missing: %s (leaving output untouched)" % in_path, "warn")
            write_wav16(out_path, out_sr, out)
            return 0
        sr_in, x = read_wav(in_path)
        if sr_in != out_sr:
            x = resample_24k_to_44k(x) if sr_in == SR_MODEL else x
            sr_in = out_sr
        skip = int(round(stp_ms * out_sr / 1000.0))
        skip = min(skip, len(x))
        avail = len(x) - skip
        # envelope position is relative to the note start; the resampler output
        # carries `stp` ms of leading audio before it (OpenUtau classic).
        n = avail
        idx = np.arange(n, dtype=np.float64) + skip
        pos_ms = (idx - skip) * 1000.0 / out_sr
        xs, ys = args.env.points(dur_ms if dur_ms > 0 else (n * 1000.0 / out_sr))
        gain = np.interp(pos_ms, xs, ys) if len(xs) else np.ones(n)
        seg = (x[skip:] * gain.astype(np.float32))
        start = len(out)
        need = start + n
        if need > len(out):
            out = np.concatenate([out, np.zeros(need - len(out), dtype=np.float32)])
        out[start:need] += seg
        target_len = start + int(round(dur_ms * out_sr / 1000.0)) if dur_ms > 0 else need
        if target_len > len(out):
            out = np.concatenate([out, np.zeros(target_len - len(out), dtype=np.float32)])
        out = _soft_clip(out)
        peak = float(np.abs(out).max()) if len(out) else 0.0
        if peak >= 0.999:
            out = out * (0.999 / peak)
        write_wav16(out_path, out_sr, out)
        log("wavtool %s <- %s (+%d samples, dur=%.1f ms, env=%s, peak=%.3f)"
            % (os.path.basename(out_path), os.path.basename(in_path), n, dur_ms,
               " ".join(args.env_tokens[:11]), float(np.abs(out).max() if len(out) else 0.0)))
        log_event(role="wavtool", out=os.path.basename(out_path),
                  input=os.path.basename(in_path), dur_ms=round(dur_ms, 3),
                  samples_in=n, samples_total=int(len(out)),
                  peak=round(float(np.abs(out).max() if len(out) else 0.0), 4),
                  wall_ms=round((time.time() - t0) * 1000))
        return 0
    except Exception as exc:
        log_error("wavtool failed: %s\n%s" % (exc, traceback.format_exc()))
        log("wavtool FAILED (%s)" % exc, "error")
        try:
            a = WavtoolArgs(argv)
            if os.path.isfile(a.output):
                sr, out = read_wav(a.output)
                write_wav16(a.output, sr, out)
            else:
                write_silence(a.output, max(1.0, a.dur_ms))
        except Exception:
            pass
        return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in ("--help", "-h", "--version"):
        print(__doc__)
        print("\nThis executable is an OpenUtau/UTAU external resampler + wavtool; "
              "it takes the UTAU positional protocol, not flags.\n"
              "Config: $MUREKA_CONFIG or mureka_sampler.json (see docs/phase2/p0-protocol.md).")
        return 0
    if raw and raw[0] == "--dump-config":
        print(json.dumps(cfg(), ensure_ascii=False, indent=1))
        return 0
    role = detect_role(raw)
    if role == "wavtool":
        return run_wavtool(raw)
    return run_resampler(raw)


if __name__ == "__main__":
    sys.exit(main())
