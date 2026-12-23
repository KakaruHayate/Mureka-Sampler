#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Convert a plain note score (pitch + durations + lyrics) to SoulX-Singer metadata.

This is the phase-2 bridge between a UTAU-style note list and the official
SoulX-Singer per-segment metadata that ``svs_cli.exe`` / ``svs_serve`` consume.

Input ("score", unit = milliseconds)::

    {
      "index": "utau_0",
      "language": "Mandarin",
      "time_start_ms": 0,
      "notes": [
        {"start_ms": 0,   "dur_ms": 500, "pitch_midi": 62, "lyric": "天"},
        {"start_ms": 500, "dur_ms": 250, "pitch_midi": 64, "lyric": "-"},
        {"start_ms": 750, "dur_ms": 300, "pitch_midi": 0,  "lyric": "<SP>"},
        {"start_ms": 1050,"dur_ms": 400, "pitch_midi": 67, "pinyin": "ni3"}
      ]
    }

Each note needs ``start_ms``, ``dur_ms`` and a pitch (``pitch_midi`` 1..127 or
``pitch_hz`` > 0).  A note may carry ``lyric`` (single Hanzi / English word /
``<SP>`` / ``-``), ``pinyin`` (with an optional tone digit, ``v``/``ü`` allowed)
and/or an explicit ``phone`` token that must exist in the phoneset.  ``tone``
(0..5) overrides the tone embedded in ``pinyin``; ``note_type`` (1/2/3) may be
given explicitly for round-trips but is normally inferred.

Output: the official metadata JSON, a list with exactly one segment::

    [{"index": ..., "language": ..., "time": [start, end],
      "duration": "0.50 0.25 ...", "text": "...", "phoneme": "...",
      "note_pitch": "...", "note_type": "...", "f0": "..."}]

``f0`` is optional; with ``--control score`` (default) it is omitted.  In score
mode the runtime ignores f0 entirely -- both the official Python reference and
this project's C++ runtime zero the f0 channel and take pitch from
``note_pitch`` only (soulxsinger.py:121-153).  With ``--control melody`` f0 is
synthesised from the note pitches at 50 fps (24000 / 480) so the
melody-conditioned model has a pitch curve.

Pure standard library.  Chinese lyric -> pinyin uses ``pypinyin`` *if* it is
installed (it is a soft, lazy dependency; explicit ``pinyin``/``phone`` always
works without it).  English words need ``g2p_en`` or an explicit ``phone`` in
the form ``en_HH-ER0``.  The module is importable::

    from score_to_meta import build_meta, meta_to_score, write_meta

Semantics mirrored from ``soulxsinger/utils/data_processor.py`` and the C++
``src/svs/conditioning.cpp``; see ``docs/phase2/svs-meta-format.md``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---- runtime constants (must match svs_cli / svs_serve) ---------------------
SAMPLE_RATE = 24000
HOP_SIZE = 480
FPS = SAMPLE_RATE / HOP_SIZE  # 50.0 mel frames per second

#: tokens the runtime itself inserts; a phoneset without them is unusable.
#: note: <SP> is written into the metadata, <PAD>/<BOW>/<EOW>/<SEP> are added
#: by DataProcessor.preprocess().
REQUIRED_SPECIALS = ("<PAD>", "<SP>", "<BOW>", "<EOW>", "<SEP>")

#: lyric tokens that mean "silence / breath".
REST_MARKERS = {"<sp>", "<ap>", "sp", "ap", "rest", "<rest>", "r", "sil", "silence"}

#: lyric tokens that mean "same syllable as the previous note" (melisma).
CONTINUATION_MARKERS = {"-", "~", "ー", "—", "–", "＝", "=", "cont", "<cont>"}

#: punctuation the official g2p strips before lookup (preprocess/tools/g2p.py).
#: Keep ':' — it is part of the phoneset spelling of ü ("zh_lu:4").
_PUNCT_RE = re.compile(r"[?.!,;\u3002\uff0c\uff1f\uff01\uff1b\u3001]")
#: one Hanzi (the official pipeline only supports one syllable per note).
_HANZI_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)*$")


class ScoreError(ValueError):
    """Raised for any malformed score / unrepresentable note.

    The message always names the offending note (index and time) so a caller
    that batch-converts UTAU projects can point at the right note.
    """


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def repo_root() -> Path:
    """Repository root (``<root>/tools/score_to_meta.py`` -> ``<root>``)."""
    return Path(__file__).resolve().parents[1]


def default_phoneset_path() -> Path:
    """``$SVS_PHONESET`` if set, else the phoneset shipped under build/ref."""
    env = os.environ.get("SVS_PHONESET")
    if env:
        return Path(env)
    root = repo_root()
    for rel in ("build/ref/phone_set.json", "build/eq/phone_set.json"):
        p = root / rel
        if p.is_file():
            return p
    return root / "build/ref/phone_set.json"


def load_phoneset(path: Optional[os.PathLike | str] = None) -> List[str]:
    """Load ``phone_set.json`` (a flat JSON array of token strings)."""
    p = Path(path) if path is not None else default_phoneset_path()
    try:
        with open(p, "r", encoding="utf-8-sig") as f:
            phones = json.load(f)
    except FileNotFoundError:
        raise ScoreError(
            f"phoneset not found: {p} (pass --phoneset, or set $SVS_PHONESET)"
        ) from None
    except json.JSONDecodeError as exc:
        raise ScoreError(f"phoneset is not valid JSON: {p}: {exc}") from None
    if not isinstance(phones, list) or not phones or not all(isinstance(x, str) for x in phones):
        raise ScoreError(f"phoneset must be a non-empty JSON array of strings: {p}")
    missing = [t for t in REQUIRED_SPECIALS if t not in phones]
    if missing:
        raise ScoreError(
            f"phoneset {p} lacks runtime tokens {missing}; is this a SoulX phone_set.json?"
        )
    return phones


def _round_half_even(x: float) -> int:
    """``np.round`` / Python ``round`` semantics (banker's rounding).

    ``DataProcessor.preprocess`` uses ``int(np.round(dur_sum * sr / hop))``;
    ``std::nearbyint`` in the C++ runtime matches.  Python's built-in ``round``
    on a float is also round-half-to-even, so use it (and never ``floor(x+0.5)``).
    """
    return int(round(x))


def midi_to_hz(midi: int) -> float:
    """MIDI note number -> frequency in Hz (A4 = 69 = 440 Hz)."""
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def hz_to_midi(hz: float) -> int:
    """Frequency in Hz -> nearest MIDI note number."""
    if not (hz > 0.0):
        raise ScoreError(f"pitch_hz must be > 0, got {hz!r}")
    return int(round(69.0 + 12.0 * math.log2(float(hz) / 440.0)))


def duration_sum(durations_seconds: Sequence[float]) -> float:
    """Naive left-to-right accumulation, as in the reference environment.

    CPython >= 3.12 changed builtin ``sum()`` for floats to compensated
    summation, which flips ``int(sum * sr / hop)`` by one frame on some inputs
    (e.g. the official ``en_prompt.json``).  The reference runs on 3.10 and the
    C++ runtime (``conditioning.cpp``) uses a plain loop, so we must too.
    Never replace this with ``sum()``.
    """
    total = 0.0
    for d in durations_seconds:
        total += d
    return total


def estimate_frames(
    durations_seconds: Sequence[float],
    sample_rate: int = SAMPLE_RATE,
    hop_size: int = HOP_SIZE,
) -> int:
    """mel2note length the runtime will produce for these note durations."""
    return int(duration_sum(durations_seconds) * sample_rate / hop_size)


def _fmt_number(x: float, decimals: int) -> str:
    return f"{x:.{decimals}f}"


def _token_candidates(bad: str, phones: Sequence[str]) -> List[str]:
    cand = difflib.get_close_matches(bad, phones, n=5, cutoff=0.25)
    if not cand:
        prefix = bad.split("_", 1)[0] + "_" if "_" in bad else ""
        cand = [p for p in phones if p.startswith(prefix)][:5]
    return cand


# ---------------------------------------------------------------------------
# phoneme token normalisation / validation
# ---------------------------------------------------------------------------
def _normalise_zh_syllable(syllable: str) -> str:
    """The phoneset writes ü as ``u:`` (``zh_lu:4``, ``zh_nu:3``, ``zh_lu:e4``).

    pypinyin emits ``v`` (``lv4``) by default; some tools emit ``ü``.  Both are
    folded to the phoneset spelling.
    """
    return syllable.replace("\u00fc", "u:").replace("v", "u:")


def normalise_phone(token: str) -> str:
    """Canonicalise one metadata phoneme token."""
    t = str(token).strip()
    low = t.lower()
    if low in REST_MARKERS:
        return "<SP>"
    if t.startswith("<") and t.endswith(">"):
        return t.upper()
    if t[:3].lower() == "zh_":
        return "zh_" + _normalise_zh_syllable(t[3:].lower())
    if t[:4].lower() == "yue_":
        return "yue_" + t[4:]
    if t[:3].lower() == "en_":
        return "en_" + t[3:]
    return t


def validate_phone(token: str, phones: Sequence[str], where: str = "") -> str:
    """Validate one note phoneme against the phoneset.

    ``en_`` notes are stored as one hyphen-joined token (``en_HH-ER0``); the
    phoneset only contains the individual symbols (``en_HH``, ``en_ER0``), and
    DataProcessor expands them with ``<SEP>``.  Returns the canonical token.
    """
    tok = normalise_phone(token)
    at = f" ({where})" if where else ""
    if tok == "<SP>":
        return tok
    if tok.startswith("en_"):
        parts = tok[3:].split("-")
        if not parts or any(not p for p in parts):
            raise ScoreError(f"malformed English phone token {token!r}{at}")
        for part in parts:
            sub = "en_" + part
            if sub not in phones:
                cand = _token_candidates(sub, [p for p in phones if p.startswith("en_")])
                raise ScoreError(
                    f"unknown English phone {sub!r} in {token!r}{at}; "
                    f"nearest phoneset candidates: {cand or 'none'}"
                )
        if "<SEP>" not in phones:  # pragma: no cover - load_phoneset checks this
            raise ScoreError("phoneset lacks <SEP> required for English notes")
        return tok
    if tok.startswith("zh_"):
        # prefer the phoneset's own spelling; fall back to the raw token so an
        # older phoneset that really contains ``zh_nv3`` still works.
        if tok not in phones and str(token).strip() in phones:
            tok = str(token).strip()
    if tok not in phones:
        cand = _token_candidates(tok, phones)
        raise ScoreError(
            f"unknown phoneme {token!r}{at}; nearest phoneset candidates: {cand or 'none'}"
        )
    return tok


# ---------------------------------------------------------------------------
# optional G2P backends (lazy; never required for explicit phone/pinyin input)
# ---------------------------------------------------------------------------
def _pypinyin_backend():
    try:
        from pypinyin import Style, pinyin  # type: ignore
    except ImportError:  # pragma: no cover - depends on the machine
        return None
    return Style, pinyin


def _g2p_en_backend():
    try:
        from g2p_en import G2p  # type: ignore
    except ImportError:  # pragma: no cover
        return None
    try:
        return G2p()
    except Exception:  # pragma: no cover - broken install
        return None


_CMUDICT_CACHE: Optional[dict] = None


def _cmudict_backend():
    """CMUdict word list, from OpenUtau's bundled g2p pack or a plain dict file.

    OpenUtau ships ``dict.txt`` (CMUdict 0.07, ~134k words) inside
    ``g2p-arpabet.zip``; using it keeps the English G2P dependency-free for
    in-vocabulary words (the ONNX model is only needed for OOV).  Verified to
    reproduce every token of the official English examples
    (``tools/verify_linguistics.py`` V7b).

    Search order: ``$MUREKA_CMUDICT`` (``.zip`` or ``.txt``), then a checkout of
    OpenUtau under ``_research/OpenUtau``, then ``data/cmudict.dict``.
    """
    global _CMUDICT_CACHE
    if _CMUDICT_CACHE is not None:
        return _CMUDICT_CACHE or None
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    candidates = []
    env = os.environ.get("MUREKA_CMUDICT")
    if env:
        candidates.append(env)
    candidates += [
        os.path.join(root, "_research", "OpenUtau", "OpenUtau.Core", "G2p", "Data",
                     "g2p-arpabet.zip"),
        os.path.join(root, "data", "cmudict.dict"),
        os.path.join(root, "data", "cmudict-0.7b"),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            if path.lower().endswith(".zip"):
                import zipfile
                with zipfile.ZipFile(path) as z:
                    text = z.read("dict.txt").decode("utf-8", errors="replace")
            else:
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
        except Exception:  # pragma: no cover - unreadable pack
            continue
        words = {}
        for line in text.splitlines():
            if line.startswith(";;;"):
                continue
            parts = line.split("  ")
            if len(parts) != 2:
                continue
            word, phones = parts[0].strip().lower(), parts[1].split()
            if word and phones:
                words.setdefault(word, phones)
        if words:
            _CMUDICT_CACHE = words
            return words
    _CMUDICT_CACHE = {}
    return None


def _cantonese_g2p():
    try:
        import ToJyutping  # type: ignore
    except ImportError:  # pragma: no cover
        return None
    return ToJyutping


# 一 / 不 carry a citation tone in the training data: the official example
# (music.json) tags 一 as ``zh_yi1`` in every occurrence, while pypinyin's phrase
# dictionary applies the spoken sandhi for some words (一个 -> yi2, 不是 -> bu2).
# ``sandhi="citation"`` (default) keeps the model in-distribution.
_CITATION_TONE = {"\u4e00": "1", "\u4e0d": "4"}


def g2p_mandarin(chars: Sequence[str], sandhi: str = "citation") -> List[str]:
    """One pinyin token (``zh_`` prefix, tone digit, ``u:`` for ü) per Hanzi.

    Runs over the whole lyric sentence so pypinyin can use phrase context, which
    is what the official g2p (``preprocess/tools/g2p.py``, g2pM) does.  Verified
    against the official example phonemes (see tools/test_score_to_meta.py).

    ``sandhi``: ``"citation"`` (default) normalises 一/不 to their citation tones so
    the tokens match the training data; ``"spoken"`` keeps pypinyin's sandhi.
    """
    if sandhi not in ("citation", "spoken"):
        raise ScoreError(f"sandhi must be 'citation' or 'spoken', got {sandhi!r}")
    backend = _pypinyin_backend()
    if backend is None:
        raise ScoreError(
            "Chinese lyric needs pypinyin (pip install pypinyin) or an explicit "
            "pinyin/phone per note, e.g. {\"pinyin\": \"ni3\"} / {\"phone\": \"zh_ni3\"}"
        )
    Style, pinyin = backend
    sentence = "".join(chars)
    rows = pinyin(
        sentence,
        style=Style.TONE3,
        neutral_tone_with_five=True,
        v_to_u=False,
        errors="default",
    )
    flat = [r[0] if isinstance(r, (list, tuple)) else r for r in rows]
    if len(flat) != len(chars):
        raise ScoreError(
            f"pypinyin returned {len(flat)} syllables for {len(chars)} Hanzi "
            f"({sentence!r}); pass explicit pinyin/phone"
        )
    out = []
    for ch, syl in zip(chars, flat):
        syl = str(syl)
        if sandhi == "citation" and ch in _CITATION_TONE:
            base = re.sub(r"[1-5]$", "", syl)
            syl = base + _CITATION_TONE[ch]
        out.append("zh_" + _normalise_zh_syllable(syl))
    return out


def g2p_cantonese(chars: Sequence[str]) -> List[str]:
    backend = _cantonese_g2p()
    if backend is None:
        raise ScoreError(
            "Cantonese lyric needs ToJyutping or an explicit phone per note "
            "(e.g. {\"phone\": \"yue_ngo5\"})"
        )
    sentence = "".join(chars)
    try:
        rows = backend.get_jyutping_list(sentence)
    except Exception as exc:  # pragma: no cover - dependency internals
        raise ScoreError(f"ToJyutping failed on {sentence!r}: {exc}") from exc
    return ["yue_" + str(item[1]) for item in rows]


def g2p_english(word: str, use_cmudict: bool = True) -> str:
    """One metadata token ``en_HH-ER0`` for an English word.

    Tries ``g2p_en`` (which also covers OOV via a neural model), then a CMUdict
    word list — OpenUtau ships one inside its G2P pack, so in-vocabulary English
    needs no extra dependency.
    """
    key = _PUNCT_RE.sub("", str(word)).strip().lower()
    backend = _g2p_en_backend()
    if backend is not None:
        phones = [str(p) for p in backend(key)]
        phones = [p for p in phones if p and not p.isspace()]
        if phones:
            return "en_" + "-".join(phones)
    if use_cmudict:
        cmu = _cmudict_backend()
        if cmu:
            phones = cmu.get(key) or cmu.get(key.replace("'", ""))
            if phones:
                return "en_" + "-".join(phones)
    raise ScoreError(
        f"English lyric {word!r} is out of vocabulary for the CMUdict list; "
        "install g2p_en (pip install g2p_en) for OOV words, or give an explicit "
        "phone, e.g. {\"phone\": \"en_HH-ER0\"}"
    )


def pinyin_to_token(pinyin: str, tone_default: int) -> str:
    """``ni3`` / ``ni`` / ``lü4`` / ``lv4`` / ``lu:4`` -> ``zh_ni3`` / ``zh_lu:4``."""
    raw = _PUNCT_RE.sub("", str(pinyin)).strip().lower()
    raw = raw.replace("'", "").replace(" ", "")
    if not raw:
        raise ScoreError(f"empty pinyin {pinyin!r}")
    tone: Optional[int] = None
    if raw[-1].isdigit():
        tone = int(raw[-1])
        raw = raw[:-1]
    raw = _normalise_zh_syllable(raw)
    if tone is None:
        tone = tone_default
    if not (1 <= tone <= 5):
        raise ScoreError(
            f"bad tone {tone} for pinyin {pinyin!r}; tones are 1..5 "
            f"(5 = neutral) or omit the digit to use --tone-default"
        )
    return f"zh_{raw}{tone}"


# ---------------------------------------------------------------------------
# score parsing / normalisation
# ---------------------------------------------------------------------------
def _as_float(value: Any, what: str, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScoreError(f"{what} must be a number, got {type(value).__name__} {value!r} {where}")
    x = float(value)
    if not math.isfinite(x):
        raise ScoreError(f"{what} must be finite, got {value!r} {where}")
    return x


def _note_pitch(note: Dict[str, Any], where: str) -> int:
    has_midi = "pitch_midi" in note or "midi" in note
    has_hz = "pitch_hz" in note
    if has_midi:
        midi = _as_float(note.get("pitch_midi", note.get("midi")), "pitch_midi", where)
        pitch = int(round(midi))
        # 0 is allowed: official data does contain pitched notes with
        # note_pitch 0 (the embedding treats it as "no pitch information").
        if pitch < 0 or pitch > 127:
            raise ScoreError(
                f"pitch_midi must be 0..127 (got {pitch}); use lyric '<SP>' for rests {where}"
            )
        return pitch
    if has_hz:
        return hz_to_midi(_as_float(note["pitch_hz"], "pitch_hz", where))
    return 0


def _note_lyric(note: Dict[str, Any]) -> str:
    for key in ("lyric", "text", "word"):
        if key in note and note[key] is not None:
            return str(note[key]).strip()
    return ""


def _note_is_rest(note: Dict[str, Any], lyric: str) -> bool:
    for key in ("rest", "is_rest"):
        if note.get(key) is True:
            return True
    return lyric.lower() in REST_MARKERS


def _note_is_continuation(lyric: str) -> bool:
    return lyric in CONTINUATION_MARKERS


def load_score(path: os.PathLike | str) -> Dict[str, Any]:
    """Load a score JSON file (dict with ``notes``, or a bare note list)."""
    p = Path(path)
    try:
        with open(p, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ScoreError(f"score not found: {p}") from None
    except json.JSONDecodeError as exc:
        raise ScoreError(f"score is not valid JSON: {p}: {exc}") from None
    if isinstance(data, list):
        return {"notes": data}
    if not isinstance(data, dict):
        raise ScoreError(f"score root must be an object with 'notes' (or a note list): {p}")
    return data


def _iter_notes(score: Dict[str, Any]) -> List[Dict[str, Any]]:
    notes = score.get("notes")
    if not isinstance(notes, list) or not notes:
        raise ScoreError("score.notes must be a non-empty list of note objects")
    out: List[Dict[str, Any]] = []
    for i, n in enumerate(notes):
        if not isinstance(n, dict):
            raise ScoreError(f"score.notes[{i}] must be an object, got {type(n).__name__}")
        out.append(n)
    return out


# ---------------------------------------------------------------------------
# core conversion: score -> official metadata segment
# ---------------------------------------------------------------------------
def build_meta(
    score: Dict[str, Any],
    *,
    phoneset: Optional[Sequence[str]] = None,
    phoneset_path: Optional[os.PathLike | str] = None,
    control: str = "score",
    fps: Optional[float] = None,
    sample_rate: int = SAMPLE_RATE,
    hop_size: int = HOP_SIZE,
    tone_default: int = 5,
    append_sp_ms: Optional[float] = None,
    fill_gaps: bool = True,
    min_gap_ms: float = 1.0,
    dur_decimals: int = 2,
    f0_mode: str = "auto",
    f0_decimals: int = 1,
    language: Optional[str] = None,
    index: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert a score dict into one official metadata segment.

    Parameters mirror the CLI; the return value is a single segment dict (wrap
    it in a list for the metadata file).  Raises :class:`ScoreError` with a
    note-specific message on anything unrepresentable.

    ``f0_mode``: ``"auto"`` (f0 iff ``control == "melody"``), ``"on"``, ``"none"``.
    """
    if control not in ("score", "melody"):
        raise ScoreError(f"control must be 'score' or 'melody', got {control!r}")
    if f0_mode not in ("auto", "on", "none"):
        raise ScoreError(f"f0_mode must be auto/on/none, got {f0_mode!r}")
    if not (1 <= tone_default <= 5):
        raise ScoreError(f"tone_default must be 1..5 (got {tone_default}); 5 = neutral")
    if dur_decimals < 0 or dur_decimals > 6:
        raise ScoreError(f"dur_decimals must be 0..6, got {dur_decimals}")
    if f0_decimals < 0 or f0_decimals > 4:
        raise ScoreError(f"f0_decimals must be 0..4, got {f0_decimals}")
    if sample_rate <= 0 or hop_size <= 0:
        raise ScoreError("sample_rate and hop_size must be positive")
    eff_fps = sample_rate / hop_size
    if fps is not None and abs(float(fps) - eff_fps) > 1e-9:
        raise ScoreError(
            f"--fps {fps} is incompatible with the runtime: svs_cli is fixed at "
            f"{sample_rate}/{hop_size} = {eff_fps:g} fps (24 kHz, hop 480)"
        )

    if phoneset is None:
        phoneset = load_phoneset(phoneset_path)
    phones = list(phoneset)

    lang = language or str(score.get("language") or "Mandarin")
    if lang not in ("Mandarin", "Cantonese", "English", "Japanese"):
        raise ScoreError(f"unsupported language {lang!r}; use Mandarin/Cantonese/English")
    idx = index if index is not None else str(score.get("index") or "score_0")
    time_start = _as_float(score.get("time_start_ms", 0), "time_start_ms", "score root")

    raw_notes = _iter_notes(score)

    # ---- 1. parse timing / pitch / lyric markers -------------------------
    parsed: List[Dict[str, Any]] = []
    for i, n in enumerate(raw_notes):
        where = f"note[{i}]"
        start = _as_float(n.get("start_ms", n.get("start")), "start_ms", where)
        dur_key = "dur_ms" if "dur_ms" in n else "duration_ms"
        if dur_key not in n:
            raise ScoreError(f"{where}: missing dur_ms (durations are milliseconds)")
        dur = _as_float(n[dur_key], "dur_ms", where)
        if dur <= 0:
            raise ScoreError(f"{where}: dur_ms must be > 0, got {dur}")
        lyric = _note_lyric(n)
        rest = _note_is_rest(n, lyric)
        has_pitch = any(k in n for k in ("pitch_midi", "midi", "pitch_hz"))
        # Rests are pitch 0 by default, but official prompt data does carry a
        # note_pitch on some <SP> notes (merge_phoneme only forces note_type=1),
        # so preserve an explicitly supplied pitch for a faithful round-trip.
        pitch = _note_pitch(n, where) if has_pitch else 0
        phone = n.get("phone", n.get("phone_token"))
        if phone is not None:
            phone = str(phone).strip()
            if not phone:
                raise ScoreError(f"{where}: phone given but empty")
            if normalise_phone(phone) == "<SP>" and not rest:
                # an explicit <SP>/<AP> phone is a rest, whatever the lyric says
                rest = True
                lyric = "<SP>"
        if not rest and not lyric and not phone and "pinyin" not in n:
            raise ScoreError(
                f"{where}: note has neither lyric, pinyin nor phone; "
                "use lyric '<SP>' for a rest"
            )
        if not rest and pitch == 0 and not has_pitch:
            raise ScoreError(
                f"{where}: pitched note needs pitch_midi/pitch_hz "
                "(use lyric '<SP>' for a rest)"
            )
        tone = None
        if "tone" in n and n["tone"] is not None:
            tone = int(_as_float(n["tone"], "tone", where))
            if tone == 0:
                tone = None
            elif not (1 <= tone <= 5):
                raise ScoreError(f"{where}: tone must be 0..5 (5 = neutral), got {tone}")
        type_override: Optional[int] = None
        for key in ("note_type", "type"):
            if key in n and n[key] is not None:
                type_override = int(_as_float(n[key], key, where))
                if type_override not in (1, 2, 3):
                    raise ScoreError(f"{where}: note_type must be 1/2/3, got {type_override}")
                break
        parsed.append(
            {
                "i": i,
                "where": where,
                "start_ms": start,
                "dur_ms": dur,
                "pitch": int(pitch),
                "lyric": lyric,
                "pinyin": str(n["pinyin"]).strip() if n.get("pinyin") is not None else None,
                "phone": phone,
                "tone": tone,
                "rest": rest,
                "cont": (not rest) and _note_is_continuation(lyric),
                "type_override": type_override,
            }
        )

    # ---- 2. order + overlaps + gaps --------------------------------------
    parsed.sort(key=lambda x: (x["start_ms"], x["i"]))
    for a, b in zip(parsed, parsed[1:]):
        if b["start_ms"] < a["start_ms"] + a["dur_ms"] - 1e-6:
            raise ScoreError(
                f"notes overlap: {a['where']} ends at {a['start_ms'] + a['dur_ms']:.3f} ms, "
                f"{b['where']} starts at {b['start_ms']:.3f} ms (notes must be sequential)"
            )

    events: List[Dict[str, Any]] = []
    if parsed and fill_gaps:
        if parsed[0]["start_ms"] > time_start + min_gap_ms:
            events.append(
                {
                    "start_ms": time_start,
                    "dur_ms": parsed[0]["start_ms"] - time_start,
                    "pitch": 0,
                    "rest": True,
                    "lyric": "<SP>",
                    "pinyin": None,
                    "phone": None,
                    "tone": None,
                    "cont": False,
                    "type_override": None,
                    "where": "lead-in rest",
                }
            )
    prev_end: Optional[float] = None
    for n in parsed:
        if prev_end is not None and fill_gaps:
            gap = n["start_ms"] - prev_end
            if gap > min_gap_ms:
                events.append(
                    {
                        "start_ms": prev_end,
                        "dur_ms": gap,
                        "pitch": 0,
                        "rest": True,
                        "lyric": "<SP>",
                        "pinyin": None,
                        "phone": None,
                        "tone": None,
                        "cont": False,
                        "type_override": None,
                        "where": "gap rest",
                    }
                )
            elif gap > 0:
                # sub-millisecond gap: absorb into the previous event (legato).
                if events:
                    events[-1]["dur_ms"] += gap
                else:
                    n = dict(n)
                    n["start_ms"] = prev_end
        events.append(n)
        prev_end = n["start_ms"] + n["dur_ms"]
    if append_sp_ms is not None:
        tail = _as_float(append_sp_ms, "append_sp_ms", "CLI")
        if tail < 0:
            raise ScoreError("--append-sp must be >= 0 ms")
        if tail > 0:
            events.append(
                {
                    "start_ms": prev_end if prev_end is not None else time_start,
                    "dur_ms": tail,
                    "pitch": 0,
                    "rest": True,
                    "lyric": "<SP>",
                    "pinyin": None,
                    "phone": None,
                    "tone": None,
                    "cont": False,
                    "type_override": None,
                    "where": "appended rest",
                }
            )

    # ---- 3. Chinese / Cantonese context G2P (one pass over the sentence) ---
    hanzi_slots: List[Tuple[int, str]] = []
    for ei, e in enumerate(events):
        if e["rest"] or e["cont"] or e["phone"] or e["pinyin"]:
            continue
        lyric = e["lyric"]
        clean = _PUNCT_RE.sub("", lyric)
        if len(clean) == 1 and _HANZI_RE.fullmatch(clean):
            hanzi_slots.append((ei, clean))
        elif len(clean) > 1 and all(_HANZI_RE.fullmatch(c) for c in clean):
            raise ScoreError(
                f"{e['where']}: lyric {lyric!r} has {len(clean)} Hanzi; one note = one "
                "syllable. Split it into separate notes or pass an explicit phone."
            )
    if hanzi_slots:
        if lang == "Cantonese":
            tokens = g2p_cantonese([c for _, c in hanzi_slots])
        else:
            tokens = g2p_mandarin([c for _, c in hanzi_slots])
        for (ei, _), tok in zip(hanzi_slots, tokens):
            events[ei]["_g2p_token"] = tok

    # ---- 4. phoneme resolution ------------------------------------------
    prev_syllable: Optional[Tuple[str, str]] = None  # (token, text)
    rows: List[Dict[str, Any]] = []
    for e in events:
        token: str
        text: str
        if e["rest"]:
            token, text, ntype = "<SP>", "<SP>", 1
            pitch = e["pitch"]  # normally 0; kept for round-trips of official data
        elif e["cont"]:
            if prev_syllable is None:
                raise ScoreError(
                    f"{e['where']}: continuation {e['lyric']!r} has no preceding syllable"
                )
            token, text = prev_syllable
            ntype = 3
            if e["type_override"] is not None and e["type_override"] != 3:
                raise ScoreError(
                    f"{e['where']}: continuation note must be note_type 3, "
                    f"got {e['type_override']}"
                )
            if e["phone"]:
                # round-trips keep the explicit token; it must still be a
                # continuation of the same syllable, but trust the metadata.
                token = validate_phone(e["phone"], phones, e["where"])
            pitch = e["pitch"]
        else:
            pitch = e["pitch"]
            if e["phone"]:
                token = e["phone"]
            elif e["pinyin"]:
                token = pinyin_to_token(e["pinyin"], e["tone"] if e["tone"] else tone_default)
            elif "_g2p_token" in e:
                token = e["_g2p_token"]
                if e["tone"] is not None:
                    raise ScoreError(
                        f"{e['where']}: tone field cannot be applied to a Chinese lyric "
                        "(pypinyin already supplies the tone); use pinyin/phone instead"
                    )
            else:
                clean = _PUNCT_RE.sub("", e["lyric"])
                if clean and _EN_WORD_RE.fullmatch(clean):
                    token = g2p_english(clean)
                elif clean.lower() in REST_MARKERS:
                    raise ScoreError(f"{e['where']}: internal rest marker as pitched note")
                elif clean and all(_HANZI_RE.fullmatch(c) for c in clean):
                    raise ScoreError(f"{e['where']}: Chinese lyric {e['lyric']!r} needs G2P")
                else:
                    raise ScoreError(
                        f"{e['where']}: cannot map lyric {e['lyric']!r} to a phoneme; "
                        "give pinyin (e.g. \"ni3\") or an explicit phone token"
                    )
            token = validate_phone(token, phones, e["where"])
            text = e["lyric"] if e["lyric"] and e["lyric"].lower() not in REST_MARKERS else token
            ntype = 2
            if e["type_override"] is not None:
                if e["type_override"] == 1:
                    raise ScoreError(
                        f"{e['where']}: note_type 1 is only for rests; use lyric '<SP>'"
                    )
                ntype = e["type_override"]
                if ntype == 3 and not e["phone"]:
                    raise ScoreError(
                        f"{e['where']}: note_type 3 (continuation) needs lyric '-'/'~' or "
                        "an explicit phone token; a new syllable must be type 2"
                    )
            prev_syllable = (token, text)
        if not text or any(ch.isspace() for ch in text):
            raise ScoreError(
                f"{e['where']}: text token {text!r} must be non-empty and contain no spaces"
            )
        rows.append(
            {
                "start_ms": e["start_ms"],
                "dur_ms": e["dur_ms"],
                "pitch": pitch,
                "token": token,
                "text": text,
                "type": ntype,
                "where": e["where"],
            }
        )

    # ---- 5. merge consecutive rests (same rule as merge_phoneme) ---------
    merged: List[Dict[str, Any]] = []
    for r in rows:
        if (merged and r["token"] == "<SP>" and merged[-1]["token"] == "<SP>"
                and r["type"] == merged[-1]["type"] and r["pitch"] == merged[-1]["pitch"]):
            merged[-1]["dur_ms"] += r["dur_ms"]
        else:
            merged.append(dict(r))
    rows = merged

    # ---- 6. round durations to strings, sum them naively ----------------
    dur_strings: List[str] = []
    durations: List[float] = []
    for r in rows:
        d = r["dur_ms"] / 1000.0
        s = _fmt_number(d, dur_decimals)
        v = float(s)
        if v <= 0.0:
            raise ScoreError(
                f"{r['where']}: duration {r['dur_ms']:.3f} ms rounds to 0 at "
                f"dur_decimals={dur_decimals}; lengthen the note or raise --dur-decimals"
            )
        durations.append(v)
        dur_strings.append(s)

    frames = int(duration_sum(durations) * sample_rate / hop_size)
    if frames < 2:
        raise ScoreError(
            f"score is too short: {frames} mel frames "
            f"(need >= 2; total {duration_sum(durations):.3f} s at {sample_rate}/{hop_size})"
        )

    # ---- 7. optional f0 --------------------------------------------------
    include_f0 = f0_mode == "on" or (f0_mode == "auto" and control == "melody")
    f0_strings: Optional[List[str]] = None
    if include_f0:
        # Per-note start frame, exactly like DataProcessor.preprocess().
        starts: List[int] = []
        cum = 0.0
        for d in durations:
            starts.append(min(_round_half_even(cum * sample_rate / hop_size), frames - 1))
            cum += d
        f0_vals = [0.0] * frames
        for i, r in enumerate(rows):
            f_begin = starts[i]
            f_end = starts[i + 1] if i + 1 < len(starts) else frames
            if r["token"] == "<SP>" or r["pitch"] <= 0:
                continue
            hz = round(midi_to_hz(r["pitch"]), 3)
            for f in range(f_begin, max(f_begin, f_end)):
                f0_vals[f] = hz
        f0_strings = [_fmt_number(v, f0_decimals) for v in f0_vals]
        if not any(v > 0.0 for v in f0_vals):
            _warn("all pitches are 0/rest: generated f0 is silent (melody mode will be unvoiced)")
        if control == "score":
            _warn(
                "control=score ignores f0: both the runtime and the official Python "
                "reference zero the f0 channel in score mode; use --control melody "
                "if you want the f0 curve to drive the pitch"
            )

    # ---- 8. assemble the segment ----------------------------------------
    total_s = duration_sum(durations)
    if score.get("time_end_ms") is not None:
        time_end = int(round(_as_float(score["time_end_ms"], "time_end_ms", "score root")))
    else:
        time_end = int(round(time_start)) + int(round(total_s * 1000.0))
    seg: Dict[str, Any] = {
        "index": idx,
        "language": lang,
        "time": [int(round(time_start)), int(time_end)],
        "duration": " ".join(dur_strings),
        "text": " ".join(r["text"] for r in rows),
        "phoneme": " ".join(r["token"] for r in rows),
        "note_pitch": " ".join(str(r["pitch"]) for r in rows),
        "note_type": " ".join(str(r["type"]) for r in rows),
    }
    if f0_strings is not None:
        seg["f0"] = " ".join(f0_strings)
    return seg


# ---------------------------------------------------------------------------
# inverse direction: official metadata segment -> score (for tests / editing)
# ---------------------------------------------------------------------------
def meta_to_score(segment: Dict[str, Any], *, fps: Optional[float] = None) -> Dict[str, Any]:
    """Parse one official metadata segment into a score dict (best effort).

    Note-level information is preserved exactly (durations come back as
    milliseconds, phoneme tokens become ``phone``, ``text`` becomes ``lyric``
    and ``note_type`` is carried explicitly), so ``build_meta(meta_to_score(x))``
    reproduces the note arrays of ``x``.  Per-frame ``f0`` is *not* carried over.
    """
    if not isinstance(segment, dict):
        raise ScoreError("metadata segment must be an object")
    for key in ("duration", "phoneme", "note_pitch", "note_type"):
        if key not in segment:
            raise ScoreError(f"metadata segment lacks {key!r}")
    if fps is not None and abs(float(fps) - FPS) > 1e-9:
        raise ScoreError(f"fps must be {FPS:g} (24000/480)")
    durs = [float(x) for x in str(segment["duration"]).split()]
    phones = str(segment["phoneme"]).split()
    pitches = [int(x) for x in str(segment["note_pitch"]).split()]
    types = [int(x) for x in str(segment["note_type"]).split()]
    texts = str(segment.get("text", "")).split() if segment.get("text") else []
    for name, arr in (("duration", durs), ("phoneme", phones), ("note_pitch", pitches),
                      ("note_type", types)):
        if len(arr) != len(durs):
            raise ScoreError(
                f"length mismatch in metadata segment: duration has {len(durs)} notes but "
                f"{name} has {len(arr)}"
            )
    if texts and len(texts) != len(durs):
        raise ScoreError(
            f"length mismatch in metadata segment: duration has {len(durs)} notes but "
            f"text has {len(texts)} tokens"
        )
    time = segment.get("time") or [0, 0]
    notes: List[Dict[str, Any]] = []
    cur = 0.0
    for i, (d, ph, pi, ty) in enumerate(zip(durs, phones, pitches, types)):
        note: Dict[str, Any] = {
            "start_ms": cur,
            "dur_ms": d * 1000.0,
            "pitch_midi": pi,
            "phone": ph,
            "note_type": ty,
        }
        if texts:
            note["lyric"] = texts[i]
        if ph == "<SP>":
            note["lyric"] = "<SP>"
            note["rest"] = True
        elif ty == 3 and not texts:
            # continuation: either keep the official text token (above) or fall
            # back to the '-' marker that reuses the previous syllable
            note["lyric"] = "-"
        notes.append(note)
        cur += d * 1000.0
    score: Dict[str, Any] = {
        "index": segment.get("index", "score_0"),
        "language": segment.get("language", "Mandarin"),
        "time_start_ms": float(time[0]) if isinstance(time, (list, tuple)) and time else 0.0,
        "notes": notes,
    }
    if isinstance(time, (list, tuple)) and len(time) >= 2:
        # keep the official source time span (it is informational only, but the
        # round-trip should not silently rewrite it)
        score["time_end_ms"] = float(time[1])
    return score


# ---------------------------------------------------------------------------
# reporting / file output
# ---------------------------------------------------------------------------
def _warn(msg: str) -> None:
    print(f"[score_to_meta] WARNING: {msg}", file=sys.stderr)


def describe_meta(segment: Dict[str, Any], sample_rate: int = SAMPLE_RATE,
                  hop_size: int = HOP_SIZE) -> Dict[str, Any]:
    """Return a small diagnostics dict (frame count, truncation, f0 length)."""
    durations = [float(x) for x in str(segment["duration"]).split()]
    total = duration_sum(durations)
    frames = int(total * sample_rate / hop_size)
    f0_frames = len(str(segment["f0"]).split()) if segment.get("f0") else 0
    return {
        "notes": len(durations),
        "duration_s": total,
        "frames": frames,
        "f0_frames": f0_frames,
        "tail_dropped_frames": max(0.0, total * sample_rate / hop_size - frames),
        "truncated_by_f0": bool(f0_frames and f0_frames < frames),
    }


def write_meta(
    score: Dict[str, Any],
    out_path: os.PathLike | str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Build one segment, write ``[segment]`` as UTF-8 JSON, return it."""
    seg = build_meta(score, **kwargs)
    p = Path(out_path)
    if p.parent and not p.parent.exists():
        raise ScoreError(f"output directory does not exist: {p.parent}")
    with open(p, "w", encoding="utf-8") as f:
        json.dump([seg], f, ensure_ascii=False, indent=2)
        f.write("\n")
    return seg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _example_score() -> Dict[str, Any]:
    return {
        "index": "demo_0",
        "language": "Mandarin",
        "time_start_ms": 0,
        "notes": [
            {"start_ms": 0, "dur_ms": 500, "pitch_midi": 62, "lyric": "\u5929"},
            {"start_ms": 500, "dur_ms": 250, "pitch_midi": 64, "lyric": "-"},
            {"start_ms": 750, "dur_ms": 300, "pitch_midi": 0, "lyric": "<SP>"},
            {"start_ms": 1050, "dur_ms": 400, "pitch_midi": 67, "pinyin": "ni3"},
        ],
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert a note score (pitch + durations + lyrics) into "
                    "SoulX-Singer official metadata (one segment).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=False)
    src.add_argument("--score", help="input score JSON (see --dump-example)")
    src.add_argument("--meta", help="input official metadata JSON (with --reverse)")
    p.add_argument("--out", help="output JSON path (default: stdout)")
    p.add_argument("--reverse", action="store_true",
                   help="meta -> score (inverse direction; use with --meta)")
    p.add_argument("--phoneset", help="phone_set.json (default: build/ref/phone_set.json)")
    p.add_argument("--control", choices=("score", "melody"), default="score",
                   help="mirror of svs_cli --control; melody implies f0")
    p.add_argument("--fps", type=float, default=FPS,
                   help="frame rate; the runtime is fixed at 24000/480 = 50")
    p.add_argument("--tone-default", type=int, default=5,
                   help="tone for pinyin given without a tone digit (1..5)")
    p.add_argument("--append-sp", nargs="?", type=float, const=400.0, default=None,
                   metavar="MS", help="append a trailing rest of MS milliseconds (default 400)")
    p.add_argument("--no-fill-gaps", action="store_true",
                   help="do not insert <SP> notes for gaps between notes")
    p.add_argument("--min-gap-ms", type=float, default=1.0,
                   help="gaps below this are absorbed into the previous note")
    p.add_argument("--dur-decimals", type=int, default=2,
                   help="decimals for duration strings (reference data uses 2)")
    p.add_argument("--f0", dest="f0_mode", choices=("auto", "on", "none"), default="auto",
                   help="emit f0: auto = only for melody control")
    p.add_argument("--f0-decimals", type=int, default=1,
                   help="decimals for f0 strings (reference data uses 1)")
    p.add_argument("--language", help="overwrite score language")
    p.add_argument("--index", help="overwrite segment index")
    p.add_argument("--quiet", action="store_true", help="suppress the summary line")
    p.add_argument("--dump-example", action="store_true",
                   help="print an example score JSON and exit")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        if args.dump_example:
            json.dump(_example_score(), sys.stdout, ensure_ascii=False, indent=2)
            sys.stdout.write("\n")
            return 0
        if args.reverse:
            if not args.meta:
                raise ScoreError("--reverse needs --meta")
            with open(args.meta, "r", encoding="utf-8-sig") as f:
                meta = json.load(f)
            if isinstance(meta, list):
                if not meta:
                    raise ScoreError(f"{args.meta}: empty metadata list")
                meta = meta[0]
            score = meta_to_score(meta, fps=args.fps)
            text = json.dumps(score, ensure_ascii=False, indent=2) + "\n"
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
            if not args.quiet:
                print(
                    f"[score_to_meta] reverse: notes={len(score['notes'])} "
                    f"index={score['index']} -> {args.out or 'stdout'}",
                    file=sys.stderr,
                )
            return 0

        if not args.score:
            raise ScoreError("--score is required (or use --dump-example)")
        score = load_score(args.score)
        seg = build_meta(
            score,
            phoneset_path=args.phoneset,
            control=args.control,
            fps=args.fps,
            tone_default=args.tone_default,
            append_sp_ms=args.append_sp,
            fill_gaps=not args.no_fill_gaps,
            min_gap_ms=args.min_gap_ms,
            dur_decimals=args.dur_decimals,
            f0_mode=args.f0_mode,
            f0_decimals=args.f0_decimals,
            language=args.language,
            index=args.index,
        )
        text = json.dumps([seg], ensure_ascii=False, indent=2) + "\n"
        if args.out:
            p = Path(args.out)
            if p.parent and not p.parent.exists():
                raise ScoreError(f"output directory does not exist: {p.parent}")
            p.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        if not args.quiet:
            info = describe_meta(seg)
            print(
                f"[score_to_meta] notes={info['notes']} frames={info['frames']} "
                f"duration={info['duration_s']:.3f}s f0={info['f0_frames'] or '-'} "
                f"control={args.control} -> {args.out or 'stdout'}",
                file=sys.stderr,
            )
            if info["tail_dropped_frames"] > 1e-9:
                print(
                    f"[score_to_meta] NOTE: int() truncation drops "
                    f"{info['tail_dropped_frames']:.3f} frame at the tail "
                    f"(expected; last note loses up to 20 ms)",
                    file=sys.stderr,
                )
        return 0
    except ScoreError as exc:
        print(f"[score_to_meta] ERROR: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:  # pragma: no cover - stdout closed
        return 0


if __name__ == "__main__":
    sys.exit(main())
