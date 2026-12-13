#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Self-test for ``tools/score_to_meta.py`` (numpy only, no torch, no model).

What is verified:

1. ``reference_process()`` below is a line-by-line numpy re-implementation of
   ``soulxsinger/utils/data_processor.py`` (merge_phoneme + preprocess + f0
   truncation) with the *reference environment* floating-point semantics
   (naive ``sum()``, banker's rounding).  It is compared against:
     - the shipped reference dumps ``build/ref/{prompt,target}_*.npy``;
     - optionally, the real official ``DataProcessor`` run in
       ``build/venv-soulx`` when that venv exists (cross-check, skipped if not).
2. ``meta_to_score`` / ``build_meta`` round-trip every official metadata file
   in ``build/ref`` and the upstream ``example/audio`` (Mandarin / Cantonese /
   English): duration, text, phoneme, note_pitch, note_type and time come back
   token-for-token, and both versions produce bit-identical mel2note / phoneme
   ids / pitch / type arrays.
3. Score -> meta behaviour: lyric/pinyin/phone resolution, tone default, `-`
   melisma (note_type 3) repetition, `<SP>` notes forced to type 1, gap fill,
   --append-sp, f0 generation at 50 fps, pitch_hz conversion, banker's
   rounding of note boundaries, and the documented gotchas (naive duration sum,
   f0 shorter than mel2note truncates frames, rounding to 0 ms, overlaps...).
4. CLI wiring and the shape of the emitted metadata (string fields, equal token
   counts, f0 length == mel2note length).

Usage::

    C:\\Python314\\python.exe tools/test_score_to_meta.py -v
    # skip the slow official-DataProcessor cross-check:
    set SVS_TEST_OFFICIAL=0 && python tools/test_score_to_meta.py -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import score_to_meta as sm  # noqa: E402

SR, HOP = 24000, 480
REF = ROOT / "build" / "ref"
PHONESET = REF / "phone_set.json"
UPSTREAM = ROOT / "_research" / "sv-research" / "SoulX-Singer"
EXAMPLE = UPSTREAM / "example" / "audio"

#: official metadata files that can be round-tripped (they all exist upstream)
EXAMPLE_METAS = [
    REF / "prompt_meta.json",
    REF / "target_meta.json",
    EXAMPLE / "zh_prompt.json",
    EXAMPLE / "zh_target.json",
    EXAMPLE / "en_prompt.json",
    EXAMPLE / "en_target.json",
    EXAMPLE / "yue_target.json",
    EXAMPLE / "music.json",
]


# ---------------------------------------------------------------------------
# numpy replica of soulxsinger/utils/data_processor.py
# ---------------------------------------------------------------------------
def load_phone_map(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        phones = json.load(f)
    return {ph: idx for idx, ph in enumerate(phones)}


def merge_phoneme(seg: dict) -> dict:
    """Verbatim port of DataProcessor.merge_phoneme (official file lines 41-60)."""
    duration = [float(x) for x in seg["duration"].split()]
    phoneme = [str(x).replace("<AP>", "<SP>") for x in seg["phoneme"].split()]
    note_pitch = [int(x) for x in seg["note_pitch"].split()]
    note_type = [
        int(x) if phoneme[i] != "<SP>" else 1
        for i, x in enumerate(seg["note_type"].split())
    ]
    if not (len(duration) == len(phoneme) == len(note_pitch) == len(note_type)):
        raise AssertionError(
            f"length mismatch: dur={len(duration)} ph={len(phoneme)} "
            f"pitch={len(note_pitch)} type={len(note_type)}"
        )
    merged = []
    for i in range(len(phoneme)):
        if (
            i > 0
            and phoneme[i] == phoneme[i - 1] == "<SP>"
            and note_type[i] == note_type[i - 1]
            and note_pitch[i] == note_pitch[i - 1]
        ):
            merged[-1][1] += duration[i]
        else:
            merged.append([phoneme[i], duration[i], note_pitch[i], note_type[i]])
    return {
        "phoneme": [x[0] for x in merged],
        "duration": [x[1] for x in merged],
        "note_pitch": [x[2] for x in merged],
        "note_type": [x[3] for x in merged],
    }


def reference_process(seg: dict, phone2idx: dict) -> dict:
    """Port of DataProcessor.process() for one segment (no waveform).

    Mirrors the *reference environment* exactly:
      - ``duration = int(sum(note_duration) * sr / hop)`` with a plain
        left-to-right accumulation (CPython <= 3.11 semantics; the C++ runtime
        does the same),
      - per-note start ``int(np.round(dur_sum * sr / hop))`` (banker's rounding),
      - ``<BOW>``/``<EOW>`` insertion and ``en_a-b`` expansion with ``<SEP>``,
      - mel2note overlap skipping / last-frame marker,
      - f0 truncation to ``min(mel2note_len, len(f0))``.
    """
    meta = merge_phoneme(seg)
    duration = meta["duration"]
    phonemes = meta["phoneme"]
    note_pitch = meta["note_pitch"]
    note_type = meta["note_type"]

    dur_total = 0.0
    for d in duration:  # deliberately not sum(): see module docstring
        dur_total += d
    n_frames = int(dur_total * SR / HOP)
    mel2note = np.zeros(n_frames, dtype=np.int64)

    ph_locations = []
    new_phonemes = []
    note2origin = []
    dur_sum = 0.0
    for ph_idx in range(len(phonemes)):
        dur = int(np.round(dur_sum * SR / HOP))
        dur = min(dur, n_frames - 1)
        new_phonemes.append("<BOW>")
        note2origin.append(ph_idx)
        if phonemes[ph_idx][:3] == "en_":
            en_phs = ["en_" + x for x in phonemes[ph_idx][3:].split("-")] + ["<SEP>"]
            ph_locations.append([dur, max(1, len(en_phs))])
            new_phonemes.extend(en_phs)
            note2origin.extend([ph_idx] * len(en_phs))
        else:
            ph_locations.append([dur, 1])
            new_phonemes.append(phonemes[ph_idx])
            note2origin.append(ph_idx)
        new_phonemes.append("<EOW>")
        note2origin.append(ph_idx)
        dur_sum += duration[ph_idx]

    ph_idx = 1
    for idx, (i, j) in enumerate(ph_locations):
        next_start = ph_locations[idx + 1][0] if idx < len(ph_locations) - 1 else n_frames
        if i >= n_frames or i + j > n_frames:
            break
        if i < n_frames and mel2note[i] > 0:
            while i < n_frames and mel2note[i] > 0:
                i += 1
        if i >= n_frames:  # the reference would raise IndexError here
            raise AssertionError("replica reached the end of mel2note (reference would IndexError)")
        mel2note[i] = ph_idx
        k = i + 1
        while k + j < next_start:
            mel2note[k:k + j] = np.arange(ph_idx, ph_idx + j) + 1
            k += j
        mel2note[next_start - 1] = ph_idx + j + 1
        ph_idx += j + 2

    new_phonemes = ["<PAD>"] + new_phonemes
    new_note_pitch = [0] + [note_pitch[k] for k in note2origin]
    new_note_type = [1] + [note_type[k] for k in note2origin]
    phoneme_ids = np.array([phone2idx[x] for x in new_phonemes], dtype=np.int64)

    f0_values = [float(x) for x in seg.get("f0", "").split()]
    min_frame = min(n_frames, len(f0_values)) if f0_values else n_frames
    f0 = np.array(f0_values[:min_frame], dtype=np.float32) if f0_values else None
    return {
        "mel2note": mel2note[:min_frame],
        "phoneme": phoneme_ids,
        "note_pitch": np.array(new_note_pitch, dtype=np.int64),
        "note_type": np.array(new_note_type, dtype=np.int64),
        "f0": f0,
        "frames": min_frame,
        "n_mel": n_frames,
        "merged_notes": len(duration),
    }


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _first_segment(path: Path) -> dict:
    data = _load_json(path)
    if isinstance(data, list):
        if not data:
            raise AssertionError(f"{path}: empty metadata list")
        return data[0]
    return data


def _array_report(a: np.ndarray, b: np.ndarray) -> str:
    if a.shape != b.shape:
        return f"shape {a.shape} != {b.shape}"
    diff = np.nonzero(a != b)[0]
    return f"shape {a.shape}, {len(diff)} differing indices, first {diff[:8].tolist()}"


# ---------------------------------------------------------------------------
# 1. reference replica vs shipped reference dumps
# ---------------------------------------------------------------------------
class TestReferenceReplica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.phones = [str(p) for p in _load_json(PHONESET)]
        cls.phone2idx = {p: i for i, p in enumerate(cls.phones)}

    def test_frames_follow_naive_summation(self):
        """The reference env (3.10) and the C++ runtime use a plain float loop.

        The shipped ``target_meta.json`` is exactly the trap case: naive sum
        gives 2547 frames, CPython >= 3.12's compensated ``sum()`` gives 2548.
        """
        seg = _first_segment(REF / "target_meta.json")
        durs = [float(x) for x in seg["duration"].split()]
        naive = 0.0
        for d in durs:
            naive += d
        builtin = sum(durs)  # compensated on Python >= 3.12
        our_frames = sm.estimate_frames(durs)
        self.assertEqual(our_frames, int(naive * SR / HOP))
        self.assertEqual(sm.describe_meta(seg)["frames"], 2547)
        self.assertEqual(reference_process(seg, self.phone2idx)["frames"], 2547)
        # 3.12+ compensated sum disagrees on this input -> the one-frame trap
        if int(builtin * SR / HOP) != int(naive * SR / HOP):
            self.assertEqual(int(builtin * SR / HOP), 2548)

    def test_prompt_replica_matches_shipped_dumps(self):
        seg = _first_segment(REF / "prompt_meta.json")
        got = reference_process(seg, self.phone2idx)
        for field in ("phoneme", "note_pitch", "note_type", "mel2note"):
            want = np.load(REF / f"prompt_{field}.npy")
            self.assertEqual(got[field].shape, want.shape, f"prompt {field} shape")
            self.assertTrue(np.array_equal(got[field], want),
                            f"prompt {field}: {_array_report(got[field], want)}")
        self.assertEqual(got["frames"], 321)
        self.assertEqual(got["merged_notes"], 11)

    def test_target_replica_matches_shipped_dumps(self):
        seg = _first_segment(REF / "target_meta.json")
        got = reference_process(seg, self.phone2idx)
        for field in ("phoneme", "note_pitch", "note_type"):
            want = np.load(REF / f"target_{field}.npy")
            self.assertTrue(
                np.array_equal(got[field], want),
                f"target {field}: {_array_report(got[field], want)}",
            )
        want = np.load(REF / "target_mel2note.npy")
        # The shipped dump was produced with CPython 3.12 compensated summation
        # (2548 frames); the reference environment and the C++ runtime give
        # 2547.  Everything except the final frame must be identical, and the
        # extra dumped frame carries the same last-note marker as ours.
        self.assertEqual(len(want) - len(got["mel2note"]), 1)
        ours = got["mel2note"]
        self.assertTrue(np.array_equal(ours[:-1], want[: len(ours) - 1]))
        self.assertEqual(int(ours[-1]), int(want[-1]))
        self.assertEqual(got["n_mel"], 2547)
        self.assertEqual(got["frames"], 2547)
        self.assertEqual(got["merged_notes"], 86)

    def test_f0_shorter_than_mel2note_truncates_frames(self):
        """DataProcessor truncates *frames* (not just f0) when f0 is short.

        This is the phase-2 trap behind ``--f0``: a metadata file whose f0 has
        fewer entries than mel2note silently shortens the target, so the tool
        always emits f0 with exactly ``frames`` entries.
        """
        seg = json.loads(json.dumps(_first_segment(REF / "target_meta.json")))
        full = reference_process(seg, self.phone2idx)
        self.assertEqual(full["frames"], 2547)
        values = seg["f0"].split()
        self.assertGreater(len(values), 1000)
        seg["f0"] = " ".join(values[:1000])
        short = reference_process(seg, self.phone2idx)
        self.assertEqual(short["frames"], 1000)
        self.assertEqual(short["n_mel"], 2547)
        self.assertEqual(len(short["mel2note"]), 1000)
        self.assertTrue(np.array_equal(short["mel2note"], full["mel2note"][:1000]))
        self.assertEqual(len(short["f0"]), 1000)

    def test_bankers_rounding(self):
        for x in (0.5, 1.5, 2.5, 3.5, 10.5, 2547.5, -0.5, -1.5, -2.5):
            self.assertEqual(
                sm._round_half_even(x), int(np.round(x)), f"round({x}) must be half-to-even"
            )

    def test_sp_note_type_is_forced_to_1(self):
        seg = json.loads(json.dumps(_first_segment(REF / "prompt_meta.json")))
        # corrupt note_type of the <SP> notes; merge_phoneme must force 1
        types = seg["note_type"].split()
        phones = seg["phoneme"].split()
        for i, ph in enumerate(phones):
            if ph == "<SP>":
                types[i] = "3"
        seg["note_type"] = " ".join(types)
        meta = merge_phoneme(seg)
        for ph, ty in zip(meta["phoneme"], meta["note_type"]):
            if ph == "<SP>":
                self.assertEqual(ty, 1)

    def test_merge_consecutive_identical_sp(self):
        seg = {
            "duration": "0.10 0.20 0.30 0.40",
            "phoneme": "<SP> <SP> zh_ma1 <SP>",
            "note_pitch": "0 0 60 0",
            "note_type": "1 1 2 1",
        }
        meta = merge_phoneme(seg)
        self.assertEqual(meta["phoneme"], ["<SP>", "zh_ma1", "<SP>"])
        self.assertAlmostEqual(meta["duration"][0], 0.30, places=9)
        # same <SP> run but different pitch is NOT merged
        seg2 = {
            "duration": "0.10 0.20",
            "phoneme": "<SP> <SP>",
            "note_pitch": "0 12",
            "note_type": "1 1",
        }
        self.assertEqual(len(merge_phoneme(seg2)["phoneme"]), 2)

    def test_english_token_expansion(self):
        seg = {
            "duration": "0.50",
            "phoneme": "en_HH-ER0",
            "note_pitch": "62",
            "note_type": "2",
        }
        got = reference_process(seg, self.phone2idx)
        # <PAD> <BOW> en_HH en_ER0 <SEP> <EOW>
        self.assertEqual(got["merged_notes"], 1)
        self.assertEqual(len(got["phoneme"]), 6)
        self.assertEqual(got["frames"], 25)
        self.assertEqual(int(got["mel2note"][0]), 1)


# ---------------------------------------------------------------------------
# 2. round-trip: official metadata -> score -> metadata
# ---------------------------------------------------------------------------
class TestRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.phone2idx = load_phone_map(PHONESET)

    def test_roundtrip_all_official_metas(self):
        for path in EXAMPLE_METAS:
            with self.subTest(meta=path.name):
                self.assertTrue(path.is_file(), f"missing example {path}")
                seg = _first_segment(path)
                score = sm.meta_to_score(seg)
                rebuilt = sm.build_meta(score, phoneset_path=PHONESET)
                for field in ("duration", "text", "phoneme", "note_pitch", "note_type"):
                    self.assertEqual(
                        seg[field].split(),
                        rebuilt[field].split(),
                        f"{path.name}: {field} changed in the round-trip",
                    )
                self.assertEqual(seg["time"], rebuilt["time"], f"{path.name}: time")
                self.assertEqual(seg["index"], rebuilt["index"])
                self.assertEqual(seg["language"], rebuilt["language"])
                a = reference_process(seg, self.phone2idx)
                b = reference_process(rebuilt, self.phone2idx)
                for field in ("mel2note", "phoneme", "note_pitch", "note_type"):
                    self.assertTrue(
                        np.array_equal(a[field], b[field]),
                        f"{path.name}: {field} differs after round-trip: "
                        f"{_array_report(a[field], b[field])}",
                    )
                self.assertEqual(a["frames"], b["frames"], f"{path.name}: frames")

    def test_roundtrip_keeps_f0_truncation_semantics(self):
        seg = _first_segment(REF / "target_meta.json")
        rebuilt = sm.build_meta(sm.meta_to_score(seg), phoneset_path=PHONESET)
        self.assertNotIn("f0", rebuilt)  # score control: f0 omitted on purpose
        self.assertEqual(reference_process(seg, self.phone2idx)["frames"], 2547)
        self.assertEqual(reference_process(rebuilt, self.phone2idx)["frames"], 2547)


# ---------------------------------------------------------------------------
# 3. score -> meta behaviour
# ---------------------------------------------------------------------------
def _score(*notes, **root) -> dict:
    base = {"index": "t", "language": "Mandarin", "time_start_ms": 0, "notes": list(notes)}
    base.update(root)
    return base


def _note(start, dur, pitch=None, **kw) -> dict:
    n = {"start_ms": start, "dur_ms": dur}
    if pitch is not None:
        n["pitch_midi"] = pitch
    n.update(kw)
    return n


class TestScoreToMeta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.phones = [str(p) for p in _load_json(PHONESET)]

    def build(self, score, **kw):
        return sm.build_meta(score, phoneset_path=PHONESET, **kw)

    def test_lyric_pinyin_phone_and_types(self):
        seg = self.build(
            _score(
                _note(0, 400, 62, lyric="\u5929"),        # 天
                _note(400, 200, 64, lyric="-"),           # melisma
                _note(600, 200, 0, lyric="<SP>"),         # rest
                _note(800, 400, 67, pinyin="ma"),         # pinyin, no tone
                _note(1200, 200, 67, phone="zh_de5"),     # explicit phone
            )
        )
        self.assertEqual(seg["phoneme"].split(),
                         ["zh_tian1", "zh_tian1", "<SP>", "zh_ma5", "zh_de5"])
        self.assertEqual(seg["note_type"].split(), ["2", "3", "1", "2", "2"])
        self.assertEqual(seg["note_pitch"].split(), ["62", "64", "0", "67", "67"])
        self.assertEqual(seg["text"].split()[0], "\u5929")
        self.assertEqual(seg["text"].split()[1], "\u5929")
        meta = merge_phoneme(seg)
        self.assertEqual(meta["note_type"][1], 3)

    def test_tone_default_and_tone_override(self):
        seg = self.build(
            _score(
                _note(0, 500, 60, pinyin="ma", tone=3),
                _note(500, 500, 60, pinyin="ma"),
            ),
            tone_default=5,
        )
        self.assertEqual(seg["phoneme"], "zh_ma3 zh_ma5")
        seg2 = self.build(_score(_note(0, 500, 60, pinyin="ma")), tone_default=4)
        self.assertEqual(seg2["phoneme"], "zh_ma4")

    def test_pinyin_ue_and_u_colon_normalisation(self):
        seg = self.build(
            _score(
                _note(0, 300, 60, pinyin="lv4"),
                _note(300, 300, 60, pinyin="n\u00fc3"),
                _note(600, 300, 60, pinyin="lu:4"),
                _note(900, 300, 60, phone="zh_nv3"),
            )
        )
        self.assertEqual(seg["phoneme"], "zh_lu:4 zh_nu:3 zh_lu:4 zh_nu:3")
        for tok in seg["phoneme"].split():
            self.assertIn(tok, self.phones)

    def test_note_type_override_roundtrip_style(self):
        seg = self.build(
            _score(
                _note(0, 400, 60, lyric="\u554a", phone="zh_a5", note_type=2),
                _note(400, 400, 60, lyric="\u554a", phone="zh_a5", note_type=3),
                _note(800, 400, 0, lyric="<SP>", note_type=3),  # forced back to 1
            )
        )
        self.assertEqual(seg["note_type"], "2 3 1")
        self.assertEqual(seg["phoneme"], "zh_a5 zh_a5 <SP>")

    def test_explicit_continuation_errors(self):
        with self.assertRaises(sm.ScoreError):
            self.build(_score(_note(0, 400, 60, lyric="-")))

    def test_special_tokens(self):
        # rests are merged when their type and (preserved) pitch agree
        seg = self.build(
            _score(
                _note(0, 300, None, lyric="<AP>"),
                _note(300, 300, None, phone="<AP>"),
                _note(600, 600, None, lyric="<sp>"),
            )
        )
        self.assertEqual(seg["phoneme"], "<SP>")
        self.assertEqual(seg["note_type"], "1")
        self.assertEqual(seg["note_pitch"], "0")
        self.assertEqual(seg["duration"], "1.20")
        # an explicit pitch on a rest is preserved (official prompt data does
        # this) and therefore blocks <SP> merging, exactly like merge_phoneme
        seg2 = self.build(
            _score(
                _note(0, 300, 60, lyric="<SP>"),
                _note(300, 300, 62, lyric="<SP>"),
            )
        )
        self.assertEqual(seg2["phoneme"], "<SP> <SP>")
        self.assertEqual(seg2["note_pitch"], "60 62")
        self.assertEqual(seg2["note_type"], "1 1")

    def test_gap_fill_and_append_sp(self):
        seg = self.build(
            _score(
                _note(500, 500, 60, phone="zh_ma1"),   # leading 500 ms
                _note(1500, 500, 62, phone="zh_ma2"),  # 500 ms gap
            ),
            append_sp_ms=400,
        )
        self.assertEqual(seg["phoneme"], "<SP> zh_ma1 <SP> zh_ma2 <SP>")
        self.assertEqual(seg["duration"], "0.50 0.50 0.50 0.50 0.40")
        self.assertEqual(seg["note_type"], "1 2 1 2 1")
        self.assertEqual(seg["time"], [0, 2400])
        # without gap filling the rests disappear (the caller opted out)
        seg2 = self.build(
            _score(_note(0, 500, 60, phone="zh_ma1"), _note(1000, 500, 62, phone="zh_ma2")),
            fill_gaps=False,
        )
        self.assertEqual(seg2["phoneme"], "zh_ma1 zh_ma2")

    def test_consecutive_rest_merge(self):
        seg = self.build(
            _score(
                _note(0, 300, 0, lyric="<SP>"),
                _note(300, 300, 0, lyric="<SP>"),
                _note(600, 400, 60, phone="zh_ma1"),
            )
        )
        self.assertEqual(seg["phoneme"], "<SP> zh_ma1")
        self.assertEqual(seg["duration"], "0.60 0.40")

    def test_pitch_hz(self):
        seg = self.build(_score(_note(0, 400, None, pitch_hz=440.0, phone="zh_ma1"),
                                _note(400, 400, None, pitch_hz=261.6256, phone="zh_ma2")))
        self.assertEqual(seg["note_pitch"], "69 60")

    def test_frames_and_tail_truncation(self):
        seg = self.build(_score(_note(0, 450, 60, phone="zh_ma1"),
                                _note(450, 450, 60, phone="zh_ma1")))
        # 0.90 s * 50 = 45 frames exactly; the trailing 0.5 frame of 1.45 s
        # inputs gets dropped by int() (documented)
        self.assertEqual(seg["duration"], "0.45 0.45")
        self.assertEqual(sm.describe_meta(seg)["frames"], 45)
        seg2 = self.build(_score(_note(0, 500, 60, phone="zh_ma1"),
                                 _note(500, 450, 60, phone="zh_ma1")))
        self.assertEqual(sm.describe_meta(seg2)["frames"], 47)  # 0.95*50 = 47.5
        self.assertAlmostEqual(sm.describe_meta(seg2)["tail_dropped_frames"], 0.5, places=9)

    def test_melody_f0(self):
        score = _score(
            _note(0, 500, 69, phone="zh_ma1"),    # A4 = 440 Hz
            _note(500, 500, 81, phone="zh_ma2"),  # A5 = 880 Hz
            _note(1000, 400, 0, lyric="<SP>"),
        )
        seg = self.build(score, control="melody")
        self.assertIn("f0", seg)
        durs = [float(x) for x in seg["duration"].split()]
        frames = int(sm.duration_sum(durs) * SR / HOP)
        f0 = [float(x) for x in seg["f0"].split()]
        self.assertEqual(len(f0), frames)  # exactly frames: never truncates
        self.assertEqual(frames, 70)
        # note boundaries are round(cum * 50): 0, 25, 50 frames
        self.assertEqual(f0[0], 440.0)
        self.assertEqual(f0[24], 440.0)
        self.assertEqual(f0[25], 880.0)
        self.assertEqual(f0[49], 880.0)
        self.assertTrue(all(v == 0.0 for v in f0[50:]))
        # score control omits f0 by default (matches the official reference,
        # which zeroes f0 in score mode)
        self.assertNotIn("f0", self.build(score, control="score"))
        # ... but it can be forced
        self.assertIn("f0", self.build(score, control="score", f0_mode="on"))
        self.assertNotIn("f0", self.build(score, control="melody", f0_mode="none"))

    def test_f0_uses_bankers_rounding_for_note_boundaries(self):
        # 0.05 s * 50 = 2.5 frames -> round-half-to-even = 2 (not 3)
        seg = self.build(
            _score(_note(0, 50, 69, phone="zh_ma1"), _note(50, 100, 81, phone="zh_ma2")),
            control="melody",
        )
        f0 = [float(x) for x in seg["f0"].split()]
        self.assertEqual(f0[:2], [440.0, 440.0])
        self.assertEqual(f0[2], 880.0)

    def test_english_explicit_phone(self):
        seg = self.build(
            _score(
                _note(0, 600, 65, lyric="her", phone="en_HH-ER0"),
                _note(600, 400, 65, lyric="her", phone="en_HH-ER0", note_type=3),
            )
        )
        self.assertEqual(seg["phoneme"], "en_HH-ER0 en_HH-ER0")
        self.assertEqual(seg["note_type"], "2 3")
        got = reference_process(seg, load_phone_map(PHONESET))
        # one en_ note expands to <BOW> en_HH en_ER0 <SEP> <EOW>
        self.assertEqual(len(got["phoneme"]), 1 + 2 * 5)

    def test_output_has_svs_cli_shape(self):
        seg = self.build(_score(
            _note(0, 500, 60, phone="zh_ma1"),
            _note(500, 500, 62, phone="zh_ma2"),
        ))
        self.assertEqual(list(seg), ["index", "language", "time", "duration", "text",
                                     "phoneme", "note_pitch", "note_type"])
        counts = {k: len(seg[k].split()) for k in ("duration", "text", "phoneme",
                                                   "note_pitch", "note_type")}
        self.assertEqual(len(set(counts.values())), 1, counts)
        for value in [seg["index"], seg["language"], seg["duration"], seg["text"],
                      seg["phoneme"], seg["note_pitch"], seg["note_type"]]:
            self.assertIsInstance(value, str)
        self.assertIsInstance(seg["time"], list)
        self.assertEqual(len(seg["time"]), 2)
        json.dumps(seg)  # serialisable
        for tok in seg["phoneme"].split():
            self.assertIn(tok, self.phones)

    def test_explicit_pitch_zero_is_allowed(self):
        # official data contains pitched notes with note_pitch 0 (no pitch info)
        seg = self.build(_score(_note(0, 500, 0, phone="zh_ma1")))
        self.assertEqual(seg["note_pitch"], "0")
        self.assertEqual(seg["note_type"], "2")


class TestErrors(unittest.TestCase):
    def build(self, score, **kw):
        return sm.build_meta(score, phoneset_path=PHONESET, **kw)

    def assert_error(self, score, needle, **kw):
        with self.assertRaises(sm.ScoreError) as ctx:
            self.build(score, **kw)
        self.assertIn(needle, str(ctx.exception).lower())

    def test_unknown_phone_suggests_candidates(self):
        with self.assertRaises(sm.ScoreError) as ctx:
            self.build(_score(_note(0, 500, 60, phone="zh_ni9")))
        msg = str(ctx.exception)
        self.assertIn("unknown phoneme", msg)
        self.assertIn("candidates", msg)
        self.assertTrue("zh_ni" in msg, msg)

    def test_unknown_english_phone(self):
        with self.assertRaises(sm.ScoreError) as ctx:
            self.build(_score(_note(0, 500, 60, phone="en_QQ")))
        self.assertIn("unknown English phone", str(ctx.exception))

    def test_overlap(self):
        self.assert_error(
            _score(_note(0, 500, 60, phone="zh_ma1"),
                   _note(400, 500, 62, phone="zh_ma2")),
            "overlap",
        )

    def test_missing_pitch(self):
        self.assert_error(_score({"start_ms": 0, "dur_ms": 500, "phone": "zh_ma1"}),
                          "pitch")

    def test_missing_lyric_and_phone(self):
        self.assert_error(_score(_note(0, 500, 60)), "neither lyric")

    def test_multichar_hanzi(self):
        self.assert_error(_score(_note(0, 500, 60, lyric="\u6211\u4eec")), "one note")

    def test_duration_rounds_to_zero(self):
        self.assert_error(_score(_note(0, 3, 60, phone="zh_ma1")), "rounds to 0")

    def test_empty_notes(self):
        with self.assertRaises(sm.ScoreError):
            self.build({"notes": []})

    def test_bad_control_and_fps(self):
        score = _score(_note(0, 500, 60, phone="zh_ma1"))
        self.assert_error(score, "control", control="pitch")
        self.assert_error(score, "fps", fps=60)
        self.assert_error(score, "f0_mode", f0_mode="sometimes")

    def test_bad_tone(self):
        self.assert_error(_score(_note(0, 500, 60, pinyin="ni", tone=9)), "tone")

    def test_unknown_lyric(self):
        self.assert_error(_score(_note(0, 500, 60, lyric="\u3042")), "cannot map")


# ---------------------------------------------------------------------------
# 4. optional: real official DataProcessor cross-check
# ---------------------------------------------------------------------------
def _find_official_python() -> Path | None:
    if os.environ.get("SVS_TEST_OFFICIAL", "1") in ("0", "false", "False"):
        return None
    candidates = [
        Path(os.environ.get("SVS_OFFICIAL_PYTHON", "")),
        ROOT / "build" / "venv-soulx" / "Scripts" / "python.exe",
        ROOT / "build" / "venv-soulx" / "bin" / "python",
    ]
    for cand in candidates:
        if str(cand) and cand.is_file():
            return cand
    return None


_OFFICIAL_SCRIPT = r"""
import json, sys
import numpy as np
from soulxsinger.utils.data_processor import DataProcessor

phoneset, npz_path = sys.argv[1], sys.argv[2]
paths = sys.argv[3:]
dp = DataProcessor(hop_size=480, sample_rate=24000, phoneset_path=phoneset, device="cpu")
out = {}
for i, path in enumerate(paths):
    with open(path, "r", encoding="utf-8-sig") as f:
        meta = json.load(f)
    if isinstance(meta, list):
        meta = meta[0]
    item = dp.process(meta)          # no wav_path: skips the waveform branch
    out["mel2note_%d" % i] = item["mel2note"][0].numpy()
    out["phoneme_%d" % i] = item["phoneme"][0].numpy()
    out["note_pitch_%d" % i] = item["note_pitch"][0].numpy()
    out["note_type_%d" % i] = item["note_type"][0].numpy()
    if item["f0"] is not None:
        out["f0_%d" % i] = item["f0"][0].numpy()
np.savez(npz_path, **out)
"""


class TestOfficialDataProcessorCrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official = _find_official_python()
        if cls.official is None:
            raise unittest.SkipTest("no official python env (build/venv-soulx)")
        cls.phone2idx = load_phone_map(PHONESET)

    def test_generated_meta_against_official_dataprocessor(self):
        # 1) the two shipped reference metas
        # 2) a tool-generated score/meta pair (Mandarin + rest + melisma + english)
        score = _score(
            _note(0, 400, 62, lyric="\u5929"),
            _note(400, 200, 64, lyric="-"),
            _note(600, 200, 0, lyric="<SP>"),
            _note(800, 400, 67, pinyin="ni3"),
            _note(1200, 300, 65, phone="en_HH-ER0"),
            _note(1500, 234, 60, phone="zh_ma1"),
        )
        generated = sm.build_meta(score, phoneset_path=PHONESET)
        metas = [
            REF / "prompt_meta.json",
            REF / "target_meta.json",
        ]
        with tempfile.TemporaryDirectory(prefix="svsmeta_test_") as tmp:
            tmp_path = Path(tmp)
            gen_path = tmp_path / "generated_meta.json"
            gen_path.write_text(json.dumps([generated], ensure_ascii=False, indent=2),
                                encoding="utf-8")
            metas.append(gen_path)
            script_path = tmp_path / "official_process.py"
            script_path.write_text(_OFFICIAL_SCRIPT, encoding="utf-8")
            npz_path = tmp_path / "official.npz"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(UPSTREAM) + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(
                [str(self.official), str(script_path), str(PHONESET), str(npz_path),
                 *[str(m) for m in metas]],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300,
            )
            if proc.returncode != 0:
                raise unittest.SkipTest(
                    f"official DataProcessor unavailable: {proc.stderr.strip()[:500]}"
                )
            with np.load(npz_path) as data:
                official = {k: data[k] for k in data.files}

        for i, path in enumerate(metas):
            seg = generated if path == gen_path else _first_segment(path)
            ours = reference_process(seg, self.phone2idx)
            for field in ("mel2note", "phoneme", "note_pitch", "note_type"):
                want = official[f"{field}_{i}"]
                self.assertEqual(ours[field].shape, want.shape,
                                 f"{path.name}: {field} shape vs official")
                self.assertTrue(np.array_equal(ours[field], want),
                                f"{path.name}: {field} differs from official "
                                f"DataProcessor: {_array_report(ours[field], want)}")
            if f"f0_{i}" in official:
                self.assertTrue(np.array_equal(ours["f0"], official[f"f0_{i}"]),
                                f"{path.name}: f0 differs from official DataProcessor")


# ---------------------------------------------------------------------------
# 5. upstream G2P parity (Mandarin, soft dependency)
# ---------------------------------------------------------------------------
class TestMandarinG2P(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sm._pypinyin_backend() is None:
            raise unittest.SkipTest("pypinyin not installed")
        cls.phones = set(_load_json(PHONESET))

    def _official_zh_pairs(self, path: Path):
        seg = _first_segment(path)
        words = seg["text"].split()
        phones = seg["phoneme"].split()
        pairs = [(w, p) for w, p in zip(words, phones) if p != "<SP>"]
        return pairs

    def _ours(self, path: Path):
        seg = _first_segment(path)
        words = seg["text"].split()
        chars = [w for w, p in zip(words, seg["phoneme"].split())
                 if p != "<SP>" and len(w) == 1 and sm._HANZI_RE.fullmatch(w)]
        tokens = sm.g2p_mandarin(chars)
        return list(zip(chars, tokens))

    def test_matches_official_zh_prompt(self):
        path = EXAMPLE / "zh_prompt.json"
        official = [(w, p) for w, p in self._official_zh_pairs(path)
                    if len(w) == 1 and sm._HANZI_RE.fullmatch(w)]
        ours = self._ours(path)
        self.assertEqual(len(official), len(ours))
        diffs = [(a, b) for a, b in zip(official, ours) if a[1] != b[1]]
        self.assertEqual(diffs, [], f"pypinyin vs official g2pM differences: {diffs}")
        for _, tok in ours:
            self.assertIn(tok, self.phones)

    def test_matches_official_zh_target(self):
        path = EXAMPLE / "zh_target.json"
        official = [(w, p) for w, p in self._official_zh_pairs(path)
                    if len(w) == 1 and sm._HANZI_RE.fullmatch(w)]
        ours = self._ours(path)
        diffs = [(a, b) for a, b in zip(official, ours) if a[1] != b[1]]
        self.assertEqual(diffs, [], f"pypinyin vs official g2pM differences: {diffs}")

    def test_music_mostly_matches(self):
        path = EXAMPLE / "music.json"
        official = [(w, p) for w, p in self._official_zh_pairs(path)
                    if len(w) == 1 and sm._HANZI_RE.fullmatch(w)]
        ours = self._ours(path)
        self.assertEqual(len(official), len(ours))
        diffs = [(a, b) for a, b in zip(official, ours) if a[1] != b[1]]
        # pypinyin and g2pM disagree on a couple of polyphones (e.g. 为 wei2/wei4)
        self.assertLessEqual(len(diffs), 3, f"too many G2P differences: {diffs}")
        for _, tok in ours:
            self.assertIn(tok, self.phones)


# ---------------------------------------------------------------------------
# 6. CLI wiring / file output
# ---------------------------------------------------------------------------
class TestCLI(unittest.TestCase):
    def test_cli_build_and_reverse(self):
        with tempfile.TemporaryDirectory(prefix="svsmeta_cli_") as tmp:
            tmp_path = Path(tmp)
            score = _score(
                _note(0, 500, 62, phone="zh_ma1"),
                _note(500, 500, 64, lyric="<SP>"),
                _note(1000, 500, 65, phone="zh_ma2"),
            )
            score_path = tmp_path / "score.json"
            score_path.write_text(json.dumps(score, ensure_ascii=False), encoding="utf-8")
            meta_path = tmp_path / "out" / "meta.json"
            meta_path.parent.mkdir()
            rc = sm.main(["--score", str(score_path), "--out", str(meta_path),
                          "--phoneset", str(PHONESET), "--control", "melody", "--quiet"])
            self.assertEqual(rc, 0)
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertIsInstance(data, list)
            self.assertEqual(len(data), 1)
            self.assertIn("f0", data[0])
            self.assertEqual(data[0]["phoneme"], "zh_ma1 <SP> zh_ma2")

            back_path = tmp_path / "score_back.json"
            rc = sm.main(["--reverse", "--meta", str(meta_path), "--out", str(back_path),
                          "--quiet"])
            self.assertEqual(rc, 0)
            back = json.loads(back_path.read_text(encoding="utf-8"))
            self.assertEqual(len(back["notes"]), 3)
            self.assertEqual(back["notes"][0]["phone"], "zh_ma1")

    def test_cli_error_exit_code(self):
        with tempfile.TemporaryDirectory(prefix="svsmeta_err_") as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text(json.dumps(_score(_note(0, 500, 60, phone="nope"))), encoding="utf-8")
            rc = sm.main(["--score", str(p), "--phoneset", str(PHONESET), "--quiet"])
            self.assertEqual(rc, 2)

    def test_load_score_accepts_bom(self):
        with tempfile.TemporaryDirectory(prefix="svsmeta_bom_") as tmp:
            p = Path(tmp) / "score.json"
            text = json.dumps(_score(_note(0, 500, 60, phone="zh_ma1")))
            p.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
            data = sm.load_score(p)
            self.assertEqual(len(data["notes"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
