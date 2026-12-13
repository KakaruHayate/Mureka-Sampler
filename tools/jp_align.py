#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Japanese morae <-> note alignment (fallback for the official RWBD).

The official SoulX-Singer preprocess pipeline labels notes with words using
RWBD (`preprocess/tools/note_transcription/model.py::post_process`), which was
trained on Mandarin/English.  Japanese morae do not line up with those word
statistics, so when RWBD yields no `note2words` (or the words are morae) this
module aligns mora-by-mora with a monotone DP/DTW on `notes x morae`.

Model
-----
* Every *sung* note gets exactly one mora, or `None` (decoration / breath /
  spurious ROSVOT note).
* A mora may cover a run of consecutive notes (melisma, long vowel ー, 転音).
* A mora may be skipped entirely (ASR extra syllable, whisper hallucination).
* Assignment is monotone: mora indices never decrease with note index.

Cost of covering notes `[i-L, i)` with mora `j`:

    dur_weight * | sum(p_i..i+L-1) - q_j |  +  repeat_penalty * (L - 1)

where `p` / `q` are note / mora durations normalised by their own totals (so a
constant tempo mismatch cancels out).  Skipping a mora costs `skip_penalty`;
skipping a note (assigning `None`) costs `skip_note_penalty / mean(p) * p_i`,
i.e. an average-length note is worth `skip_note_penalty` and dropping a long
note costs proportionally more (a 40 ms ROSVOT blip is cheap to drop, a real
note is not).

Public API
----------
`align_morae(notes, morae)`           -> per-note mora string or None
`align_with_info(notes, morae)`       -> (same, info dict: skipped morae, cost)
`notes_from_segments(segments)`       -> absolute-time notes from segments.json
`morae_from_words(words, word_durs)`  -> morae + `<SP>` spans from ASR output
`to_meta_notes(notes, assign)`        -> jp_meta.notes_to_meta input rows

Pure Python + numpy, CPU only.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import jp_g2p  # noqa: E402

import numpy as np  # noqa: E402

__all__ = ["align_morae", "align_with_info", "notes_from_segments",
           "morae_from_words", "to_meta_notes", "alignment_report",
           "SP", "DEFAULTS"]

SP = "<SP>"

# Defaults (see the module docstring for what each one buys).
DEFAULTS = dict(
    mode="dp",
    dur_weight=1.0,          # weight of the normalised duration mismatch
    skip_penalty=0.20,       # drop a mora with no note at all
    skip_note_penalty=0.06,  # drop a note (decoration/breath); scales with length
    repeat_penalty=0.05,     # extra note inside one mora (melisma step)
    max_notes_per_mora=8,    # longest melisma run the DP may build
    max_cells=9_000_000,     # guard: (notes+1)*(morae+1) grid cells
)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _note_dur(n):
    """Duration of a note dict in seconds (0.0 for degenerate rows)."""
    if n.get("dur_s") is not None:
        d = float(n["dur_s"])
    elif n.get("dur") is not None:
        d = float(n["dur"])
    else:
        d = float(n["end_s"]) - float(n["start_s"])
    return d if d > 0.0 else 0.0


def _is_rest(n):
    """Rest row: explicit flag, official type 1, or zero duration."""
    if n.get("rest"):
        return True
    if n.get("type") is not None and int(n["type"]) == 1:
        return True
    return _note_dur(n) <= 0.0


def _mora_str(m):
    if isinstance(m, str):
        return m
    if isinstance(m, dict):
        return m.get("mora") or m.get("text") or ""
    return str(m)


def _mora_dur(m):
    if isinstance(m, dict):
        for k in ("dur_s", "dur"):
            if m.get(k) is not None:
                return max(0.0, float(m[k]))
        if m.get("end_s") is not None and m.get("start_s") is not None:
            return max(0.0, float(m["end_s"]) - float(m["start_s"]))
    return 0.0


def _norm(x):
    """Share of the total; uniform when the durations carry no information."""
    if x.size == 0:
        return x
    s = float(x.sum())
    if not np.isfinite(s) or s <= 0.0:
        return np.full(x.size, 1.0 / x.size)
    return x / s


# --------------------------------------------------------------------------
# 1. the DP
# --------------------------------------------------------------------------
def _skip_pass(raw, s):
    """Prefix-min with a linear skip cost: dp[j] = min_{k<=j} raw[k]+(j-k)*s.

    Vectorised: running minimum of raw[k]-(k*s), then add back j*s.
    Returns (dp, src) where src[j] is the column the cell was reached from.
    """
    n = raw.size
    j = np.arange(n, dtype=np.float64)
    tmp = raw - j * s
    run = np.minimum.accumulate(tmp)
    idx = np.arange(n, dtype=np.int32)
    # first index at which the running minimum was (re)achieved
    rec = np.where(tmp <= run + 1e-12, idx, np.int32(-1))
    src = np.maximum.accumulate(rec)
    return run + j * s, src


def _dp_assign(p, q, skip_penalty, skip_note_penalty, repeat_penalty,
               dur_weight, lmax, max_cells):
    """Monotone DP over the (notes x morae) grid.

    p: normalised note duration shares (len N), q: mora shares (len M).
    Returns (assign, info); assign[t] is the 0-based mora index of filtered
    note t, or None when that note carries no lyric.
    """
    N, M = p.size, q.size
    assign = [None] * N
    if N == 0 or M == 0:
        return assign, dict(skipped_morae=list(range(M)), runs_at_cap=0,
                            cost=None, assign_idx=list(assign))

    cells = (N + 1) * (M + 1)
    if cells > max_cells:
        raise ValueError(
            "alignment grid too large: %d notes x %d morae = %d cells "
            "(max_cells=%d); align per segment instead"
            % (N, M, cells, max_cells))

    inf = np.inf
    cp = np.concatenate(([0.0], np.cumsum(p)))      # cumulative note shares
    dp = np.full((N + 1, M + 1), inf)
    src = np.zeros((N + 1, M + 1), dtype=np.int32)  # column we skipped from
    bpl = np.zeros((N + 1, M + 1), dtype=np.uint8)  # run length, 0 = None edge
    s, sn, rp = float(skip_penalty), float(skip_note_penalty), float(repeat_penalty)

    # row 0: no notes at all, morae can only be skipped
    raw0 = np.full(M + 1, inf)
    raw0[0] = 0.0
    dp[0], src[0] = _skip_pass(raw0, s)

    lmax = max(1, int(lmax))
    inv_mean = float(N)                             # 1 / mean(p), p sums to 1
    for i in range(1, N + 1):
        # note i-1 carries no lyric: cheap for a blip, expensive for a real note
        raw = dp[i - 1] + sn * inv_mean * p[i - 1]
        brow = np.zeros(M + 1, dtype=np.uint8)
        for L in range(1, min(lmax, i) + 1):
            psum = (cp[i] - cp[i - L]) * dur_weight
            cost = np.abs(psum - q) + rp * (L - 1)
            cand = dp[i - L][:M] + cost             # dp[i-L][j-1] -> column j
            better = cand < raw[1:]
            if better.any():
                raw[1:][better] = cand[better]
                brow[1:][better] = L
        dp[i], src[i] = _skip_pass(raw, s)
        bpl[i] = brow

    if not np.isfinite(dp[N, M]):
        raise ValueError("no monotone alignment exists (check the durations)")

    # ---- backtrace ----
    i, j = N, M
    runs_at_cap = 0
    while i > 0 or j > 0:
        k = int(src[i, j])
        if k != j:                                  # morae k..j-1 were skipped
            j = k
            continue
        L = int(bpl[i, j])
        if L == 0:                                  # note i-1 dropped
            assign[i - 1] = None
            i -= 1
        else:
            if L == lmax:
                runs_at_cap += 1
            for t in range(i - L, i):
                assign[t] = j - 1
            i -= L
            j -= 1

    used = {a for a in assign if a is not None}
    info = dict(skipped_morae=[j for j in range(M) if j not in used],
                runs_at_cap=runs_at_cap, cost=float(dp[N, M]),
                assign_idx=list(assign))
    return assign, info


def _proportional_assign(p, q):
    """Cheap baseline: cut the note timeline at the mora cumulative boundaries."""
    N, M = p.size, q.size
    assign = [None] * N
    if N == 0 or M == 0:
        return assign, dict(skipped_morae=list(range(M)), runs_at_cap=0,
                            cost=None, assign_idx=list(assign))
    cn = np.cumsum(p)
    cq = np.cumsum(q)
    prev = 0
    for t in range(N):
        centre = cn[t] - 0.5 * p[t]                  # note centre, normalised
        j = int(np.searchsorted(cq, centre, side="right"))
        j = min(max(j, prev), M - 1)
        prev = j
        assign[t] = j
    used = {a for a in assign if a is not None}
    return assign, dict(skipped_morae=[j for j in range(M) if j not in used],
                        runs_at_cap=0, cost=None, assign_idx=list(assign))


def align_morae(notes, morae, **kw):
    """Align morae to notes; returns a list as long as `notes`.

    notes: [{start_s, end_s, pitch, ...}] sorted by time (rest rows allowed;
           rows flagged rest / type==1 / zero length are excluded from the DP
           and always get None).
    morae: [{mora, dur_s}] sung morae only, order preserved; `<SP>` must be
           stripped beforehand (`morae_from_words` does that).

    Each element of the result is the mora string for that note, or None.
    """
    cfg = dict(DEFAULTS)
    cfg.update(kw)
    mode = cfg["mode"]
    if mode not in ("dp", "proportional"):
        raise ValueError("unknown mode %r (use 'dp' or 'proportional')" % (mode,))

    notes = list(notes or [])
    morae = list(morae or [])
    out = [None] * len(notes)

    sung = [t for t, n in enumerate(notes) if not _is_rest(n)]
    p = _norm(np.array([_note_dur(notes[t]) for t in sung], dtype=np.float64))
    q = _norm(np.array([_mora_dur(m) for m in morae], dtype=np.float64))

    if p.size == 0 or q.size == 0:
        assign = [None] * len(sung)
        info = dict(skipped_morae=list(range(len(morae))), runs_at_cap=0,
                    cost=0.0 if q.size else None, assign_idx=list(assign))
    elif mode == "dp":
        assign, info = _dp_assign(p, q, cfg["skip_penalty"],
                                  cfg["skip_note_penalty"],
                                  cfg["repeat_penalty"], cfg["dur_weight"],
                                  cfg["max_notes_per_mora"], cfg["max_cells"])
    else:
        assign, info = _proportional_assign(p, q)

    names = [_mora_str(m) for m in morae]
    for slot, t in enumerate(sung):
        a = assign[slot]
        out[t] = None if a is None else names[a]
    align_morae.last_info = info
    return out


def align_with_info(notes, morae, **kw):
    """`align_morae` plus its index-based info dict (skipped morae, cost...)."""
    assign = align_morae(notes, morae, **kw)
    return assign, align_morae.last_info


align_morae.last_info = {}


# --------------------------------------------------------------------------
# 2. official segments.json -> absolute-time notes
# --------------------------------------------------------------------------
def notes_from_segments(segments, *, sp_text=SP, strict=False):
    """Expand official `segments.json` rows into absolute-time notes.

    Each row carries `start_time_ms`, `end_time_ms`, `note_pitch`, `note_dur`,
    `note_text`, `note_type` (see NoteTranscriber.post_process).  `note_dur` is
    the per-note duration in seconds, so absolute times are the running sum of
    `note_dur` starting at `start_time_ms / 1000`.  `note_text` may be shorter
    than `note_dur` (post_process drops word indices out of range), so every
    list is read defensively.

    A note is a rest when its text is `<SP>`, its official type is 1, or its
    duration is non-positive; rests keep their slot in the output list so the
    result lines up 1:1 with the segment's note lists.
    """
    out = []
    for si, seg in enumerate(segments or []):
        durs = list(seg.get("note_dur") or [])
        texts = list(seg.get("note_text") or [])
        pitches = list(seg.get("note_pitch") or [])
        types = list(seg.get("note_type") or [])
        if strict and not (len(durs) == len(texts) == len(pitches) == len(types)):
            raise ValueError("segment %d: ragged note lists (%d/%d/%d/%d)"
                             % (si, len(durs), len(texts), len(pitches), len(types)))
        n = max(len(durs), len(texts), len(pitches), len(types))
        st_ms = seg.get("start_time_ms")
        t = float(st_ms) / 1000.0 if st_ms not in ("", None) else 0.0
        offset = t
        for k in range(n):
            dur = float(durs[k]) if k < len(durs) else 0.0
            if dur < 0.0:
                dur = 0.0
            text = texts[k] if k < len(texts) else ""
            pitch = pitches[k] if k < len(pitches) else 0
            typ = int(types[k]) if k < len(types) else (1 if text in ("", sp_text) else 2)
            rest = (text in ("", sp_text)) or typ == 1 or dur <= 0.0
            out.append(dict(
                start_s=t, end_s=t + dur, dur_s=dur,
                pitch=0 if rest else int(round(float(pitch))),
                text=SP if rest else text,
                type=1 if rest else typ,
                rest=bool(rest),
                seg_index=si, note_index=k,
                item_name=seg.get("item_name", ""),
                wav_fn=seg.get("wav_fn", ""),
                offset_s=offset,
            ))
            t += dur
    return out


# --------------------------------------------------------------------------
# 3. ASR words -> morae
# --------------------------------------------------------------------------
def morae_from_words(words, word_durs=None, *, sp_text=SP):
    """ASR word list -> (morae, sp_spans).

    Multi-mora words are split with `jp_g2p.mora_split` (katakana folded to
    hiragana) and their duration is shared equally, which matches Japanese
    mora timing.  `<SP>` / empty entries are dropped from `morae` but their
    time span is kept in `sp_spans` so the caller can place rests.

    morae:    [{mora, dur_s, start_s, end_s, src_word, word_index}]
    sp_spans: [{start_s, end_s, dur_s, word_index}]
    """
    words = list(words or [])
    durs = list(word_durs or [])
    positive = [float(d) for d in durs if d is not None and float(d) > 0.0]
    default = (sum(positive) / len(positive)) if positive else 0.2

    morae, sp_spans = [], []
    t = 0.0
    for wi, w in enumerate(words):
        d = float(durs[wi]) if wi < len(durs) and durs[wi] is not None else default
        if d < 0.0:
            d = 0.0
        raw = "" if w is None else str(w).strip()
        if raw == "" or raw == sp_text:
            if d > 0.0:
                sp_spans.append(dict(start_s=t, end_s=t + d, dur_s=d, word_index=wi))
            t += d
            continue
        hira = jp_g2p.to_hiragana(raw)
        parts = [m for m in (jp_g2p.mora_split(hira) or [hira]) if m]
        if not parts:
            t += d
            continue
        slice_d = d / len(parts)
        for k, m in enumerate(parts):
            morae.append(dict(mora=m, dur_s=slice_d,
                              start_s=t + k * slice_d, end_s=t + (k + 1) * slice_d,
                              src_word=raw, word_index=wi))
        t += d
    return morae, sp_spans


# --------------------------------------------------------------------------
# 4. glue: aligned notes -> jp_meta rows / report
# --------------------------------------------------------------------------
def to_meta_notes(notes, assign, *, rest_pitch=0):
    """Aligned notes -> rows accepted by `jp_meta.notes_to_meta`.

    Fields: text / mora / pitch / dur / type with type 1=rest, 2=normal,
    3=continuation (the same mora continues on this note, i.e. a melisma step).
    Notes that got no mora become rests (type 1, pitch 0) so the timeline the
    runtime rebuilds from `duration` stays identical to the note list.
    """
    out = []
    prev = None
    for n, a in zip(notes, assign):
        dur = _note_dur(n)
        rest = _is_rest(n)
        if a is None or rest:
            out.append(dict(text="", mora="", pitch=rest_pitch, dur=dur, type=1))
            prev = None
            continue
        typ = 3 if a == prev else 2
        out.append(dict(text=a, mora=a,
                        pitch=int(round(float(n.get("pitch") or 0))),
                        dur=dur, type=typ))
        prev = a
    return out


def alignment_report(notes, assign, morae=None, info=None):
    """Coverage / health numbers for one alignment.

    `assign` is the list returned by `align_morae` (mora strings / None).
    `info` is `align_morae.last_info` (index based, authoritative); when it is
    missing the skipped morae are recovered by name, which conflates duplicate
    mora strings (two "a" in a row) -- pass `info` when that matters.
    """
    notes = list(notes or [])
    assign = list(assign or [])
    names = [_mora_str(m) for m in (morae or [])]
    sung = [t for t, n in enumerate(notes) if not _is_rest(n)]
    assigned = [t for t in sung if t < len(assign) and assign[t] is not None]
    repeats = sum(1 for k in range(1, len(sung))
                  if assign[sung[k]] is not None
                  and assign[sung[k]] == assign[sung[k - 1]])

    if info is None:
        used_idx, cursor = [], 0
        for a in assign:                 # ordered: reusing a mora is a run
            if a is None or not names:
                continue
            if cursor < len(names) and names[cursor] == a:
                used_idx.append(cursor)
            elif a in names:
                cursor = names.index(a)
                used_idx.append(cursor)
        skipped = [j for j in range(len(names)) if j not in set(used_idx)]
    else:
        skipped = list(info.get("skipped_morae") or [])

    monotone = True
    idx = (info or {}).get("assign_idx")
    if idx is not None:
        seq = [x for x in idx if x is not None]
        monotone = all(seq[k] <= seq[k + 1] for k in range(len(seq) - 1))

    return dict(
        notes=len(notes),
        sung_notes=len(sung),
        rests=len(notes) - len(sung),
        assigned=len(assigned),
        unassigned_sung=len(sung) - len(assigned),
        coverage=(len(assigned) / len(sung)) if sung else 0.0,
        repeat_notes=repeats,
        morae=len(names),
        morae_used=len(names) - len(skipped),
        morae_skipped=[names[j] for j in skipped if j < len(names)],
        monotone=monotone,
        cost=(info or {}).get("cost"),
        runs_at_cap=(info or {}).get("runs_at_cap", 0),
    )


# --------------------------------------------------------------------------
# self test
# --------------------------------------------------------------------------
def _mk_notes(durs, pitch=60, start=0.0):
    out, t = [], start
    for d in durs:
        out.append(dict(start_s=t, end_s=t + d, pitch=pitch))
        t += d
    return out


def _mk_morae(names, durs):
    return [dict(mora=n, dur_s=d) for n, d in zip(names, durs)]


def _case(name, notes, morae, expect, **kw):
    got, info = align_with_info(notes, morae, **kw)
    rep = alignment_report(notes, got, morae, info=info)
    ok = got == expect and rep["monotone"]
    return dict(case=name, ok=ok, got=got, expect=expect, report=rep,
                info={k: v for k, v in info.items() if k != "assign_idx"})


def selftest(out_dir=None):
    """Three required cases + glue / robustness cases; writes a UTF-8 report."""
    results = []

    # (a) perfect one-to-one: three equal notes, three equal morae
    notes = _mk_notes([0.5, 0.5, 0.5])
    morae = _mk_morae(["ka", "a", "ki"], [0.5, 0.5, 0.5])
    results.append(_case("a_one_to_one", notes, morae, ["ka", "a", "ki"]))

    # (b) ASR yields one extra (short) mora -> it is skipped, the remaining
    #     three stay in order (monotone, no note dropped)
    notes = _mk_notes([0.4, 0.4, 0.4])
    morae = _mk_morae(["ka", "a", "ki", "n"], [0.4, 0.4, 0.4, 0.1])
    b = _case("b_extra_mora", notes, morae, ["ka", "a", "ki"])
    b["ok"] = b["ok"] and b["report"]["morae_skipped"] == ["n"]
    results.append(b)

    # (c) long mora carried by three short notes (melisma / repeat)
    notes = _mk_notes([0.5, 0.15, 0.15, 0.15, 0.5])
    morae = _mk_morae(["ka", "o", "ru"], [0.5, 0.45, 0.5])
    results.append(_case("c_mora_over_notes", notes, morae,
                         ["ka", "o", "o", "o", "ru"]))

    # (d) decoration note: ASR heard no syllable for it -> None
    notes = _mk_notes([0.5, 0.2, 0.5, 0.5])
    morae = _mk_morae(["ka", "a", "ki"], [0.5, 0.5, 0.5])
    results.append(_case("d_decor_note", notes, morae, ["ka", None, "a", "ki"]))

    # (e) official segments layout: <SP> becomes a rest that never gets a mora
    segs = [dict(item_name="s0", wav_fn="vocal_0.wav", start_time_ms=1000,
                 end_time_ms=3000,
                 note_dur=[0.5, 0.4, 0.5, 0.6],
                 note_pitch=[60, 0, 62, 62],
                 note_text=["ka", "<SP>", "a", "a"],
                 note_type=[2, 1, 2, 3])]
    n_e = notes_from_segments(segs)
    e_morae = _mk_morae(["ka", "a"], [0.5, 1.0])
    got_e, info_e = align_with_info(n_e, e_morae)
    starts = [round(x["start_s"], 3) for x in n_e]
    results.append(dict(case="e_segments_rests",
                        ok=(got_e == ["ka", None, "a", "a"]
                            and starts == [1.0, 1.5, 1.9, 2.4]),
                        got=got_e, expect=["ka", None, "a", "a"],
                        report=alignment_report(n_e, got_e, e_morae, info=info_e),
                        info={"note_starts_s": starts}))

    # (f) ASR words -> morae (katakana, multi-mora word, <SP> gaps)
    words = ["<SP>", "キョウ", "は", "<SP>", "ラーメン"]
    wdurs = [0.3, 0.6, 0.2, 0.4, 0.9]
    f_morae, f_sp = morae_from_words(words, wdurs)
    f_names = [m["mora"] for m in f_morae]
    f_dur = sum(m["dur_s"] for m in f_morae) + sum(s["dur_s"] for s in f_sp)
    results.append(dict(case="f_words_to_morae",
                        ok=(f_names == ["きょ", "う", "は", "ら", "ー", "め", "ん"]
                            and abs(f_dur - sum(wdurs)) < 1e-6 and len(f_sp) == 2),
                        got=f_names,
                        expect=["きょ", "う", "は", "ら", "ー", "め", "ん"],
                        report={"morae": len(f_morae), "sp_spans": len(f_sp),
                                "morae_skipped": "-", "mora_dur": round(f_dur, 6)}))

    # (g) baseline mode covers every note and to_meta_notes types the repeats
    notes = _mk_notes([0.5, 0.15, 0.15, 0.15, 0.5])
    morae = _mk_morae(["ka", "o", "ru"], [0.5, 0.45, 0.5])
    got_g, info_g = align_with_info(notes, morae, mode="proportional")
    meta_g = to_meta_notes(notes, got_g)
    got_g_types = [(m["mora"], m["type"]) for m in meta_g]
    results.append(dict(case="g_proportional_and_types",
                        ok=(got_g_types == [("ka", 2), ("o", 2), ("o", 3),
                                            ("o", 3), ("ru", 2)]),
                        got=got_g_types,
                        expect=[("ka", 2), ("o", 2), ("o", 3), ("o", 3), ("ru", 2)],
                        report=alignment_report(notes, got_g, morae, info=info_g)))

    # (h) tempo mismatch: ASR morae twice as long as the notes -> still 1:1
    notes = _mk_notes([0.5, 0.5, 0.5])
    morae = _mk_morae(["ka", "a", "ki"], [0.25, 0.25, 0.25])
    got_h, info_h = align_with_info(notes, morae)
    results.append(dict(case="h_tempo_scale", ok=(got_h == ["ka", "a", "ki"]),
                        got=got_h, expect=["ka", "a", "ki"],
                        report=alignment_report(notes, got_h, morae, info=info_h)))

    # (i) invariants over randomised input (seeded): monotone, morae partition
    #     the input order, every note either has a mora or an explicit None
    rng = np.random.default_rng(20261212)
    bad = []
    trials = 120
    for trial in range(trials):
        nn = int(rng.integers(1, 30))
        nm = int(rng.integers(1, 30))
        nt = _mk_notes(rng.uniform(0.05, 1.0, nn).round(3).tolist())
        mt = _mk_morae(["m%d" % k for k in range(nm)],
                       rng.uniform(0.05, 1.0, nm).round(3).tolist())
        got, info = align_with_info(nt, mt)
        seq = [x for x in info["assign_idx"] if x is not None]
        used = set(seq)
        if len(got) != nn:
            bad.append((trial, "length"))
        elif any(seq[k] > seq[k + 1] for k in range(len(seq) - 1)):
            bad.append((trial, "monotone"))
        elif len(used) + len(info["skipped_morae"]) != nm:
            bad.append((trial, "morae partition"))
        elif any(g is not None and g not in {m["mora"] for m in mt} for g in got):
            bad.append((trial, "unknown mora"))
    results.append(dict(case="i_random_invariants", ok=not bad,
                        got="%d trials, %d violations %s" % (trials, len(bad), bad[:3]),
                        expect="0 violations",
                        report={"morae": "-", "sp_spans": "-",
                                "morae_skipped": "-", "mora_dur": 0.0}))

    # (j) realistic chunk size: 300 notes / 300 morae, report the wall time
    import time
    notes = _mk_notes((0.25 + 0.2 * rng.random(300)).round(3).tolist())
    morae = _mk_morae(["m%d" % k for k in range(300)],
                      (0.25 + 0.2 * rng.random(300)).round(3).tolist())
    t0 = time.perf_counter()
    got_j, info_j = align_with_info(notes, morae)
    dt = time.perf_counter() - t0
    rep_j = alignment_report(notes, got_j, morae, info=info_j)
    results.append(dict(case="j_300x300_perf",
                        ok=(len(got_j) == 300 and rep_j["coverage"] > 0.8 and dt < 5.0),
                        got="300x300 in %.2fs, coverage %.0f%%" % (
                            dt, rep_j["coverage"] * 100),
                        expect="300x300 < 5s, coverage > 80%",
                        report=rep_j))

    # (k) degenerate inputs must not explode and must stay index-aligned
    k_ok = (align_morae([], [dict(mora="a", dur_s=0.5)]) == []
            and align_morae(_mk_notes([0.5]), []) == [None]
            and align_morae([dict(start_s=0.0, end_s=0.5, pitch=0, rest=True)],
                            _mk_morae(["ka"], [0.5])) == [None]
            # no usable durations at all -> uniform fallback, still 1:1
            and align_morae(_mk_notes([0.5, 0.5]),
                            _mk_morae(["ka", "a"], [0.0, 0.0]))
            == ["ka", "a"])
    guard = ""
    try:
        align_morae(_mk_notes([0.2] * 500), _mk_morae(["a"] * 500, [0.2] * 500),
                    max_cells=1000)
        guard = "no-guard"
    except ValueError:
        guard = "guard-ok"
    k_ok = k_ok and guard == "guard-ok"
    results.append(dict(case="k_degenerate_inputs", ok=k_ok,
                        got=guard, expect="guard-ok",
                        report={"morae": "-", "sp_spans": "-",
                                "morae_skipped": "-", "mora_dur": 0.0}))

    n_ok = sum(1 for r in results if r["ok"])
    lines = ["jp_align selftest: %d/%d passed" % (n_ok, len(results))]
    for r in results:
        rep = r["report"]
        lines.append("  [%s] %-24s got=%s" % ("PASS" if r["ok"] else "FAIL",
                                              r["case"], r["got"]))
        if not r["ok"]:
            lines.append("        expect=%s" % (r["expect"],))
        if "coverage" in rep:
            cost = rep["cost"]
            lines.append("        coverage=%5.1f%% (%d/%d sung, %d rest) repeats=%d "
                         "morae=%d/%d skipped=%s monotone=%s cost=%s"
                         % (rep["coverage"] * 100.0, rep["assigned"],
                            rep["sung_notes"], rep["rests"], rep["repeat_notes"],
                            rep["morae_used"], rep["morae"], rep["morae_skipped"],
                            rep["monotone"],
                            "n/a" if cost is None else "%.4f" % cost))
        elif "morae" in rep:
            lines.append("        morae=%s sp_spans=%s dur=%.3fs" % (
                rep["morae"], rep["sp_spans"], rep["mora_dur"]))
        if r.get("info"):
            lines.append("        info=%s" % (r["info"],))
    lines.append("  defaults: " + ", ".join(
        "%s=%s" % (k, v) for k, v in DEFAULTS.items()))
    text = "\n".join(lines)

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(HERE), "_research", "jp", "align")
    try:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "selftest_report.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(passed=n_ok, total=len(results), results=results,
                           defaults=DEFAULTS), f, ensure_ascii=False, indent=1)
        text += "\n  report: %s" % path
    except OSError as err:          # the report is a nicety, not the acceptance
        text += "\n  report: skipped (%s)" % err
    return n_ok == len(results), text


def main(argv=None):
    import argparse
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="run built-in cases")
    ap.add_argument("--out-dir", default=None, help="where to write the report")
    args = ap.parse_args(argv)
    if args.selftest:
        ok, text = selftest(args.out_dir)
        print(text)
        return 0 if ok else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
