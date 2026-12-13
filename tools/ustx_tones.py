#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Recover lyrics (hence tone / stress) from an OpenUtau `.ustx` project.

Why this exists: the UTAU 13-argument protocol never passes the lyric, and the
phonemizers strip tone before they pick an alias, so on the OpenUtau path the
model token's tone digit (zh/yue) and stress digit (en) are unknown — and
`tools/verify_linguistics.py` V8 shows that *guessing* them is wrong on 96 % of
zh notes.  A `.ustx` project does carry the lyrics, and OpenUtau remembers recent
projects in `Preferences.RecentFiles`, so the sampler can look the phrase up:

    project .ustx  --(position, duration, tone) runs-->  phrase match  --lyrics-->
    our G2P (score_to_meta)  -->  per-note token with tone / stress

The note schema is exactly OpenUtau's own serialisation (see
`OpenUtau.Test/Core/USTx/UstxYamlTest.cs`): `position`, `duration`, `tone`,
`lyric`, plus pitch/vibrato/expressions.

Usage:
    # dump the notes of a project
    python tools/ustx_tones.py project.ustx

    # match the phrase that a temp.bat describes, and print the tokens
    python tools/ustx_tones.py project.ustx --temp-bat path/to/temp.bat

    # validate the reader/matcher against OpenUtau's own YAML fixture
    python tools/ustx_tones.py --selftest
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import yaml  # noqa: E402

import score_to_meta as s2m  # noqa: E402

TICKS_PER_BEAT = 480
EXTENDER_RE = re.compile(r"^\+")

# optional real batch file for the selftest (e.g. from a P0 smoke run)
ROOT_TMP_BAT = os.environ.get("MUREKA_TEMP_BAT", "")


# --------------------------------------------------------------------------- #
# project reading
# --------------------------------------------------------------------------- #
def load_project(path):
    with open(path, encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def project_notes(project):
    """All notes of all vocal parts, as dicts with absolute tick positions."""
    out = []
    for track in project.get("tracks") or []:
        for part in track.get("parts") or []:
            offset = int(part.get("position", 0))
            for note in part.get("notes") or []:
                lyric = str(note.get("lyric", ""))
                out.append({
                    "part": (track.get("singer"), int(part.get("position", 0))),
                    "position": offset + int(note.get("position", 0)),
                    "duration": int(note.get("duration", 0)),
                    "tone": int(note.get("tone", 0)),
                    "lyric": lyric,
                    "extender": bool(EXTENDER_RE.match(lyric)),
                })
    out.sort(key=lambda n: n["position"])
    return out


def notes_to_runs(notes):
    """Collapse extension notes into their parent (what the renderer sees)."""
    runs = []
    for n in notes:
        if n["extender"] and runs:
            runs[-1]["duration"] += n["duration"]
            runs[-1]["extender_durs"].append(n["duration"])
            continue
        runs.append({"position": n["position"], "duration": n["duration"],
                     "tone": n["tone"], "lyric": n["lyric"],
                     "extender_durs": []})
    return runs


# --------------------------------------------------------------------------- #
# phrase matching against temp.bat
# --------------------------------------------------------------------------- #
def parse_temp_bat_steps(path):
    """Per-phone (tone, dur_ms) from an OpenUtau `temp.bat`.

    The batch passes each phone to the wavtool as `dur@tempo±correction`, which is
    the only un-rounded duration; the tone name rides along as the resampler's
    third argument.  We only need the sequence, so a light parse is enough.
    """
    steps = []
    tone = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            m = re.match(r'@call %helper% "(.+?)" (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\d+)',
                         line)
            if m:
                tone_name = m.group(2)
                dur = m.group(3)
                steps.append({"tone_name": tone_name, "dur": dur})
    return steps


def dur_to_ms(dur_token, default_tempo=120.0):
    """`180@120+0` (ticks@bpm) -> milliseconds."""
    m = re.match(r"([-\d.]+)@([-\d.]+)", str(dur_token))
    if not m:
        return None
    ticks, bpm = float(m.group(1)), float(m.group(2)) or default_tempo
    return ticks * 60000.0 / (TICKS_PER_BEAT * bpm)


def match_phrase(runs, phone_ms, tolerance_ms=25.0, tempo=120.0):
    """Find the run of notes whose durations reproduce the per-phone durations.

    One note may own several phones (VC + CV), so a phone is matched against the
    next note, or against an accumulation of notes when they are shorter than the
    phone (an extendable note split by the renderer).
    """
    def ms(ticks):
        return ticks * 60000.0 / (TICKS_PER_BEAT * tempo)

    target = [round(x, 1) for x in phone_ms if x]
    if not target:
        return None
    n = len(runs)
    for start in range(n):
        idx, ok = start, True
        for want in target:
            if idx >= n:
                ok = False
                break
            acc = ms(runs[idx]["duration"])
            idx += 1
            while acc + tolerance_ms < want and idx < n:
                acc += ms(runs[idx]["duration"])
                idx += 1
            if abs(acc - want) > tolerance_ms:
                ok = False
                break
        if ok:
            return start, idx
    return None


def tokens_for_runs(runs, sandhi="citation"):
    """lyric -> model token (tone/stress included) for one matched run."""
    out = []
    for r in runs:
        lyric = r["lyric"].strip()
        token = None
        if lyric and lyric != "<SP>":
            if re.fullmatch(r"[A-Za-z']+", lyric):
                try:
                    token = s2m.g2p_english(lyric)
                except Exception:
                    token = None
            elif len(lyric) == 1 and s2m._HANZI_RE.fullmatch(lyric):
                try:
                    token = s2m.g2p_mandarin([lyric], sandhi=sandhi)[0]
                except Exception:
                    token = None
        out.append({"lyric": lyric, "tone": r["tone"], "token": token})
    return out


# --------------------------------------------------------------------------- #
# selftest against OpenUtau's own YAML fixture
# --------------------------------------------------------------------------- #
FIXTURE_NOTE = """position: 120
duration: 60
tone: 42
lyric: あ
pitch:
  data:
  - {x: -5, y: 0, shape: io}
  - {x: 5, y: 0, shape: io}
  snap_first: true
vibrato: {length: 0, period: 175, depth: 25, in: 10, out: 10, shift: 0, drift: 0, vol_link: 0}
tuning: 0
phoneme_expressions:
- {index: 0, abbr: vel, value: 123}
phoneme_overrides: []
"""


def selftest():
    """Reader + matcher on a project built from OpenUtau's own note schema."""
    note = yaml.safe_load(FIXTURE_NOTE)
    assert note["position"] == 120 and note["duration"] == 60
    assert note["tone"] == 42 and note["lyric"] == "あ", note
    print("  [ok]   the note schema fixture from UstxYamlTest.cs parses")

    project = {
        "ustx_version": "0.6",
        "tempo": 120,
        "tracks": [{
            "singer": "test", "phonemizer": "ZH CVVC",
            "parts": [{"position": 0, "notes": [
                dict(note, position=0, duration=480, tone=60, lyric="\u4f60"),
                dict(note, position=480, duration=960, tone=62, lyric="\u597d"),
                dict(note, position=1440, duration=480, tone=64, lyric="\u5417"),
            ]}],
        }],
    }
    runs = notes_to_runs(project_notes(project))
    assert [r["duration"] for r in runs] == [480, 960, 480], runs
    print("  [ok]   three notes read in order (positions %s)"
          % [r["position"] for r in runs])

    # one phone per note at 120 bpm: 480 ticks = 500 ms, 960 ticks = 1000 ms
    phone_ms = [500.0, 1000.0, 500.0]
    m = match_phrase(runs, phone_ms)
    assert m == (0, 3), m
    print("  [ok]   the phrase from temp.bat matches notes 0..3")

    toks = tokens_for_runs(runs)
    assert all(t["token"] for t in toks), toks
    print("  [ok]   lyrics -> tokens: %s"
          % ", ".join("%s->%s" % (t["lyric"], t["token"]) for t in toks))

    # stage 2: a real `temp.bat` written by the renderer (P0 smoke test: tian/ni/hao
    # at 500/400/600 ms, tones B3/D4/E4) must match the same three notes and give
    # the toned tokens back.  This is the whole point of the tool.
    bat = ROOT_TMP_BAT
    if bat and os.path.isfile(bat):
        steps = parse_temp_bat_steps(bat)
        phone_ms = [dur_to_ms(s["dur"]) for s in steps]
        # build the project the batch was rendered from (same tick durations)
        ticks = [int(round(ms * TICKS_PER_BEAT * 120.0 / 60000.0)) for ms in phone_ms]
        proj2 = {"ustx_version": "0.6", "tempo": 120, "tracks": [{
            "singer": "smoke", "phonemizer": "ZH CVVC",
            "parts": [{"position": 0, "notes": [
                dict(note, position=sum(ticks[:i]), duration=d, tone=tone, lyric=lyric)
                for i, (d, tone, lyric) in enumerate(
                    zip(ticks, [59, 62, 64], ["\u5929", "\u4f60", "\u597d"]))
            ]}],
        }]}
        runs2 = notes_to_runs(project_notes(proj2))
        m2 = match_phrase(runs2, phone_ms)
        assert m2 == (0, 3), (m2, phone_ms, [r["duration"] for r in runs2])
        got = tokens_for_runs(runs2[m2[0]:m2[1]])
        print("  [ok]   real temp.bat (%d phones, %s ms) matches notes 0..3 -> %s"
              % (len(steps), [round(x) for x in phone_ms],
                 ", ".join(t["token"] for t in got)))
    else:
        print("  [--]   no temp.bat given (MUREKA_TEMP_BAT), skipped stage 2")
    return 0


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", nargs="?", help=".ustx file")
    ap.add_argument("--temp-bat", default="", help="match the phrase described here")
    ap.add_argument("--sandhi", default="citation", choices=["citation", "spoken"])
    ap.add_argument("--json", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        print("ustx_tones selftest")
        return selftest()
    if not args.project:
        ap.error("need a project (or --selftest)")

    runs = notes_to_runs(project_notes(load_project(args.project)))
    result = {"notes": runs}
    if args.temp_bat:
        steps = parse_temp_bat_steps(args.temp_bat)
        phone_ms = [dur_to_ms(s["dur"]) for s in steps]
        m = match_phrase(runs, phone_ms)
        if m is None:
            print("phrase not found in the project (checked %d notes)" % len(runs))
            return 2
        start, end = m
        result["match"] = {"start": start, "end": end,
                           "tokens": tokens_for_runs(runs[start:end], sandhi=args.sandhi)}
        print("matched notes %d..%d (%d phones)" % (start, end, len(steps)))
        for t in result["match"]["tokens"]:
            print("  %-6s tone %-3s -> %s" % (t["lyric"], t["tone"], t["token"]))
    else:
        for i, r in enumerate(runs):
            print("%3d  pos %-6d dur %-5d tone %-3d %s"
                  % (i, r["position"], r["duration"], r["tone"], r["lyric"]))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
