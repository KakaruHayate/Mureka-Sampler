#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Notes + Japanese lyrics -> SoulX-Singer metadata (Japanese approximation).

The official `preprocess.utils.convert_metadata` runs `g2p_transform`, which
knows only Mandarin/Cantonese/English: Japanese characters fall through to
`<SP>`.  This module keeps the official layout (duration / text / phoneme /
note_pitch / note_type / f0) but spells each note with `tools/jp_g2p.py`.

Notes come from the ROSVOT transcriber (one pitched segment per note) and carry
one Japanese mora each.  Two Japanese-specific clean-ups happen here:

  * a stray small kana (ゃゅょ…) is folded into the previous mora, so that
    「き」+「ゃ」 becomes one `きゃ` note instead of an unpronounceable one;
  * っ keeps its own note but is spelled with the *following* mora's consonant
    (a geminate closure), so the timeline is never shortened.

Every note keeps its own duration, so `sum(duration)` equals the note timeline
and the f0 grid stays frame-aligned (the runtime truncates to `frames*480`).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import jp_g2p  # noqa: E402

SR = 24000
HOP = 480
FPS = SR / HOP

SMALL_KANA = set("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ")


def notes_to_meta(notes, f0=None, index="jp_song", language="English",
                  max_frames=None):
    """Build one official-format segment from notes.

    notes: list of dicts with
        text     -- display text (mora or word, '' for rests)
        mora     -- mora used for phones ('' for rests)
        pitch    -- MIDI note number (0 for rests)
        dur      -- seconds
        type     -- 1 rest, 2 normal, 3 continuation
    """
    # ---- pass 1: fold small kana into the previous mora (keep every duration)
    units = []
    for n in notes:
        mora = (n.get("mora") or "").strip()
        if n.get("type", 2) == 1 or not mora:
            units.append(dict(text=n.get("text") or "", mora="", pitch=0,
                              dur=float(n["dur"]), type=1))
            continue
        if mora in SMALL_KANA and units and units[-1]["mora"]:
            units[-1]["mora"] += jp_g2p.to_hiragana(mora)
            units[-1]["dur"] += float(n["dur"])
            units[-1]["type"] = min(int(n.get("type", 2)), 2)
            continue
        units.append(dict(text=n.get("text") or mora, mora=mora,
                          pitch=int(n["pitch"]), dur=float(n["dur"]),
                          type=int(n.get("type", 2))))

    # ---- pass 2: tokens
    tokens, prev_phones = [], None
    for i, u in enumerate(units):
        mora = u["mora"]
        if not mora:
            tokens.append("<SP>")
            prev_phones = None
            continue
        if mora == "っ":
            # geminate: take the next sung mora's first consonant
            nxt = next((units[j]["mora"] for j in range(i + 1, len(units))
                        if units[j]["mora"]), None)
            ps = jp_g2p.mora_to_phones("っ", prev_phones, nxt)
            tokens.append(("en_" + "-".join(ps)) if ps else "<SP>")
            continue
        nxt = next((units[j]["mora"] for j in range(i + 1, len(units))
                    if units[j]["mora"] and units[j]["mora"] != "っ"), None)
        ps = jp_g2p.mora_to_phones(mora, prev_phones, nxt)
        tokens.append(("en_" + "-".join(ps)) if ps else "<SP>")
        if ps:
            prev_phones = ps

    texts, pitches, types, durs = [], [], [], []
    for u in units:
        texts.append(u["text"] if u["mora"] else "<SP>")
        pitches.append(0 if not u["mora"] else int(u["pitch"]))
        types.append(1 if not u["mora"] else (3 if u["type"] == 3 else 2))
        durs.append(float(u["dur"]))

    total = 0.0
    for d in durs:
        total += d
    frames = int(total * SR / HOP)
    if max_frames is not None:
        frames = min(frames, max_frames)

    meta = {
        "index": index,
        "language": language,
        "time": [0, int(round(total * 1000.0))],
        "duration": " ".join(repr(float(d)) for d in durs),
        "text": " ".join(texts),
        "phoneme": " ".join(tokens),
        "note_pitch": " ".join(str(p) for p in pitches),
        "note_type": " ".join(str(t) for t in types),
    }
    if f0 is not None and len(f0) > 0:
        ff = [float(x) for x in f0][:frames]
        if len(ff) < frames:
            ff = ff + [ff[-1] if ff else 0.0] * (frames - len(ff))
        meta["f0"] = " ".join("%.1f" % x for x in ff)
    return meta


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--notes", required=True, help="json list of note dicts")
    ap.add_argument("--f0", default="", help="npy of 50 fps f0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default="jp_song")
    args = ap.parse_args(argv)
    notes = json.load(open(args.notes, encoding="utf-8"))
    f0 = None
    if args.f0:
        import numpy as np
        f0 = np.load(args.f0)
    meta = notes_to_meta(notes, f0=f0, index=args.index)
    json.dump([meta], open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote %s: %d notes, %d frames" % (
        args.out, len(meta["phoneme"].split()), len(meta.get("f0", "").split())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
