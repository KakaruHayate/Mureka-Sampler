#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Build an equal-length test case: target truncated to the prompt's frame count.

House rule for this project: the baseline case has
    prompt_frames == target_frames
so the reference/gen comparison is length-symmetric.

Frame count is derived exactly as the runtime does (conditioning.cpp):
    frames = int(sum(note_duration) * sr / hop)
with sr = 24000, hop = 480, i.e. frames = int(sum * 50).

Everything that is per-note (duration, phoneme, note_pitch, note_type) must be
truncated together, and f0 is per-frame. The last kept note's duration is
adjusted so the total lands exactly on the requested frame count.

Usage:
  python make_equal_length_case.py \
      --prompt build/ref2/prompt_meta.json \
      --target build/ref2/target_meta.json \
      --out    build/eq/target_meta.json
"""
import argparse
import json

SR, HOP = 24000, 480


def frames_of(durations):
    return int(sum(durations) * SR / HOP)


def truncate_segment(seg, want_frames, eps=0.01):
    dur = [float(x) for x in seg["duration"].split()]
    ph = seg["phoneme"].split()
    pitch = seg["note_pitch"].split()
    ntype = seg["note_type"].split()
    f0 = seg["f0"].split()
    assert len(dur) == len(ph) == len(pitch) == len(ntype), "per-note arrays disagree"

    limit = want_frames * HOP / SR          # seconds
    keep = 0
    acc = 0.0
    while keep < len(dur) and acc + dur[keep] <= limit + 1e-9:
        acc += dur[keep]
        keep += 1
    if keep == 0:
        raise SystemExit("target note 0 is longer than the requested length")
    # Absorb the remainder into the last kept note so we hit want_frames exactly.
    rest = limit - acc
    if rest > 1e-9 and keep < len(dur):
        dur[keep - 1] += rest
    dur = dur[:keep]
    # durations are stored with 2 decimals; re-round and let the caller verify
    dur = [round(d, 2) for d in dur]

    seg = dict(seg)
    seg["duration"] = " ".join(f"{d:g}" for d in dur)
    seg["phoneme"] = " ".join(ph[:keep])
    seg["note_pitch"] = " ".join(pitch[:keep])
    seg["note_type"] = " ".join(ntype[:keep])
    # keep the original f0/frames relationship (source files carry 2 extra)
    n_f0 = want_frames + 2
    seg["f0"] = " ".join(f0[:n_f0])
    # `text` is not consumed by the runtime; trim it proportionally to stay tidy
    txt = seg.get("text", "").split()
    if txt:
        seg["text"] = " ".join(txt[: max(keep, 1)])
    return seg, frames_of(dur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=0, help="override; default = prompt frames")
    args = ap.parse_args()

    prompt = json.load(open(args.prompt, encoding="utf-8"))
    target = json.load(open(args.target, encoding="utf-8"))

    want = args.frames
    if want == 0:
        want = sum(frames_of([float(x) for x in s["duration"].split()]) for s in prompt)
    print(f"[eq] requested frames = {want}")

    out = []
    for seg in target:
        out.append(truncate_segment(seg, want)[0])

    got = sum(frames_of([float(x) for x in s["duration"].split()]) for s in out)
    print(f"[eq] produced frames  = {got}")
    if got != want:
        raise SystemExit(f"[eq] frame count mismatch ({got} != {want}); adjust the truncation")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"[eq] wrote {args.out}")


if __name__ == "__main__":
    main()
