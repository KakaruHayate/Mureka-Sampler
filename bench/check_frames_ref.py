# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Ask the reference itself for the mel2note length of each metadata file.

Guessing from the sum arithmetic is not enough: ref2's reference conditioning has 2869
rows (321 prompt + 2548 target) while music.json arithmetic gives 2547. So run the
reference DataProcessor on the exact files and print what it produces.
"""
import json
import os
import sys

import torch

# The SoulX-Singer checkout is external: it holds the weights and the example assets
# this repository does not redistribute. Point SOULX_SINGER_DIR at it.
REPO = os.environ.get("SOULX_SINGER_DIR", "")
if not REPO:
    raise SystemExit("set SOULX_SINGER_DIR to a SoulX-Singer checkout")
sys.path.insert(0, REPO)
from soulxsinger.utils.data_processor import DataProcessor  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

dp = DataProcessor(hop_size=480, sample_rate=24000,
                   phoneset_path=os.path.join(REPO, "soulxsinger", "utils", "phoneme", "phone_set.json"),
                   device="cpu")

files = [
    os.path.join(REPO, "example", "audio", "zh_prompt.json"),
    os.path.join(REPO, "example", "audio", "music.json"),
    os.path.join(REPO, "example", "audio", "zh_target.json"),
    os.path.join(ROOT, "build", "ref2", "prompt_meta.json"),
    os.path.join(ROOT, "build", "ref2", "target_meta.json"),
    os.path.join(ROOT, "build", "eq", "target_meta.json"),
]

print("%-58s %6s %6s %8s  %s" % ("file", "json", "torch", "f0_len", "duration_sum"))
for f in files:
    if not os.path.exists(f):
        continue
    d = json.load(open(f, encoding="utf-8"))
    seg = d[0] if isinstance(d, list) else d
    import copy
    mel2n = dp.process(copy.deepcopy(seg), None)["mel2note"]
    dur = [float(x) for x in seg["duration"].split()]
    naive = 0.0
    for x in dur:
        naive += x
    f0 = seg.get("f0", "")
    f0len = len(f0.split()) if f0 else 0
    print("%-58s %6d %6d %8d  %.17g"
          % (os.path.basename(f), int(naive * 24000 / 480), mel2n.shape[1], f0len, naive))
