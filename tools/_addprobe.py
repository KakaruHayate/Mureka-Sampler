#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Add matmul tile/split_k probe overrides to the ggml submodule, as a clean patch.

The submodule is already dirty with the rope patch, and that patch touches the same
file, so `git diff` inside the submodule would mix the two. Instead the pre-edit file is
snapshotted and the incremental patch is produced with difflib, giving a patch that
applies on top of the rope patch state.

The overrides are debug knobs: behaviour is unchanged unless the env vars are set.
"""
import difflib
import io
import os
import shutil

GGML = "third_party/ggml"
TARGET = os.path.join(GGML, "src/ggml-vulkan/ggml-vulkan.cpp")
BACKUP = "build/ggml-vulkan.preprobe.cpp"
PATCH = "patches/0002-matmul-tile-probe.patch"

ANCHOR_PIPELINE = """    const bool mm_s = is_q8_1 ? ctx->device->mul_mat_s_int[src0_type] : ctx->device->mul_mat_s[src0_type];
"""
OVERRIDE_PIPELINE = """    const bool mm_s = is_q8_1 ? ctx->device->mul_mat_s_int[src0_type] : ctx->device->mul_mat_s[src0_type];

    // Mureka-Sampler probe: force the tile-size class. Used to measure whether the
    // heuristic below picks the best variant for a given shape; unset = no change.
    {
        static const char * force_size = getenv("GGML_VK_FORCE_MATMUL_SIZE");
        if (force_size != nullptr && !is_q8_1) {
            const char want = force_size[0];
            if (want == 'l' && mm_l) { return aligned ? mmp->a_l : mmp->l; }
            if (want == 'm' && mm_m) { return aligned ? mmp->a_m : mmp->m; }
            if (want == 's' && mm_s) { return aligned ? mmp->a_s : mmp->s; }
        }
    }
"""

ANCHOR_SPLIT = """    if (disable_split_k) {
        return 1;
    }
"""
OVERRIDE_SPLIT = """    if (disable_split_k) {
        return 1;
    }

    // Mureka-Sampler probe: force split_k. See GGML_VK_FORCE_MATMUL_SIZE above.
    {
        static const char * force_split_k = getenv("GGML_VK_FORCE_SPLIT_K");
        if (force_split_k != nullptr) {
            return (uint32_t) atoi(force_split_k);
        }
    }
"""


def main():
    src = io.open(TARGET, encoding="utf-8").read()
    if "GGML_VK_FORCE_MATMUL_SIZE" in src:
        print("probe already present; regenerating patch only")
        return 0
    os.makedirs("build", exist_ok=True)
    shutil.copyfile(TARGET, BACKUP)
    before = src.split("\n")

    assert ANCHOR_SPLIT in src, "split_k anchor not found"
    src = src.replace(ANCHOR_SPLIT, OVERRIDE_SPLIT, 1)
    assert ANCHOR_PIPELINE in src, "pipeline anchor not found"
    src = src.replace(ANCHOR_PIPELINE, OVERRIDE_PIPELINE, 1)

    after = src.split("\n")
    io.open(TARGET, "w", encoding="utf-8", newline="").write(src)

    rel = "src/ggml-vulkan/ggml-vulkan.cpp"
    diff = list(difflib.unified_diff(
        before, after,
        fromfile="a/" + rel, tofile="b/" + rel, lineterm="", n=3))
    os.makedirs("patches", exist_ok=True)
    with io.open(PATCH, "w", encoding="utf-8", newline="") as f:
        f.write("Subject: [PATCH] vulkan: add matmul tile / split_k probe overrides\n\n")
        f.write("Debug knobs used to measure whether the matmul pipeline heuristic picks\n")
        f.write("the best variant for a given shape. Behaviour is unchanged when unset.\n\n")
        f.write("  GGML_VK_FORCE_MATMUL_SIZE=l|m|s   force the tile-size class\n")
        f.write("  GGML_VK_FORCE_SPLIT_K=<n>         force the k-split factor\n\n")
        f.write("diff --git a/%s b/%s\n" % (rel, rel))
        f.write("\n".join(diff))
        f.write("\n")
    print("inserted probe, wrote", PATCH)


if __name__ == "__main__":
    raise SystemExit(main())
