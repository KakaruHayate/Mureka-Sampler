#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Reproduce the CI `build-linux` job locally. From Windows, for example:
#   wsl -d Ubuntu -- bash ./tools/verify_linux_wsl.sh
# (inside WSL, point it at wherever the repository is mounted).
#
# Worth having: development happened on MSVC first, and MSVC accepts several things
# libstdc++ does not (Microsoft-only file APIs, and standard headers pulled in
# transitively). Running this before pushing saves a CI round-trip.
#
# Builds with Vulkan off and out of tree, so it needs no GPU and no SDK. The self-test
# and the C ABI smoke test need no model weights either.
set -o pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
B="${SRC}/build/wsl"
JOBS="${JOBS:-8}"

rm -rf "$B"
mkdir -p "$B"

cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF \
    > "$B/cfg.log" 2>&1 || { echo "CONFIGURE FAILED"; tail -25 "$B/cfg.log"; exit 1; }
echo "configured"

cmake --build "$B" -j "$JOBS" > "$B/build.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "BUILD FAILED"
    grep -n 'error:' "$B/build.log" | head -25
    exit 1
fi
echo "built"

"$B/svs_selftest" > "$B/selftest.log" 2>&1 || { echo "SELFTEST FAILED"; tail -5 "$B/selftest.log"; exit 1; }
tail -2 "$B/selftest.log"

python3 "$SRC/tests/abi_smoke.py" --lib "$B/libsvs_capi.so" > "$B/abi.log" 2>&1 \
    || { echo "ABI SMOKE FAILED"; tail -10 "$B/abi.log"; exit 1; }
tail -1 "$B/abi.log"

"$B/svs_cli" --help > /dev/null 2>&1 || { echo "svs_cli --help failed"; exit 1; }
"$B/svs_serve" --help > /dev/null 2>&1 || { echo "svs_serve --help failed"; exit 1; }
echo "tools answered --help"

( cd "$B" && ctest --output-on-failure > "$B/ctest.log" 2>&1 ) \
    || { echo "CTEST FAILED"; tail -10 "$B/ctest.log"; exit 1; }
tail -2 "$B/ctest.log"

echo "LINUX VERIFY OK"
