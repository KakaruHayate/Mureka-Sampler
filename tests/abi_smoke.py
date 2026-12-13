# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Load the built C ABI shared library and verify its surface.

This is the check that a *replacement implementation* would also have to pass: it only
uses include/svs_capi.h's six symbols and asserts the manifest shape, without any model.
Kept as a file rather than an inline heredoc so CI shells (pwsh) and local runs behave
identically.

  python tests/abi_smoke.py --lib build/ci/svs_capi.dll
  python tests/abi_smoke.py --lib build/svs/libsvs_capi.so
"""
import argparse
import ctypes
import json
import os
import sys


def find_default_lib():
    for cand in ("build/ci", "build/svs"):
        for name in ("svs_capi.dll", "libsvs_capi.so", "libsvs_capi.dylib"):
            p = os.path.join(cand, name)
            if os.path.exists(p):
                return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=None)
    a = ap.parse_args()

    lib_path = a.lib or find_default_lib()
    if not lib_path or not os.path.exists(lib_path):
        print("FAIL: shared library not found (looked for svs_capi.dll / libsvs_capi.so)")
        return 1

    # On Windows the library needs the Vulkan loader at load time; make sure the SDK's
    # bin directory is reachable even if the caller did not export it.
    sdk = os.environ.get("VULKAN_SDK")
    if sdk and os.name == "nt":
        os.environ["PATH"] = os.path.join(sdk, "Bin") + os.pathsep + os.environ["PATH"]
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(os.path.join(sdk, "Bin"))
            except OSError:
                pass

    try:
        dll = ctypes.CDLL(os.path.abspath(lib_path))
    except OSError as e:
        print("FAIL: cannot load %s: %s" % (lib_path, e))
        return 1

    ok = True

    def need(cond, what):
        nonlocal ok
        if cond:
            print("  ok    " + what)
        else:
            print("  FAIL  " + what)
            ok = False

    # All six symbols must be exported.
    for sym in ("svs_abi_version", "svs_manifest", "svs_open", "svs_close",
                "svs_synthesize", "svs_free_string"):
        need(hasattr(dll, sym), "exports %s" % sym)

    dll.svs_abi_version.restype = ctypes.c_uint32
    ver = dll.svs_abi_version()
    need(ver == 1, "svs_abi_version() == 1 (got %d)" % ver)

    dll.svs_manifest.restype = ctypes.c_void_p
    dll.svs_free_string.argtypes = [ctypes.c_void_p]
    p = dll.svs_manifest()
    need(bool(p), "svs_manifest() returns a pointer")
    if p:
        raw = ctypes.string_at(p)
        dll.svs_free_string(p)
        try:
            m = json.loads(raw)
        except ValueError as e:
            print("  FAIL  manifest is not JSON: %s" % e)
            return 1
        need(m.get("api") == "svs/v1", "manifest api == svs/v1")
        need(m.get("abi_version") == 1, "manifest carries abi_version")
        caps = m.get("capabilities", {})
        need(caps.get("cache") is True, "manifest advertises cache")
        need(caps.get("noise_in") is True, "manifest advertises noise input")
        print("        caps: " + json.dumps(caps, sort_keys=True))

    # Failure must be reported as JSON, never by crashing or throwing across the ABI.
    dll.svs_open.restype = ctypes.c_void_p
    dll.svs_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    err = ctypes.c_void_p()
    h = dll.svs_open(None, ctypes.byref(err))
    need(not h, "svs_open(NULL) returns NULL")
    need(bool(err.value), "svs_open(NULL) reports an error")
    if err.value:
        e = json.loads(ctypes.string_at(err.value))
        dll.svs_free_string(err)
        need(e.get("ok") is False, "error payload has ok=false")
        need(e.get("error", {}).get("code") == "invalid_request", "error carries a code")

    dll.svs_synthesize.restype = ctypes.c_void_p
    dll.svs_synthesize.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    out = dll.svs_synthesize(None, b'{"api":"svs/v1"}')
    need(bool(out), "svs_synthesize(NULL) still returns JSON")
    if out:
        j = json.loads(ctypes.string_at(out))
        dll.svs_free_string(out)
        need(j.get("ok") is False, "synthesize(NULL) reports failure")

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
