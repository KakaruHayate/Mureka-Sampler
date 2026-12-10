# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Minimal GGUF v3 writer (F16/F32/Q8_0), no external dependencies.

Used by tools/export_svs.py and tools/svsw_to_gguf.py. GGUF layout:

    u32 magic "GGUF" | u32 version | u64 n_tensors | u64 n_kv
    n_kv  x [ string key | u32 type | value ]          value = u32, u64, float,
                                                       string, or array
    n_tensors x [ string name | u32 n_dims | u64 dims[n_dims]
                  | u32 ggml_type | u64 offset ]
    pad to `general.alignment` | tensor data at those offsets

Strings are u64 length + bytes; arrays are u32 elem_type, u64 count, values.
Dims are in ggml ne order (ne[0] first, i.e. the fastest-varying axis).
"""
import struct

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3

# gguf metadata value types
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

# ggml tensor types
GGML_F32, GGML_F16, GGML_Q8_0 = 0, 1, 8


def _s(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def _val(vtype, v) -> bytes:
    if vtype == T_STRING:
        return _s(v.encode() if isinstance(v, str) else v)
    if vtype == T_UINT32:
        return struct.pack("<I", v)
    if vtype == T_INT32:
        return struct.pack("<i", v)
    if vtype == T_UINT64:
        return struct.pack("<Q", v)
    if vtype == T_INT64:
        return struct.pack("<q", v)
    if vtype == T_FLOAT32:
        return struct.pack("<f", v)
    if vtype == T_BOOL:
        return struct.pack("<?", v)
    if vtype == T_ARRAY:
        etype, items = v
        out = struct.pack("<IQ", etype, len(items))
        for it in items:
            out += _val(etype, it)
        return out
    raise ValueError("unsupported gguf value type %d" % vtype)


def write_gguf(path, kvs, tensors, alignment=32):
    """kvs: list of (key, type, value). tensors: list of (name, ggml_type, dims, data)."""
    header = bytearray()
    header += struct.pack("<I", GGUF_MAGIC)
    header += struct.pack("<I", GGUF_VERSION)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", len(kvs))
    for key, vtype, val in kvs:
        header += _s(key.encode())
        header += struct.pack("<I", vtype)
        header += _val(vtype, val)

    infos = bytearray()
    blobs = []
    off = 0
    for name, ttype, dims, data in tensors:
        infos += _s(name.encode())
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", ttype)
        infos += struct.pack("<Q", off)
        pad = (-len(data)) % alignment
        blobs.append(data + b"\x00" * pad)
        off += len(data) + pad

    body = bytes(header) + bytes(infos)
    body += b"\x00" * ((-len(body)) % alignment)
    with open(path, "wb") as f:
        f.write(body)
        for b in blobs:
            f.write(b)
    return len(body), off


# ---- SVSW -> GGUF -------------------------------------------------------
def svsw_to_gguf(bin_in, gguf_out, dtype_map=None):
    """Convert one of our SVSW containers to GGUF, keeping tensor names/shapes."""
    import repack_svsw as R

    version, cfg, entries, data = R.read_container(bin_in)
    tmap = dtype_map or {0: GGML_F32, 1: GGML_F16, 2: GGML_Q8_0}
    kvs = [
        ("general.architecture", T_STRING, "svs"),
        ("general.name", T_STRING, "soulx-singer-svs"),
        ("general.file_type", T_UINT32, 1),          # 1 = mostly F16
        ("general.alignment", T_UINT32, 32),
    ]
    for k, v in cfg.items():
        if isinstance(v, bool):
            kvs.append(("svs." + k, T_BOOL, v))
        elif isinstance(v, int):
            kvs.append(("svs." + k, T_INT32, v))
        elif isinstance(v, float):
            kvs.append(("svs." + k, T_FLOAT32, v))
        else:
            kvs.append(("svs." + k, T_STRING, str(v)))

    tensors = []
    for e in entries:
        blob = data[e["offset"]:e["offset"] + e["nbytes"]]
        tensors.append((e["name"], tmap[e["dtype"]], list(e["dims"]), blob))
    hb, db = write_gguf(gguf_out, kvs, tensors)
    print("[gguf] %s -> %s" % (bin_in, gguf_out))
    print("[gguf] tensors=%d header=%d data=%d total=%d"
          % (len(tensors), hb, db, hb + db))
    return gguf_out
