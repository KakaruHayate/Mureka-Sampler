# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""List / repack the SVSW model container.

Container layout (see tools/export_svs.py):
    "SVSW" | u32 version | u32 n_entries | u32 len(cfg) + pad8(cfg)
    per entry: u32 len(name) + pad8(name) | u32 ndim | u32 dtype
               ndim x i64 dims (ggml ne order) | u64 offset | u64 nbytes
    data section: each blob pad8'd, offsets relative to the data section

Usage:
    python tools/repack_svsw.py --list  models/svs-f16.bin
    python tools/repack_svsw.py --gate-up models/svs-f16.bin models/svs-f16.bin
"""
import argparse
import json
import struct
import sys

F32, F16, Q8 = 0, 1, 2
BLOCK = {F32: 1, F16: 1, Q8: 32}
TSIZE = {F32: 4, F16: 2, Q8: 34 / 32}


def pad8(b: bytes) -> bytes:
    return b + b"\x00" * ((8 - len(b) % 8) % 8)


def read_container(path):
    raw = open(path, "rb").read()
    if raw[:4] != b"SVSW":
        raise SystemExit("bad magic")
    p = 4
    version, n = struct.unpack_from("<II", raw, p)
    p += 8
    (lcfg,) = struct.unpack_from("<I", raw, p)
    p += 4
    cfg = json.loads(raw[p:p + lcfg].decode())
    p += (lcfg + 7) // 8 * 8

    entries = []
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", raw, p)
        p += 4
        name = raw[p:p + ln].decode()
        p += (ln + 7) // 8 * 8
        ndim, dtype = struct.unpack_from("<II", raw, p)
        p += 8
        dims = list(struct.unpack_from("<" + "q" * ndim, raw, p))
        p += 8 * ndim
        offset, nbytes = struct.unpack_from("<QQ", raw, p)
        p += 16
        entries.append({"name": name, "ndim": ndim, "dtype": dtype,
                        "dims": dims, "offset": offset, "nbytes": nbytes})
    return version, cfg, entries, raw[p:]


def write_container(path, version, cfg, entries, data):
    header = bytearray()
    header += b"SVSW"
    header += struct.pack("<II", version, len(entries))
    cb = json.dumps(cfg).encode()
    header += struct.pack("<I", len(cb))
    header += pad8(cb)
    for e in entries:
        nb = e["name"].encode()
        header += struct.pack("<I", len(nb))
        header += pad8(nb)
        header += struct.pack("<II", e["ndim"], e["dtype"])
        for d in e["dims"]:
            header += struct.pack("<q", d)
        header += struct.pack("<QQ", e["offset"], e["nbytes"])
    with open(path, "wb") as f:
        f.write(header)
        f.write(data)
    return len(header), len(data)


def merge_gate_up(path_in, path_out):
    version, cfg, entries, data = read_container(path_in)
    names = {e["name"] for e in entries}

    layers = sorted({int(e["name"].split(".")[2])
                     for e in entries
                     if e["name"].startswith("dit.layers.") and
                     e["name"].endswith("mlp.gate_proj.weight")})
    if not layers:
        raise SystemExit("no dit.layers.*.mlp.gate_proj.weight entries found")

    out_entries = []
    blobs = []
    off = 0
    done = set()
    merged = 0

    for e in entries:
        nm = e["name"]
        if nm.endswith("mlp.gate_proj.weight"):
            li = int(nm.split(".")[2])
            up_name = nm.replace("gate_proj", "up_proj")
            if up_name not in names:
                raise SystemExit("missing " + up_name)
            up = next(x for x in entries if x["name"] == up_name)
            if up["dtype"] != e["dtype"]:
                raise SystemExit("dtype mismatch for layer %d" % li)
            ne0, ne1 = e["dims"][0], e["dims"][1]
            if up["dims"][0] != ne0 or up["dims"][1] != ne1:
                raise SystemExit("shape mismatch for layer %d" % li)

            # Linear weights are stored as {ne0 = in, ne1 = out}, and ggml's
            # mul_mat(weight {in, out}, x {in, n}) yields {out, n}. Merging the
            # two output dims therefore means ne1 doubles and the data is a
            # plain block concat: element (i, j) sits at i + ne0*j, so j in
            # [0, out) is the gate block and j in [out, 2*out) the up block.
            # ggml_swiglu then splits the {2*out, n} result along ne0 into
            # gate|up exactly as the GLU kernel expects.
            g = data[e["offset"]:e["offset"] + e["nbytes"]]
            u = data[up["offset"]:up["offset"] + up["nbytes"]]
            buf = g + u

            new = {
                "name": nm.replace("gate_proj", "gate_up_proj"),
                "ndim": e["ndim"],
                "dtype": e["dtype"],
                "dims": [ne0, 2 * ne1] + list(e["dims"][2:]),
                "offset": off,
                "nbytes": len(buf),
            }
            out_entries.append(new)
            blobs.append(pad8(bytes(buf)))
            off += len(pad8(bytes(buf)))
            done.add(up_name)
            merged += 1
            continue
        if nm.endswith("mlp.up_proj.weight"):
            continue                      # folded into gate_up_proj
        out_entries.append({**e, "offset": off})
        b = data[e["offset"]:e["offset"] + e["nbytes"]]
        blobs.append(pad8(b))
        off += len(pad8(b))

    hb, db = write_container(path_out, version, cfg, out_entries, b"".join(blobs))
    print("[repack] %s -> %s" % (path_in, path_out))
    print("[repack] merged %d gate/up pairs, tensors %d -> %d"
          % (merged, len(entries), len(out_entries)))
    print("[repack] header=%d data=%d total=%d" % (hb, db, hb + db))


def merge_qkv(path_in, path_out):
    """q_proj + k_proj + v_proj -> one qkv_proj {kHidden, 3*kHidden}."""
    version, cfg, entries, data = read_container(path_in)
    names = {e["name"] for e in entries}

    pairs = [e["name"] for e in entries if e["name"].endswith("self_attn.q_proj.weight")]
    if not pairs:
        raise SystemExit("no self_attn.q_proj.weight entries found")

    out_entries, blobs = [], []
    off = 0
    merged = 0
    for e in entries:
        nm = e["name"]
        if nm.endswith("self_attn.q_proj.weight"):
            base = nm[: -len("q_proj.weight")]
            parts = []
            for tag in ("q_proj.weight", "k_proj.weight", "v_proj.weight"):
                full = base + tag
                if full not in names:
                    raise SystemExit("missing " + full)
                parts.append(next(x for x in entries if x["name"] == full))
            if any(pp["dtype"] != e["dtype"] for pp in parts):
                raise SystemExit("dtype mismatch in " + base)
            if any(pp["dims"][0] != e["dims"][0] for pp in parts):
                raise SystemExit("kHidden mismatch in " + base)
            buf = b"".join(data[pp["offset"]:pp["offset"] + pp["nbytes"]] for pp in parts)
            out_entries.append({
                "name": base + "qkv_proj.weight",
                "ndim": e["ndim"],
                "dtype": e["dtype"],
                "dims": [e["dims"][0], sum(pp["dims"][1] for pp in parts)],
                "offset": off,
                "nbytes": len(buf),
            })
            blobs.append(pad8(buf))
            off += len(pad8(buf))
            merged += 1
            continue
        if nm.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight")):
            continue
        out_entries.append({**e, "offset": off})
        b = data[e["offset"]:e["offset"] + e["nbytes"]]
        blobs.append(pad8(b))
        off += len(pad8(b))

    hb, db = write_container(path_out, version, cfg, out_entries, b"".join(blobs))
    print("[repack] %s -> %s" % (path_in, path_out))
    print("[repack] fused %d q/k/v triples, tensors %d -> %d"
          % (merged, len(entries), len(out_entries)))
    print("[repack] header=%d data=%d total=%d" % (hb, db, hb + db))


def upcast_tensors(path_in, path_out, names):
    """Rewrite matching F16 tensors as F32 (same element order, nbytes doubles)."""
    import numpy as np

    version, cfg, entries, data = read_container(path_in)
    out_entries, blobs = [], []
    off = 0
    done = 0
    for e in entries:
        blob = data[e["offset"]:e["offset"] + e["nbytes"]]
        if e["name"] in names and e["dtype"] == 1:
            blob = np.frombuffer(blob, dtype=np.float16).astype(np.float32).tobytes()
            e = {**e, "dtype": 0, "nbytes": len(blob)}
            done += 1
        elif e["name"] in names:
            print("[repack] %s is not F16, left as-is" % e["name"])
        out_entries.append({**e, "offset": off})
        pb = pad8(blob)
        blobs.append(pb)
        off += len(pb)

    hb, db = write_container(path_out, version, cfg, out_entries, b"".join(blobs))
    print("[repack] %s -> %s" % (path_in, path_out))
    print("[repack] upcast %d tensor(s), tensors=%d" % (done, len(out_entries)))
    print("[repack] header=%d data=%d total=%d" % (hb, db, hb + db))


def replace_tensors(path_in, src_path, path_out, names):
    """Copy tensor payload(s) NAME from src_path into path_in (dtype may change)."""
    version, cfg, entries, data = read_container(path_in)
    _sv, _sc, sentries, sdata = read_container(src_path)
    smap = {e["name"]: e for e in sentries}

    out_entries, blobs = [], []
    off = 0
    done = 0
    for e in entries:
        if e["name"] in names:
            se = smap.get(e["name"])
            if se is None:
                raise SystemExit("missing %s in %s" % (e["name"], src_path))
            if list(se["dims"]) != list(e["dims"]):
                raise SystemExit("shape mismatch for " + e["name"])
            blob = sdata[se["offset"]:se["offset"] + se["nbytes"]]
            e = {**e, "dtype": se["dtype"], "nbytes": len(blob)}
            done += 1
        else:
            blob = data[e["offset"]:e["offset"] + e["nbytes"]]
        out_entries.append({**e, "offset": off})
        pb = pad8(blob)
        blobs.append(pb)
        off += len(pb)

    hb, db = write_container(path_out, version, cfg, out_entries, b"".join(blobs))
    print("[repack] %s + %s -> %s" % (path_in, src_path, path_out))
    print("[repack] replaced %d tensor(s), tensors=%d" % (done, len(out_entries)))
    print("[repack] header=%d data=%d total=%d" % (hb, db, hb + db))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--gate-up", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--fuse-qkv", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--upcast", nargs=3, metavar=("NAME", "IN", "OUT"),
                    help="rewrite tensor NAME from F16 to F32")
    ap.add_argument("--replace", nargs=4, metavar=("NAME", "SRC", "IN", "OUT"),
                    help="take tensor NAME's payload from container SRC")
    ap.add_argument("--match", default="dit.layers.0.mlp")
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args()
    if a.list:
        path = a.paths[0] if a.paths else (a.gate_up and a.gate_up[0])
        version, cfg, entries, data = read_container(path)
        print("version=%d tensors=%d cfg_keys=%s" % (version, len(entries), sorted(cfg)))
        for e in entries:
            if a.match and a.match in e["name"]:
                print("  %-44s ndim=%d dtype=%d dims=%s nbytes=%d"
                      % (e["name"], e["ndim"], e["dtype"], e["dims"], e["nbytes"]))
        if not a.match:
            for e in entries[:10]:
                print("  %-44s dims=%s dtype=%d" % (e["name"], e["dims"], e["dtype"]))
        return 0
    if a.gate_up:
        merge_gate_up(a.gate_up[0], a.gate_up[1])
        return 0
    if a.fuse_qkv:
        merge_qkv(a.fuse_qkv[0], a.fuse_qkv[1])
        return 0
    if a.upcast:
        upcast_tensors(a.upcast[1], a.upcast[2], {a.upcast[0]})
        return 0
    if a.replace:
        replace_tensors(a.replace[2], a.replace[1], a.replace[3], {a.replace[0]})
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
