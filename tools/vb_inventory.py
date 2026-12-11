#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
# -*- coding: utf-8 -*-
"""音源清单工具（只读）——扫描中文 CVVC UTAU 音源，输出机器可读清单与 SoulX-Singer 音素映射。

用途
====
第二阶段要把 UTAU 音源当成 SoulX-Singer 的「参考音频」。本工具把音源摸清：
  * 各子目录 oto.ini 的每条 alias（wav / offset / 固定 / 右空白 / 先行 / 重叠）；
  * alias 的类型（开头音 / 长音 / 中间音 / VC / VV / 音尾）、音节、声母、韵母、音高 bank；
  * 每个 wav 的真实采样率/声道/时长，以及用自相关实测的录音基频（验证 B3/D#4/G#4 三音阶）；
  * prefix.map 的音符→音高 bank 规则；presamp.ini 的 [VOWEL]/[CONSONANT] 切分表；
  * DEC 式录音表（DEC_CVVCHN_for_UTAUIncision.ini，UTF-16LE）的两音节连接规则；
  * 音源音节 → SoulX-Singer `zh_<pinyin><tone>` token 的映射与覆盖缺口。

本脚本只读音源目录，不修改、不移动、不复制任何音频文件；输出写到 _research/voicebank/。

坐标语义（本音源实测结论，6750 条 100% 满足）
=================================================
oto.ini 行格式：``wav=alias,offset,固定,右空白,先行,重叠``（单位 ms）
  * ``offset``          样本在 wav 内的起点（样本开头，通常在静音/呼吸处）
  * ``固定``(consonant) 原样保留（不参与本工具的取段，UTAU 内部用于拉伸）
  * ``右空白``(cutoff)  本音源全部为负值；实测 ``sample_end = offset + abs(右空白)``
                        （6750/6750 条满足 start<=end<=wav时长；按 UTAU 常规「负数=绝对位置」
                        解释则 0% 成立，故本音源是「负值=从 offset 起算的时长」的编码，
                        疑为多音高合并 wav 时由原 per-pitch oto 平移而来，文档里已注明。）
  * ``先行``(preutterance)  样本开头到「元音起始点」的距离：vowel_onset = offset + 先行
                        （已在 - cv 的 a.wav 上用能量包络验证：offset+先行 = 实际发声起点）
  * ``重叠``(overlap)   与前一个音符的重叠长度

用法
====
    python tools/vb_inventory.py                      # 默认路径 + F0 实测
    python tools/vb_inventory.py --no-f0              # 跳过 F0（更快）
    python tools/vb_inventory.py --vb-root <dir> --phone-set <json> --outdir <dir>

输出（默认写到 _research/voicebank/）：
  * voicebank-inventory.json   完整清单（aliases/wavs/pitch/presamp/dec/连接覆盖）
  * pinyin-soulx-map.json      音节 → SoulX token 映射与覆盖
  * alias-index.csv            人读用的扁平索引（UTF-8 BOM，Excel 可直接开）

本工具只依赖 Python 标准库；numpy 仅用于 F0 实测（缺失时自动降级为不测）。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import wave
from collections import Counter, defaultdict

DEFAULT_VB = r"J:\mureka-sampler\data\voicebanks\东方栀子_Era_CVVCHN -酡颜-"
DEFAULT_PHONE_SET = (
    r"J:\mureka-sampler\_research\sv-research\SoulX-Singer\soulxsinger\utils\phoneme\phone_set.json"
)
DEFAULT_OUTDIR = r"J:\mureka-sampler\_research\voicebank"

# 音源自带的三个音高 bank（来自 prefix.map，见 README：B3/D#4/G#4）
BANKS = ["B3", "D#4", "G#4"]
BANK_HZ = {"B3": 246.9417, "D#4": 311.1270, "G#4": 415.3047}

# 主音源子目录（ORI=未处理原音，PIC=立绘，不参与 alias 清单）
AUDIO_FOLDERS = ["- cv", "cv&vc", "v R", "v v", "vc_ex"]

# 音节名规范化：音源用 v 表示 ü；SoulX 用 nu:/lu:/nu:e/lu:e 这样的冒号写法
VB_SYL_TO_SOULX = {
    "nv": "nu:",
    "lv": "lu:",
    "nve": "nu:e",
    "lve": "lu:e",
    "nue": "nu:e",
    "lue": "lu:e",
}


# ---------------------------------------------------------------------------
# 文本解码
# ---------------------------------------------------------------------------
def decode_text(raw: bytes, encodings) -> tuple[str, str]:
    """按候选编码依次尝试，返回 (text, encoding)。utf-16 用 BOM 自动识别。"""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    for enc in encodings:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1"), "latin-1"


FILE_ENCODINGS = {
    "character.txt": ["cp932", "gbk"],          # UTAU 惯例 Shift-JIS
    "readme.txt": ["gbk", "utf-8-sig"],         # 中文作者，GBK
    "音源使用规约.txt": ["utf-8-sig", "gbk"],
    "prefix.map": ["utf-8-sig", "gbk"],
    "presamp.ini": ["utf-8-sig", "gbk"],
    "oto.ini": ["utf-8-sig", "gbk", "cp932"],
    "DEC_CVVCHN_for_UTAUIncision.ini": ["utf-16"],
}


# ---------------------------------------------------------------------------
# wav 头 / 取窗
# ---------------------------------------------------------------------------
def wav_meta(path: str) -> dict:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        return {
            "sample_rate": sr,
            "channels": w.getnchannels(),
            "sample_width": w.getsampwidth(),
            "frames": n,
            "duration_ms": round(n * 1000.0 / sr, 2),
        }


def read_window(path: str, start_ms: float, n_samples: int):
    """读取 wav 中 [start_ms, start_ms + n/sr) 的 mono float 采样（越界自动截断）。"""
    import numpy as np  # 局部导入：--no-f0 时无需 numpy

    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        start = max(0, int(round(start_ms * sr / 1000.0)))
        total = w.getnframes()
        if start >= total:
            return None, sr
        w.setpos(start)
        n = min(n_samples, total - start)
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    return x, sr


def estimate_f0(x, sr: float, expected_hz: float):
    """自相关基频估计，限制在 expected ±3 个半音内，返回 Hz（失败返回 None）。"""
    import numpy as np

    if x is None or len(x) < 512:
        return None
    x = x - x.mean()
    if float(np.sqrt((x ** 2).mean())) < 0.005:  # 静音
        return None
    n = len(x)
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    fmin = expected_hz * 2 ** (-3 / 12)
    fmax = expected_hz * 2 ** (3 / 12)
    lag_min = max(2, int(sr / fmax))
    lag_max = min(n - 2, int(sr / fmin))
    if lag_max <= lag_min + 2:
        return None
    seg = ac[lag_min:lag_max]
    lag_i = lag_min + int(np.argmax(seg))
    y0, y1, y2 = ac[lag_i - 1], ac[lag_i], ac[lag_i + 1]
    denom = y0 - 2 * y1 + y2
    lag = float(lag_i)
    if abs(denom) > 1e-12:
        lag = lag + 0.5 * (y0 - y2) / denom
    if lag_i <= 0 or ac[lag_i] < 0.25:  # 相关度太低视为不可靠
        return None
    return float(sr / lag)


# ---------------------------------------------------------------------------
# oto / prefix.map / presamp / DEC 表解析
# ---------------------------------------------------------------------------
PITCH_RE = re.compile(r"_(B3|D#4|G#4)$")


def parse_oto(path: str) -> list[dict]:
    raw = open(path, "rb").read()
    text, enc = decode_text(raw, FILE_ENCODINGS["oto.ini"])
    entries = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.rstrip("\r")
        if not line.strip():
            continue
        if "=" not in line:
            continue
        wav, rest = line.split("=", 1)
        parts = rest.split(",")
        if len(parts) < 6:
            continue
        try:
            alias = parts[0]
            off, cons, cut, pre, ov = (float(x) for x in parts[1:6])
        except ValueError:
            continue
        entries.append(
            {
                "wav": wav,
                "alias": alias,
                "offset_ms": off,
                "consonant_ms": cons,
                "cutoff_ms": cut,
                "preutterance_ms": pre,
                "overlap_ms": ov,
                "line": lineno,
            }
        )
    return entries, enc


def parse_prefix_map(path: str) -> dict:
    raw = open(path, "rb").read()
    text, enc = decode_text(raw, FILE_ENCODINGS["prefix.map"])
    note_to_suffix = {}
    for line in text.splitlines():
        cols = line.split("\t")
        if len(cols) < 2:
            continue
        note = cols[0].strip()
        # 第二列是“前缀”，第三列是“后缀”；本音源音节后缀形如 _G#4
        suffix = cols[-1].strip()
        if not note or not suffix:
            continue
        note_to_suffix[note] = suffix
    return {"note_to_suffix": note_to_suffix, "encoding": enc}


def parse_presamp(path: str) -> dict:
    raw = open(path, "rb").read()
    text, enc = decode_text(raw, FILE_ENCODINGS["presamp.ini"])
    sections: dict[str, list[str]] = defaultdict(list)
    cur = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            cur = s[1:-1]
            continue
        if cur and s and not s.startswith(";"):
            sections[cur].append(s)
    vowels = {}
    for line in sections.get("VOWEL", []):
        cols = line.split("=")
        if len(cols) < 4:
            continue
        try:
            priority = int(float(cols[-1]))
        except ValueError:
            priority = None
        sylls = [x.strip() for x in cols[2].split(",") if x.strip()]
        vowels[cols[0].strip()] = {
            "alias": cols[1].strip(),
            "syllables": sylls,
            "priority": priority,
        }
    consonants = {}
    for line in sections.get("CONSONANT", []):
        cols = line.split("=")
        if len(cols) < 3:
            continue
        try:
            flag = int(float(cols[-1]))
        except ValueError:
            flag = None
        sylls = [x.strip() for x in cols[1].split(",") if x.strip()]
        consonants[cols[0].strip()] = {"syllables": sylls, "flag": flag}
    return {
        "encoding": enc,
        "vowels": vowels,
        "consonants": consonants,
        "priority": sections.get("PRIORITY", []),
        "endtype": sections.get("ENDTYPE", []),
        "replace": sections.get("REPLACE", []),
        "endflag": sections.get("ENDFLAG", []),
    }


def parse_dec_dict(path: str) -> dict:
    """DEC 式两音节连接表：``当前音节,下一音节=当前CV别名,VC别名``。

    例：``a,ba=a,a b``；``ye,ba=ye,e0 b``；VC 别名 = ``<当前韵母类> <下一音节声母>``。
    返回 dict 以 (当前音节, 下一音节) 为 key，value 为 (CV别名, VC别名)。
    """
    if not os.path.exists(path):
        return {"exists": False}
    raw = open(path, "rb").read()
    text, enc = decode_text(raw, FILE_ENCODINGS["DEC_CVVCHN_for_UTAUIncision.ini"])
    setting = {}
    pairs = {}
    cur = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            cur = s[1:-1]
            continue
        if "=" not in s:
            continue
        key, val = s.split("=", 1)
        if cur == "Setting":
            setting[key.strip()] = val.strip()
        elif cur == "TwoNote":
            lhs = [x.strip() for x in key.split(",")]
            rhs = [x.strip() for x in val.split(",")]
            if len(lhs) == 2 and len(rhs) == 2:
                pairs[(lhs[0], lhs[1])] = (rhs[0], rhs[1])
    return {
        "exists": True,
        "encoding": enc,
        "setting": setting,
        "pair_count": len(pairs),
        "pairs": pairs,
    }


def parse_character(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    text, enc = decode_text(open(path, "rb").read(), FILE_ENCODINGS["character.txt"])
    out = {"encoding": enc}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def readme_meta(path: str) -> dict:
    """从 readme 里抓音源名、音高、音域；抓不到就留空。"""
    if not os.path.exists(path):
        return {}
    text, enc = decode_text(open(path, "rb").read(), FILE_ENCODINGS["readme.txt"])
    meta = {"encoding": enc}
    m = re.search(r"「([^」]+)」", text)
    if m:
        meta["voicebank_name"] = m.group(1).strip()
    m = re.search(r"[（(]([^)）]*B3[^)）]*)[)）]", text)
    if m:
        meta["recording_pitches"] = m.group(1).strip()
    m = re.search(r"参考音域\s*([^\r\n]+)", text)
    if m:
        meta["reference_range"] = m.group(1).strip()
    return meta


# ---------------------------------------------------------------------------
# alias 语义归类
# ---------------------------------------------------------------------------
def split_wav_tokens(wav: str) -> list[str]:
    stem = wav[:-4] if wav.lower().endswith(".wav") else wav
    if stem.startswith("_"):
        stem = stem[1:]
    return [t for t in stem.split("_") if t]


def classify_alias(alias: str, vowel_names: set, consonant_names: set) -> dict:
    """解析 alias 的 pitch 后缀与类型，返回 (base, suffix, type, token1, token2)。"""
    m = PITCH_RE.search(alias)
    suffix = m.group(1) if m else None
    base = alias[: m.start()] if m else alias
    base = base.strip()

    t1 = t2 = None
    kind = None
    if base.startswith("- "):
        kind, t1 = "cv_head_breath", base[2:].strip()
    elif base.endswith(" -"):
        kind, t1 = "cv_head_plain", base[:-2].strip()
    elif base.endswith(" R0"):
        kind, t1 = "tail_breath", base[:-3].strip()
    elif base.endswith(" R"):
        kind, t1 = "tail", base[:-2].strip()
    elif base.startswith("_"):
        kind, t1 = "tail_ext", base[1:].strip()
    elif " " in base:
        toks = base.split(" ")
        t1, t2 = toks[0], toks[1]
        if t2 in consonant_names:
            kind = "vc"
        elif t1 in vowel_names and t2 in vowel_names:
            kind = "vv"
        else:
            kind = "other2"
    else:
        kind, t1 = "cv", base

    return {
        "alias_base": base,
        "pitch_suffix": suffix,
        "bank": suffix,
        "type": kind,
        "token1": t1,
        "token2": t2,
    }


def build_phoneme_tables(presamp: dict):
    syllable_to_vowel = {}
    syllable_to_consonant = {}
    for v, info in presamp["vowels"].items():
        for s in info["syllables"]:
            syllable_to_vowel.setdefault(s, v)
    for c, info in presamp["consonants"].items():
        for s in info["syllables"]:
            syllable_to_consonant.setdefault(s, c)
    return syllable_to_vowel, syllable_to_consonant


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build_inventory(vb_root: str, phone_set_path: str, outdir: str, do_f0: bool) -> dict:
    root = vb_root
    folder_reports = {}
    aliases = []
    wav_meta_cache = {}
    errors = []

    for folder in AUDIO_FOLDERS:
        fdir = os.path.join(root, folder)
        oto_path = os.path.join(fdir, "oto.ini")
        if not os.path.exists(oto_path):
            errors.append(f"missing oto.ini: {oto_path}")
            continue
        entries, enc = parse_oto(oto_path)
        wav_names = sorted(
            f for f in os.listdir(fdir) if f.lower().endswith(".wav")
        )
        folder_reports[folder] = {
            "oto_encoding": enc,
            "wav_count": len(wav_names),
            "entry_count": len(entries),
        }
        for e in entries:
            wpath = os.path.join(fdir, e["wav"])
            if e["wav"] not in wav_meta_cache:
                if os.path.exists(wpath):
                    try:
                        wav_meta_cache[(folder, e["wav"])] = wav_meta(wpath)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"wav header failed: {wpath}: {exc}")
                        wav_meta_cache[(folder, e["wav"])] = None
                else:
                    wav_meta_cache[(folder, e["wav"])] = None
            meta = wav_meta_cache[(folder, e["wav"])]
            dur = meta["duration_ms"] if meta else None
            end_rel = e["offset_ms"] + abs(e["cutoff_ms"])
            start = e["offset_ms"]
            onset = start + e["preutterance_ms"]
            a = {
                "folder": folder,
                "wav": e["wav"],
                "wav_path": wpath,
                "alias": e["alias"],
                "offset_ms": round(start, 2),
                "consonant_ms": round(e["consonant_ms"], 2),
                "cutoff_ms": round(e["cutoff_ms"], 2),
                "preutterance_ms": round(e["preutterance_ms"], 2),
                "overlap_ms": round(e["overlap_ms"], 2),
                "sample_start_ms": round(start, 2),
                "vowel_onset_ms": round(onset, 2),
                "sample_end_ms": round(end_rel, 2),
                "sample_duration_ms": round(end_rel - start, 2),
                "wav_duration_ms": dur,
                "geometry_ok": (
                    dur is not None and 0 <= start <= end_rel <= dur + 1
                ),
                "wav_tokens": split_wav_tokens(e["wav"]),
            }
            aliases.append(a)
        folder_reports[folder]["missing_wav"] = sum(
            1 for e in entries if wav_meta_cache.get((folder, e["wav"])) is None
        )

    # 音素切分表（presamp）
    presamp_path = os.path.join(root, "presamp.ini")
    presamp = parse_presamp(presamp_path) if os.path.exists(presamp_path) else {}
    vowel_names = set(presamp.get("vowels", {}).keys())
    consonant_names = set(presamp.get("consonants", {}).keys())
    syl2vowel, syl2cons = build_phoneme_tables(presamp) if presamp else ({}, {})

    # alias 语义补全
    for a in aliases:
        info = classify_alias(a["alias"], vowel_names, consonant_names)
        a.update(info)
        syl = None
        toks = a["wav_tokens"]
        if a["folder"] == "- cv":
            syl = toks[0] if toks else None
        elif a["folder"] == "cv&vc":
            syl = toks[1] if len(toks) >= 3 and toks[0] == toks[1] == toks[2] else (toks[0] if toks else None)
        elif a["folder"] == "v R":
            syl = toks[0] if toks else None
        elif a["folder"] == "v v":
            syl = toks[0] if toks else None
            a["next_vowel_token"] = toks[1] if len(toks) > 1 else None
        elif a["folder"] == "vc_ex":
            a["prev_token"] = toks[0] if toks else None
            syl = toks[1] if len(toks) > 1 else None
        a["syllable"] = syl
        # 韵母 / 声母
        t1, t2 = a["token1"], a["token2"]
        if a["type"] in ("vc",):
            a["vowel"] = t1 if t1 in vowel_names else syl2vowel.get(t1 or "")
            a["consonant"] = t2
        elif a["type"] == "vv":
            a["vowel"] = t1 if t1 in vowel_names else syl2vowel.get(t1 or "")
            a["next_vowel"] = t2
        else:
            a["vowel"] = syl2vowel.get(syl or "") or (t1 if t1 in vowel_names else None)
            a["consonant"] = syl2cons.get(syl or "")
        a["onset"] = a.get("consonant")

    # 统计
    for f in folder_reports:
        folder_reports[f]["entry_count_by_bank"] = dict(
            Counter(a["bank"] for a in aliases if a["folder"] == f)
        )
        folder_reports[f]["entry_count_by_type"] = dict(
            Counter(a["type"] for a in aliases if a["folder"] == f)
        )
        folder_reports[f]["syllable_count"] = len(
            {a["syllable"] for a in aliases if a["folder"] == f and a["syllable"]}
        )
    total = {
        "wav_total": len(wav_meta_cache),
        "alias_total": len(aliases),
        "by_type": dict(Counter(a["type"] for a in aliases)),
        "by_folder_type": {
            f: dict(Counter(a["type"] for a in aliases if a["folder"] == f))
            for f in AUDIO_FOLDERS
        },
        "by_bank": dict(Counter(a["bank"] for a in aliases)),
        "geometry_ok": sum(1 for a in aliases if a["geometry_ok"]),
        "geometry_bad": [a for a in aliases if not a["geometry_ok"]][:10],
    }

    # 音频统计
    metas = [m for m in wav_meta_cache.values() if m]
    durs = sorted(m["duration_ms"] for m in metas)
    audio = {
        "wav_count": len(metas),
        "sample_rate_set": sorted({m["sample_rate"] for m in metas}),
        "channels_set": sorted({m["channels"] for m in metas}),
        "sample_width_set": sorted({m["sample_width"] for m in metas}),
        "duration_ms": {
            "min": durs[0] if durs else None,
            "max": durs[-1] if durs else None,
            "mean": round(sum(durs) / len(durs), 1) if durs else None,
            "median": durs[len(durs) // 2] if durs else None,
        },
        "per_folder": {
            f: {
                "wav_count": sum(1 for (ff, _w) in wav_meta_cache if ff == f),
                "duration_ms_mean": round(
                    sum(wav_meta_cache[k]["duration_ms"] for k in wav_meta_cache if k[0] == f)
                    / max(1, sum(1 for k in wav_meta_cache if k[0] == f)),
                    1,
                ),
            }
            for f in AUDIO_FOLDERS
        },
    }

    # prefix.map
    prefix_path = os.path.join(root, "prefix.map")
    prefix = parse_prefix_map(prefix_path) if os.path.exists(prefix_path) else {}
    suffix_to_notes = defaultdict(list)
    for note, suf in prefix.get("note_to_suffix", {}).items():
        suffix_to_notes[suf].append(note)

    # wav 级清单 + F0 实测
    wavs = []
    bank_f0 = defaultdict(list)
    alias_index = defaultdict(list)
    for a in aliases:
        alias_index[(a["folder"], a["wav"])].append(a)
    for (folder, wav), meta in sorted(wav_meta_cache.items()):
        if meta is None:
            continue
        item = {
            "folder": folder,
            "wav": wav,
            "path": os.path.join(root, folder, wav),
            **meta,
            "pitch_aliases": {},
            "measured_f0_hz": {},
        }
        if do_f0:
            for bank in BANKS:
                cand = [
                    a
                    for a in alias_index[(folder, wav)]
                    if a["bank"] == bank
                    and a["type"] in ("cv", "cv_head_plain", "cv_head_breath", "tail")
                ]
                if not cand:
                    continue
                a = cand[0]
                # 取样本「元音起始 → 样本结尾」区间靠后 1/4 处的一窗，避开起音滑音
                onset = a["vowel_onset_ms"]
                end = a["sample_end_ms"]
                start = onset + 0.25 * max(0.0, end - onset)
                remain = max(0.0, (end - start) * 44.1 - 50.0)
                want = int(min(4096, remain))
                if want < 1024:
                    start = onset + 20.0
                    want = 2048
                x, sr = read_window(item["path"], start, want)
                f0 = estimate_f0(x, sr, BANK_HZ[bank])
                if f0:
                    f0 = float(f0)
                    item["measured_f0_hz"][bank] = round(f0, 2)
                    bank_f0[bank].append(f0)
        # 该 wav 对应的 pitch alias（取代表性的一条）
        for a in alias_index[(folder, wav)]:
            if a["bank"]:
                item["pitch_aliases"].setdefault(a["bank"], a["alias"])
        wavs.append(item)

    pitch_report = {
        "banks_declared": BANKS,
        "declared_hz": {b: round(BANK_HZ[b], 2) for b in BANKS},
        "prefix_map_rule": prefix.get("note_to_suffix", {}),
        "suffix_note_ranges": {
            suf: {"lowest": min(notes, key=note_key), "highest": max(notes, key=note_key), "count": len(notes)}
            for suf, notes in suffix_to_notes.items()
        },
        "measured": {},
    }
    for bank in BANKS:
        vals = bank_f0.get(bank, [])
        if vals:
            cents = [1200 * math.log2(v / BANK_HZ[bank]) for v in vals]
            cents_sorted = sorted(cents)
            pitch_report["measured"][bank] = {
                "count": len(vals),
                "mean_hz": round(sum(vals) / len(vals), 2),
                "median_cents_offset": round(cents_sorted[len(cents_sorted) // 2], 2),
                "p10_cents": round(cents_sorted[int(0.1 * len(cents_sorted))], 2),
                "p90_cents": round(cents_sorted[int(0.9 * len(cents_sorted))], 2),
                "within_50cents_pct": round(
                    100.0 * sum(1 for c in cents if abs(c) <= 50) / len(cents), 1
                ),
            }

    # 音节 / 韵母 / 声母 集合
    syllables = sorted({a["syllable"] for a in aliases if a["syllable"]})
    syllables_cv = sorted(
        {a["syllable"] for a in aliases if a["folder"] == "- cv" and a["syllable"]}
    )
    token_only = sorted(set(syllables) - set(syllables_cv))
    vowels_used = sorted({a["vowel"] for a in aliases if a.get("vowel")})
    consonants_used = sorted({a["consonant"] for a in aliases if a.get("consonant")})
    vc_pairs = sorted(
        {(a["vowel"], a["consonant"]) for a in aliases if a["type"] == "vc" and a.get("vowel")}
    )
    vv_pairs = sorted(
        {(a["vowel"], a.get("next_vowel")) for a in aliases if a["type"] == "vv" and a.get("vowel")}
    )
    vc_vowels = sorted({p[0] for p in vc_pairs})
    vc_onsets = sorted({p[1] for p in vc_pairs})
    vv_prev = sorted({p[0] for p in vv_pairs})
    vv_next = sorted({p[1] for p in vv_pairs})

    # DEC 两音节连接表
    # 实测格式：``当前音节,下一音节=当前CV别名,VC别名``
    #   例：``a,ba=a,a b``   ``ba,lai=ba,a l``   ``ye,ba=ye,e0 b``
    # 即 (当前音节, 下一音节) -> (当前音的 CV 别名, 下一音的 VC 别名)，
    # VC 别名 = "<当前韵母> <下一音节声母>"，与 cv&vc / vc_ex 里的 VC alias 完全一致。
    dec_path = os.path.join(root, "DEC_CVVCHN_for_UTAUIncision.ini")
    dec = parse_dec_dict(dec_path)
    dec_pairs = dec.get("pairs", {})
    dec_stats = {"exists": dec.get("exists"), "setting": dec.get("setting"), "pair_count": dec.get("pair_count")}
    if dec.get("exists"):
        vc_alias_set = {
            a["alias_base"] for a in aliases if a["type"] == "vc"
        }
        cv_alias_set = {a["alias_base"] for a in aliases if a["folder"] == "cv&vc" and a["type"] == "cv"}
        missing_vc = Counter()
        missing_cv = set()
        covered = 0
        for (cur_syl, next_syl), (cv_alias, vc_alias) in dec_pairs.items():
            if vc_alias in vc_alias_set:
                covered += 1
            else:
                missing_vc[vc_alias] += 1
            if cv_alias not in cv_alias_set:
                missing_cv.add(cv_alias)
        dec_stats["transition_covered"] = covered
        dec_stats["transition_total"] = len(dec_pairs)
        dec_stats["transition_covered_pct"] = round(100.0 * covered / max(1, len(dec_pairs)), 2)
        dec_stats["missing_vc_aliases"] = [{"alias": k, "pairs": v} for k, v in missing_vc.most_common(20)]
        dec_stats["missing_cv_aliases"] = sorted(missing_cv)
        dec_stats["cv_alias_covered"] = len(cv_alias_set) - len(missing_cv)
        dec_stats["cv_alias_total"] = len(cv_alias_set)
        # 从 TwoNote 精确反推：每个音节的 CV 别名 / 韵母 / 声母，以及哪些音节零声母
        cv_alias_of = {}
        vowel_of = {}
        onset_of = {}
        next_with_onset = set()
        cur_syllables = set()
        for (cur_syl, next_syl), (cv_alias, vc_alias) in dec_pairs.items():
            cur_syllables.add(cur_syl)
            cv_alias_of.setdefault(cur_syl, cv_alias)
            toks = vc_alias.split(" ")
            if len(toks) == 2:
                vowel_of.setdefault(cur_syl, toks[0])
                onset_of.setdefault(next_syl, toks[1])
                next_with_onset.add(next_syl)
        zero_onset = sorted(cur_syllables - next_with_onset)
        dec_stats["cv_alias_of_syllable"] = dict(sorted(cv_alias_of.items()))
        dec_stats["vowel_of_syllable"] = dict(sorted(vowel_of.items()))
        dec_stats["onset_of_syllable"] = dict(sorted(onset_of.items()))
        dec_stats["current_syllable_count"] = len(cur_syllables)
        dec_stats["next_syllable_with_onset_count"] = len(next_with_onset)
        dec_stats["zero_onset_syllables"] = zero_onset
        # 与 presamp 的 [VOWEL]/[CONSONANT] 交叉校验
        cross = {"vowel_mismatch": [], "onset_mismatch": []}
        for s, v in dec_stats["vowel_of_syllable"].items():
            pv = syl2vowel.get(s)
            if pv and pv != v:
                cross["vowel_mismatch"].append([s, pv, v])
        for s, o in dec_stats["onset_of_syllable"].items():
            po = syl2cons.get(s)
            if po and po != o:
                cross["onset_mismatch"].append([s, po, o])
        dec_stats["presamp_cross_check"] = cross

    # 备份 oto 统计（ALL 已等于当前 oto，其余为 per-pitch / 快歌用）
    backups = {}
    for folder in AUDIO_FOLDERS:
        bdir = os.path.join(root, folder, "OTObackup")
        if not os.path.isdir(bdir):
            continue
        base_entries, _ = parse_oto(os.path.join(root, folder, "oto.ini"))
        cur = {e["alias"]: (e["offset_ms"], e["cutoff_ms"], e["preutterance_ms"], e["overlap_ms"]) for e in base_entries}
        info = {}
        for name in sorted(os.listdir(bdir)):
            if not name.lower().endswith(".ini"):
                continue
            ents, _ = parse_oto(os.path.join(bdir, name))
            tweaked = 0
            for e in ents:
                k = e["alias"]
                tup = (e["offset_ms"], e["cutoff_ms"], e["preutterance_ms"], e["overlap_ms"])
                if k in cur and cur[k] != tup:
                    tweaked += 1
            info[name] = {
                "entry_count": len(ents),
                "aliases_not_in_main": sum(1 for e in ents if e["alias"] not in cur),
                "tweaked_vs_main": tweaked,
            }
        backups[folder] = info

    # ------------------------- SoulX 映射 -------------------------
    soulx = build_soulx_map(phone_set_path, syllables, voices_only=True)
    return {
        "schema": "voicebank-inventory/1",
        "generated_by": "tools/vb_inventory.py",
        "voicebank": {
            "root": root,
            "name": os.path.basename(root.rstrip("\\/")),
            "character": parse_character(os.path.join(root, "character.txt")),
            "readme": readme_meta(os.path.join(root, "readme.txt")),
        },
        "folders": folder_reports,
        "totals": total,
        "audio": audio,
        "pitch": pitch_report,
        "presamp": {
            "encoding": presamp.get("encoding"),
            "vowels": presamp.get("vowels", {}),
            "consonants": presamp.get("consonants", {}),
            "priority": presamp.get("priority", []),
            "endtype": presamp.get("endtype", []),
            "replace": presamp.get("replace", []),
            "endflag": presamp.get("endflag", []),
        },
        "dec_dictionary": dec_stats,
        "oto_backups": backups,
        "syllables": {
            "count": len(syllables),
            "list": syllables,
            "cv_recorded_count": len(syllables_cv),
            "cv_recorded": syllables_cv,
            "token_only": token_only,
            "vowels_used": vowels_used,
            "consonants_used": consonants_used,
            "vc_pair_count": len(vc_pairs),
            "vc_vowel_count": len(vc_vowels),
            "vc_onset_count": len(vc_onsets),
            "vc_matrix_complete": len(vc_pairs) == len(vc_vowels) * len(vc_onsets),
            "vv_pair_count": len(vv_pairs),
            "vv_prev_vowel_count": len(vv_prev),
            "vv_next_vowel_count": len(vv_next),
            "vv_matrix_complete": len(vv_pairs) == len(vv_prev) * len(vv_next),
            "vc_pairs": [list(p) for p in vc_pairs],
            "vv_pairs": [list(p) for p in vv_pairs],
            "onset_from_dec": dec_stats.get("onset_of_syllable", {}),
            "vowel_from_dec": dec_stats.get("vowel_of_syllable", {}),
        },
        "wavs": wavs,
        "aliases": aliases,
        "soulx_map": soulx,
        "errors": errors,
    }


def note_key(note: str):
    """把 'C#4' 这类音名转成可排序的 MIDI 号。"""
    m = re.fullmatch(r"([A-G])(#?)(-?\d+)", note)
    if not m:
        return 0
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1)]
    return (int(m.group(3)) + 1) * 12 + base + (1 if m.group(2) else 0)


def build_soulx_map(phone_set_path: str, syllables: list[str], voices_only: bool = True) -> dict:
    if not os.path.exists(phone_set_path):
        return {"exists": False, "path": phone_set_path}
    tokens = json.load(open(phone_set_path, encoding="utf-8"))
    zh = [t for t in tokens if t.startswith("zh_")]
    base_to_tones: dict[str, dict[str, str]] = defaultdict(dict)
    for t in zh:
        m = re.fullmatch(r"zh_([a-z:]+)([1-5])", t)
        if not m:
            continue
        base_to_tones[m.group(1)][m.group(2)] = t
    # 也接受 zh_lu:2 之外的奇怪写法：剥掉末尾数字再匹配
    vb_map = {}
    unmapped = []
    for syl in syllables:
        base = VB_SYL_TO_SOULX.get(syl, syl)
        if base in base_to_tones:
            vb_map[syl] = {
                "soulx_base": base,
                "tokens": dict(sorted(base_to_tones[base].items())),
                "tones": sorted(base_to_tones[base].keys()),
            }
        else:
            unmapped.append(syl)
    soulx_bases = set(base_to_tones.keys())
    vb_bases = {v["soulx_base"] for v in vb_map.values()}
    missing_from_vb = sorted(soulx_bases - vb_bases)
    tone_hist = Counter(len(t) for t in base_to_tones.values())
    bases_no_tone5 = sorted(b for b, t in base_to_tones.items() if "5" not in t)
    return {
        "exists": True,
        "path": phone_set_path,
        "zh_token_count": len(zh),
        "zh_base_count": len(base_to_tones),
        "voicebank_syllable_count": len(syllables),
        "mapped_syllable_count": len(vb_map),
        "unmapped_syllables": sorted(unmapped),
        "soulx_bases_not_in_voicebank": missing_from_vb,
        "tone_count_histogram": {str(k): v for k, v in sorted(tone_hist.items())},
        "bases_without_tone5": bases_no_tone5,
        "syllable_to_tokens": dict(sorted(vb_map.items())),
        "base_to_tones": {b: dict(sorted(t.items())) for b, t in sorted(base_to_tones.items())},
        "notes": {
            "token_pattern": "zh_<pinyin><tone>，tone ∈ {1,2,3,4,5}（5=轻声）；ü 系写作 nu:/lu:/nu:e/lu:e，另含 zh_r（儿化）与 zh_yo 等少量特殊 token",
            "voicebank_has_no_tone": "本项目音源是 CVVC 无调音源：同一音节的 1..5 调共用同一批录音，调号只影响旋律音高与咬字时长，不影响参考音频取材。",
            "tone_gaps": "SoulX 并非每个 pinyin 都有 1..5 全部调（见 tone_count_histogram / bases_without_tone5），选调时以 syllable_to_tokens 里实际存在的 token 为准。",
        },
    }


def write_outputs(inv: dict, outdir: str) -> dict:
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    inv_path = os.path.join(outdir, "voicebank-inventory.json")
    with open(inv_path, "w", encoding="utf-8") as f:
        json.dump(inv, f, ensure_ascii=False, indent=1)
    paths["inventory"] = inv_path

    soulx_path = os.path.join(outdir, "pinyin-soulx-map.json")
    with open(soulx_path, "w", encoding="utf-8") as f:
        json.dump(inv["soulx_map"], f, ensure_ascii=False, indent=1)
    paths["soulx_map"] = soulx_path

    csv_path = os.path.join(outdir, "alias-index.csv")
    cols = [
        "folder", "wav", "alias", "type", "syllable", "vowel", "consonant", "bank",
        "offset_ms", "consonant_ms", "cutoff_ms", "preutterance_ms", "overlap_ms",
        "sample_start_ms", "vowel_onset_ms", "sample_end_ms", "sample_duration_ms",
        "wav_duration_ms", "geometry_ok",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for a in inv["aliases"]:
            wr.writerow(a)
    paths["alias_csv"] = csv_path
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description="只读扫描 UTAU 中文 CVVC 音源并输出清单 / SoulX 映射")
    ap.add_argument("--vb-root", default=DEFAULT_VB)
    ap.add_argument("--phone-set", default=DEFAULT_PHONE_SET)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--no-f0", action="store_true", help="跳过基频实测（仅需标准库）")
    args = ap.parse_args(argv)

    inv = build_inventory(args.vb_root, args.phone_set, args.outdir, do_f0=not args.no_f0)
    paths = write_outputs(inv, args.outdir)

    t = inv["totals"]
    a = inv["audio"]
    p = inv["pitch"]
    print(f"[vb_inventory] voicebank = {inv['voicebank']['name']}")
    print(f"  wavs={t['wav_total']}  aliases={t['alias_total']}  geometry_ok={t['geometry_ok']}/{t['alias_total']}")
    print(f"  folders: " + ", ".join(f"{f}={inv['folders'][f]['entry_count']} entries/{inv['folders'][f]['wav_count']} wav" for f in inv["folders"]))
    print(f"  audio: sr={a['sample_rate_set']} ch={a['channels_set']} width={a['sample_width_set']} dur_ms={a['duration_ms']}")
    print(f"  pitch banks={p['banks_declared']}  measured={ {b: v['mean_hz'] for b, v in p['measured'].items()} }")
    print(f"  syllables={inv['syllables']['count']}  vc_pairs={inv['syllables']['vc_pair_count']}  vv_pairs={inv['syllables']['vv_pair_count']}")
    dec = inv["dec_dictionary"]
    if dec.get("exists"):
        print(f"  DEC dict: pairs={dec['pair_count']}  transitions covered={dec['transition_covered']}/{dec['transition_total']} ({dec['transition_covered_pct']}%)")
    s = inv["soulx_map"]
    if s.get("exists"):
        print(f"  SoulX: zh tokens={s['zh_token_count']} bases={s['zh_base_count']}  mapped={s['mapped_syllable_count']}/{s['voicebank_syllable_count']}  unmapped={s['unmapped_syllables']}")
    print("  outputs:")
    for k, v in paths.items():
        print(f"    {k}: {v}")
    if inv["errors"]:
        print("  ERRORS:", *inv["errors"][:10], sep="\n    ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
