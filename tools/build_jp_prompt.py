#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""日文 UTAU 音源（連続音 / CVVC）→ SoulX-Singer 的 V6 风格参考音频（prompt）。

中文 CVVC 版是 `tools/build_cvvc_prompt.py`；日文版把同一套 V6 规则搬到
"整 mora 的连続音 alias" 上：

    句首 / 休止后的第一个音：  "- {mora}{tag}"        例 "- かA4"（含辅音，去掉句首静音）
    其余每个音：              "{prevVowel} {mora}{tag}" 例 "a かA4"（前一元音→本 mora 的过渡+整个 mora）
    上一个音是 ん → prevVowel = "n"（"n かA4"）；mora 是 ー → 用前一元音 mora（"a あA4"）

取段（V6）：
    * 区域 = `[offset, offset+|cutoff|]`（oto 语义，同 §5.1）；
    * 句首：用能量阈值把首部静音/吸气剪掉（保留辅音）；
    * 尾部统一裁到 `preutterance + --body-ms`（默认 220ms），避免串到录音里的下一个 mora；
    * 单元之间按**下一个 unit 自身的 `oto.overlap`**做**线性**交叉淡化（clamp 30–100ms），
      对应 OpenUtau classic 的 `UPhoneme.GetFadeIn/GetFadeOut` + `ResamplerItem.ApplyEnvelope`
      （见 docs/phase2/DESIGN.md §4.4 V5/V6）；**不做任何时间拉伸**；
    * 变调默认 `--pitch-mode capped`：|半音| ≤ --max-shift(3) 才移，用
      `build_prompt.pitch_shift_24k(..., use_formant=True)`；
    * **不做逐 unit 电平归一**，整条 prompt 完成后一次性归一到 -20.7 LUFS / -2 dBTP。

子库选择：`prefix.map` 把音高映射到 B3/D4/F4/A4 四个录音子库（本音源 alias 里
自带子库标签，如 `A4`），找不到的 alias 依次退到 `<子库>_EX` 与 `edge`。

用法：
    python tools/build_jp_prompt.py --score build/ref/jp_target_meta.json \
        --out-wav _research/jp/prompt/p.wav --out-meta _research/jp/prompt/p.json \
        [--audit-json _research/jp/prompt/p.audit.json] [--pitch-mode capped|target|natural]
    python tools/build_jp_prompt.py --selftest      # 手造 4 个 note 跑通并断言
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_prompt as bp            # noqa: E402  (wav io / oto 解析 / 变调)
import build_cvvc_prompt as bcv      # noqa: E402  (region_44k / energy_onset / assemble_units)
import jp_g2p                        # noqa: E402  (mora -> en_ token)
import loudness                      # noqa: E402

SR_OUT = 24000
HOP = 480
FPS = SR_OUT // HOP

# 本音源的四个录音子库及其录音音高（MIDI），与 tools/build_prompt.py 的 suffixes 一致
SUBBANKS = [("B3", 59.0), ("D4", 62.0), ("F4", 65.0), ("A4", 69.0)]
DEFAULT_BANK = os.path.join(
    "data", "voicebanks", "NurseRobotTypeT_caramel_2", "NurseRobotTypeT_caramel_act2")

# 元音 -> 该元音的 mora（ー 用"前一元音的单 mora 采样"来延音，本音源没有 `ー` alias）
VOWEL_MORA = {"a": "あ", "i": "い", "u": "う", "e": "え", "o": "お", "n": "ん"}

# ARPAbet（jp_g2p 的实现）-> 日文元音类 a/i/u/e/o/n
_PHONE_VOWEL = {"AA": "a", "IY": "i", "UW": "u", "EH": "e", "OW": "o"}

# 小書き仮名：单独占一个 note 时并入前一个 mora（"き" + "ゃ" -> きゃ）
SMALL_KANA = set("ゃゅょぁぃぅぇぉゎ")


def phone_vowel(phone):
    """'AA1' -> 'a'；'N' -> 'n'；辅音 -> None。"""
    if not phone:
        return None
    if phone == "N" or phone.rstrip("012") == "N":
        return "n"
    return _PHONE_VOWEL.get(phone.rstrip("012"))


def last_vowel(phones):
    """一个 mora 的 phones 里最后一个元音类（a/i/u/e/o/n），没有则 None。"""
    for p in reversed(phones or []):
        v = phone_vowel(p)
        if v is not None:
            return v
    return None


# --------------------------------------------------------------------------- #
# oto.ini：cp932 解析（不能直接用 build_prompt.parse_oto_file！）
# --------------------------------------------------------------------------- #
def decode_oto(raw):
    """oto.ini 解码：先 UTF-8，再 cp932/shift_jis，最后才 gbk。

    `build_prompt.decode_text` 把 gbk 排在 shift-jis 前面，而本音源是 cp932：
    cp932 的假名字节几乎都能被 gbk 解出来（变成乱码），于是 alias 全部对不上、
    取不到任何采样。这里把 UTF-8/cp932 提到 gbk 之前。
    """
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "euc_jp", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def parse_oto(path):
    """返回 [bp.OtoEntry]（复用 build_prompt 的 OtoEntry 结构）。"""
    text = decode_oto(open(path, "rb").read())
    out = []
    set_dir = os.path.dirname(path)
    for line in text.splitlines():
        line = line.strip().strip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        wav, rest = line.split("=", 1)
        parts = rest.split(",")
        if len(parts) < 6:
            continue
        try:
            vals = []
            for x in parts[1:6]:
                x = x.strip()
                vals.append(float(x) if x else 0.0)
        except ValueError:
            continue
        out.append(bp.OtoEntry(wav.strip(), parts[0].strip(), vals, set_dir))
    return out


def alias_tag(aliases):
    """本子库 alias 的统一尾部标签（如 'A4' / 'B3'），无标签返回 ''。

    本音源每个 alias 都带子库标签（`- かA4`、`a かA4`），但 `edge` 子库不带。
    用"所有 alias 的公共 ASCII 尾部"自动判定，不硬编码目录名。
    """
    tag = None
    for a in aliases:
        tail = ""
        for ch in reversed(a):
            if ch.isascii() and (ch.isalnum() or ch == "_"):
                tail = ch + tail
            else:
                break
        if tag is None:
            tag = tail
            continue
        while tag and not tail.endswith(tag):
            tag = tag[1:]
        if not tag:
            return ""
    return tag or ""


class SubBank(object):
    """一个录音子库：目录、alias 标签、alias -> OtoEntry。"""

    __slots__ = ("name", "path", "tag", "entries")

    def __init__(self, name, path, entries):
        self.name = name
        self.path = path
        self.entries = entries
        self.tag = alias_tag([e.alias for e in entries.values()])

    def get(self, prefix, mora):
        """按 `{prefix} {mora}{tag}`（及 `{mora}{tag}`、带 'e' 的 edge 变体）查 alias。"""
        suffixes = [self.tag] if self.tag else [self.tag, "e"]
        for suf in suffixes:
            for alias in ("%s %s%s" % (prefix, mora, suf), "%s%s" % (mora, suf)):
                e = self.entries.get(alias)
                if e is not None:
                    return alias, e
        return None, None


def load_bank(bank):
    """读取 B3/D4/F4/A4 + 各自的 _EX + edge 子库。返回 {目录名: SubBank}。"""
    banks = {}
    for name, _pitch in SUBBANKS:
        for sub in (name, name + "_EX"):
            d = os.path.join(bank, sub)
            p = os.path.join(d, "oto.ini")
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                banks[sub] = SubBank(sub, d, {e.alias: e for e in parse_oto(p)})
    d = os.path.join(bank, "edge")
    p = os.path.join(d, "oto.ini")
    if os.path.isfile(p) and os.path.getsize(p) > 0:
        banks["edge"] = SubBank("edge", d, {e.alias: e for e in parse_oto(p)})
    if not banks:
        raise SystemExit("音源 %s 下没找到任何可用 oto.ini" % bank)
    return banks


def subbank_for_pitch(pitch, banks):
    """按音高就近选子库（等价于 prefix.map 的分界），再退到 _EX / edge。"""
    order = sorted(SUBBANKS, key=lambda kv: abs(kv[1] - pitch))
    for name, _p in order:
        if name in banks:
            return name
    return next(iter(banks))


def lookup_alias(banks, pitch, prefix, mora):
    """按音高找 `{prefix} {mora}`：主库 → 同名 _EX → edge → 其他子库（就近）。

    返回 (SubBank, alias, OtoEntry) 或 (None, None, None)。
    """
    primary = subbank_for_pitch(pitch, banks)
    order = [primary]
    if primary + "_EX" in banks:
        order.append(primary + "_EX")
    if "edge" in banks:
        order.append("edge")
    for name, _p in sorted(SUBBANKS, key=lambda kv: abs(kv[1] - pitch)):
        if name in banks and name not in order:
            order.append(name)
    for name in order:
        sb = banks[name]
        alias, e = sb.get(prefix, mora)
        if e is not None:
            return sb, alias, e
    return None, None, None


# --------------------------------------------------------------------------- #
# 目标 meta -> 每 note 计划
# --------------------------------------------------------------------------- #
def _seq(seg, key):
    v = seg.get(key, "")
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    return str(v).split()


def _fseq(seg, key, cast=float):
    return [cast(float(x)) for x in _seq(seg, key)]


def plan_notes(seg, banks):
    """把目标 meta 拆成"每 note 一条"的计划（含 SP / 延续音 / 缺 alias）。

    note_type == 3 表示"同一 mora 延续"（官方 meta 的 `为 为` / `群 群` 式写法）：
    它不是一个新采样，把时长并入前一个 unit，否则 prompt 会把拖长音唱两遍。
    """
    texts = _seq(seg, "text")
    durs = _fseq(seg, "duration")
    pits = _fseq(seg, "note_pitch", int)
    tys = _fseq(seg, "note_type", int) if seg.get("note_type") else [2] * len(texts)
    n = len(texts)
    if n == 0:
        raise SystemExit("目标 meta 的 text 为空")
    if len(durs) != n or len(pits) != n:
        raise SystemExit("目标 meta 字段长度不一致：text=%d duration=%d note_pitch=%d"
                         % (n, len(durs), len(pits)))
    if len(tys) < n:
        tys += [2] * (n - len(tys))

    hira = [jp_g2p.to_hiragana(t) for t in texts]
    plan = []
    prev_phones = None      # 上一个"发声" note 的 phones（ー / っ 用）
    prev_vowel = None       # 上一个发声 note 的末元音类；None = 句首或休止后
    voiced_units = []       # 指向 plan 中 kind == "UNIT" 的条目
    for i in range(n):
        tok_phones = jp_g2p.mora_to_phones
        raw = texts[i].strip()
        dur, pitch, ty = durs[i], int(pits[i]), int(tys[i])
        if raw in ("<SP>", "SP", "<sp>", "", "-"):
            plan.append(dict(i=i, kind="SP", mora=raw, token="<SP>", target_dur=dur,
                             note_pitch=0, note_type=ty))
            prev_phones = None
            prev_vowel = None
            continue
        mora = hira[i]
        # 下一个发声 mora（っ 需要它来定辅音）
        next_mora = None
        for j in range(i + 1, n):
            if texts[j].strip() not in ("<SP>", "SP", "<sp>", ""):
                next_mora = hira[j]
                break
        phones = tok_phones(mora, prev_phones, next_mora)
        token = ("en_" + "-".join(phones)) if phones else ""
        if mora in SMALL_KANA and voiced_units:
            # 小書き仮名单独占一个 note（"き" + "ゃ"）：并回前一个 mora（きゃ），
            # 重找 alias 与 token，不新增采样。
            prev = plan[voiced_units[-1]]
            comb = prev.get("mora", "") + mora
            comb_phones = tok_phones(comb, None, next_mora)
            sb2, alias2, entry2 = lookup_alias(banks, prev["note_pitch"], prev["prefix"], comb)
            if comb_phones and entry2 is not None:
                prev.update(mora=comb, token="en_" + "-".join(comb_phones),
                            phones=comb_phones, alias=alias2, bank=sb2.name,
                            entry=entry2, alias_mora=comb,
                            take_pitch=dict(SUBBANKS).get(sb2.name, prev["take_pitch"]))
                prev["target_dur"] += dur
                plan.append(dict(i=i, kind="CONT", mora=mora, token=prev["token"],
                                 target_dur=0.0, note_pitch=pitch, note_type=ty,
                                 merged_into=prev["i"]))
                prev_phones = comb_phones
                v = last_vowel(comb_phones)
                if v is not None:
                    prev_vowel = v
                continue
        if ty == 3 and voiced_units:
            # 延续音：并入前一个 unit 的时长，不新增采样
            prev = plan[voiced_units[-1]]
            prev["target_dur"] += dur
            plan.append(dict(i=i, kind="CONT", mora=mora, token=token, target_dur=0.0,
                             note_pitch=pitch, note_type=ty, merged_into=prev["i"]))
            continue
        if not token:
            # 没有音素（典型：结尾的 っ 后面没有 mora）：不进 prompt、不进 meta，
            # 否则 meta 的 phoneme 会比 duration 少一个 token。
            plan.append(dict(i=i, kind="SKIP", mora=mora, token="", target_dur=dur,
                             note_pitch=pitch, note_type=ty, reason="no_phones"))
            prev_phones = phones
            continue
        # alias 用的 mora：ー -> 前一元音的 mora；っ -> 后一 mora（辅音型过渡）
        alias_mora = mora
        alias_note = ""
        if mora == "ー":
            v = prev_vowel or last_vowel(prev_phones) or "a"
            alias_mora = VOWEL_MORA.get(v, "あ")
            alias_note = "ー→%s" % alias_mora
        elif mora == "っ":
            alias_mora = next_mora or VOWEL_MORA.get(prev_vowel or "a", "あ")
            alias_note = "っ→%s" % alias_mora
        prefix = "-" if prev_vowel is None else prev_vowel
        sb, alias, entry = lookup_alias(banks, pitch, prefix, alias_mora)
        rec = dict(i=i, kind="UNIT", mora=mora, token=token, target_dur=dur,
                   note_pitch=pitch, note_type=ty, phones=phones,
                   alias=alias, bank=(sb.name if sb else ""), entry=entry,
                   take_pitch=(dict(SUBBANKS).get(sb.name, 0.0) if sb else 0.0),
                   prefix=prefix, alias_mora=alias_mora, alias_note=alias_note,
                   first=(prefix == "-"))
        if entry is None:
            rec["kind"] = "MISS"
            sys.stderr.write("  ! 缺 alias: %r (%s %s)\n" % (mora, prefix, alias_mora))
        else:
            voiced_units.append(len(plan))
        plan.append(rec)
        prev_phones = phones
        v = last_vowel(phones)
        if v is not None:
            prev_vowel = v
    return plan, voiced_units


# --------------------------------------------------------------------------- #
# 取段
# --------------------------------------------------------------------------- #
def unit_region(entry, cache, first, body_ms=220.0, trim_prefix_ms=0.0,
                thresh_db=-20.0, lead_ms=12.0):
    """取一个 unit 的音频（44.1k，未变调）。

    * 区域上界 = `offset + preutterance + body_ms`，并 clamp 到 `offset+|cutoff|`；
    * 句首（first）：从能量起点开始，剪掉录音里的首部静音/吸气，保留辅音；
    * 非句首：默认保留 alias 的前一元音前缀（`a か` 的 `a` 段），它正是真实的
      "前一元音 → 本 mora"过渡录音；`--trim-prefix-ms N` 只保留 preutterance 前
      N ms（更短、更"干净"，但会把辅音闭塞/爆破一起切掉一部分）。

    返回 (y, sr, start_ms, pre_ms, region_len_ms)。
    """
    seg, sr, offset_ms, pre_ms = bcv.region_44k(entry, cache)
    pre_n = int(round(pre_ms * sr / 1000.0))
    if first:
        start = bcv.energy_onset(seg, sr, thresh_db=thresh_db, lead_ms=lead_ms)
    elif trim_prefix_ms > 0:
        start = max(0, pre_n - int(round(trim_prefix_ms * sr / 1000.0)))
    else:
        start = 0
    end = min(len(seg), pre_n + int(round(body_ms * sr / 1000.0)))
    if end <= start + int(0.03 * sr):
        start = max(0, min(start, len(seg) - int(0.08 * sr)))
        end = min(len(seg), start + int(0.12 * sr))
    y = seg[start:end].astype(np.float32).copy()
    return y, sr, start * 1000.0 / sr, pre_ms, len(seg) * 1000.0 / sr


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def render(seg, bank, out_wav, out_meta, audit_path="", pitch_mode="capped",
           max_shift=3.0, body_ms=220.0, trim_prefix_ms=0.0, tail_silence_ms=500.0,
           f0_mode="real", thresh_db=-20.0, join_min_ms=30.0, join_max_ms=100.0,
           target_lufs=-20.7, tp_max=-2.0, no_limiter=False, quiet=False):
    """按 V6 规则渲染一条 prompt，写 wav/meta/audit，返回汇总 dict。"""
    banks = load_bank(bank)
    plan, voiced = plan_notes(seg, banks)
    if not voiced:
        raise SystemExit("没有任何可渲染的 note（全部缺 alias / 全是静音）")

    cache = {}
    units, joins, kept, audit = [], [], [], []
    tmpdir = tempfile.mkdtemp(prefix="mureka_jp_")
    try:
        for idx in voiced:
            it = plan[idx]
            entry = it["entry"]
            y, sr, start_ms, pre_ms, region_ms = unit_region(
                entry, cache, it["first"], body_ms=body_ms,
                trim_prefix_ms=trim_prefix_ms, thresh_db=thresh_db)
            # 变调（capped / target / natural）
            take = it["take_pitch"]
            semi = it["note_pitch"] - take
            if pitch_mode == "natural":
                semi, out_pitch = 0.0, float(take)
            elif pitch_mode == "capped":
                if abs(semi) > max_shift:
                    semi, out_pitch = 0.0, float(take)
                else:
                    out_pitch = float(it["note_pitch"])
            else:
                out_pitch = float(it["note_pitch"])
            y24 = bp.pitch_shift_24k(y, sr, semi, use_formant=True, tmpdir=tmpdir)
            units.append(y24)
            # 接缝宽度 = 本 unit 自己的 oto.overlap（clamp 30–100ms，线性淡化）
            ov = min(max(float(entry.overlap), join_min_ms), join_max_ms)
            joins.append(int(round(ov * SR_OUT / 1000.0)))
            kept.append(dict(token=it["token"], pitch=out_pitch, mora=it["mora"]))
            audit.append(dict(
                index=it["i"], kind="UNIT", mora=it["mora"],
                alias=it["alias"], bank=it["bank"], alias_note=it["alias_note"],
                wav=os.path.relpath(os.path.join(entry.set_dir, entry.wav), bank),
                offset_ms=round(entry.offset, 1), cutoff_ms=round(entry.cutoff, 1),
                preutterance_ms=round(entry.preutterance, 1),
                overlap_ms=round(entry.overlap, 1),
                unit_start_in_region_ms=round(start_ms, 1),
                unit_len_ms=round(len(y) * 1000.0 / float(sr), 1),
                region_len_ms=round(region_ms, 1),
                note_pitch=it["note_pitch"], take_pitch=take,
                semitones=round(semi, 2), shifted=bool(abs(semi) > 1e-6),
                rendered_pitch=out_pitch,
                target_dur=round(it["target_dur"], 3),
                token=it["token"]))
        # 每 note 一条 audit（SP / 延续音也留痕，便于核对"用到的采样"）
        by_index = {a["index"]: a for a in audit}
        full = []
        for it in plan:
            if it["i"] in by_index:
                full.append(by_index[it["i"]])
            elif it["kind"] == "SP":
                full.append(dict(index=it["i"], kind="SP", mora=it["mora"],
                                 token="<SP>", alias="", bank="", wav="",
                                 note_pitch=0, shifted=False, target_dur=it["target_dur"]))
            elif it["kind"] == "CONT":
                full.append(dict(index=it["i"], kind="CONT", mora=it["mora"],
                                 token=it["token"], alias="", bank="", wav="",
                                 note_pitch=it["note_pitch"], shifted=False,
                                 merged_into=it["merged_into"], target_dur=0.0))
            elif it["kind"] == "SKIP":
                full.append(dict(index=it["i"], kind="SKIP", mora=it["mora"], token="",
                                 alias="", bank="", wav="", note_pitch=it["note_pitch"],
                                 shifted=False, target_dur=it["target_dur"],
                                 reason=it.get("reason", "")))
            else:
                full.append(dict(index=it["i"], kind="MISS", mora=it["mora"],
                                 token=it["token"], alias="%s %s" % (it["prefix"], it["alias_mora"]),
                                 bank="", wav="", note_pitch=it["note_pitch"],
                                 shifted=False, target_dur=it["target_dur"]))
        full.sort(key=lambda a: a["index"])
        audit = full
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    audio, xf = bcv.assemble_units(units, joins[1:], SR_OUT)
    # 只做整条乐句的淡入淡出：句首 5ms、句尾 60ms（不做任何逐 unit 淡化）
    fi = min(len(audio), int(5 * SR_OUT / 1000.0))
    if fi:
        audio[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    fo = min(len(audio), int(60 * SR_OUT / 1000.0))
    if fo:
        audio[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    tail = int(tail_silence_ms * SR_OUT / 1000.0)
    if tail > 0:
        audio = np.concatenate([audio, np.zeros(tail, dtype=np.float32)])

    # V6：整条 prompt 一次性响度归一（-20.7 LUFS / -2 dBTP），绝不逐 unit 归一
    loud = None
    if target_lufs is not None:
        audio, loud = loudness.normalize(audio, SR_OUT, target_lufs=target_lufs,
                                         tp_max=tp_max, no_limiter=no_limiter)

    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    bp.write_wav(out_wav, SR_OUT, audio)

    # official 格式 meta：每个 unit 一个 note，时长/音高与音频自洽
    durations = [(len(u) - xf[i]) / float(SR_OUT) for i, u in enumerate(units)]
    toks = [k["token"] for k in kept]
    pit = [int(round(k["pitch"])) for k in kept]
    txt = [k["mora"] for k in kept]
    ty = ["2"] * len(kept)
    if tail > 0:
        durations.append(tail / float(SR_OUT))
        toks.append("<SP>")
        pit.append(0)
        txt.append("<SP>")
        ty.append("1")
    total = float(sum(durations))
    meta = {
        "index": "mureka_jp_prompt",
        "language": "English",
        "time": [0, round(len(audio) * 1000.0 / SR_OUT, 3)],
        "duration": " ".join("%.12f" % d for d in durations),
        "text": " ".join(txt),
        "phoneme": " ".join(toks),
        "note_pitch": " ".join(str(p) for p in pit),
        "note_type": " ".join(ty),
    }
    if f0_mode != "omit":
        frames = int(total * SR_OUT / HOP) + 1
        f0 = np.zeros(frames)
        bounds = np.cumsum([0.0] + durations)
        for i, k in enumerate(kept):
            i0 = int(bounds[i] * FPS)
            i1 = max(i0 + 1, min(frames, int(math.ceil(bounds[i + 1] * FPS))))
            if f0_mode == "real":
                f0[i0:i1] = 440.0 * 2.0 ** ((k["pitch"] - 69) / 12.0)
            # f0_mode == "zero": 保持 0
        meta["f0"] = " ".join("%.1f" % x for x in f0)
    os.makedirs(os.path.dirname(os.path.abspath(out_meta)), exist_ok=True)
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump([meta], f, ensure_ascii=False, indent=1)
    if audit_path:
        os.makedirs(os.path.dirname(os.path.abspath(audit_path)), exist_ok=True)
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False, indent=1)

    summary = dict(units=len(units), notes=len(plan),
                   duration=len(audio) / float(SR_OUT),
                   peak=float(np.abs(audio).max()),
                   lufs=(loud or {}).get("out_lufs"),
                   loud=loud, meta=out_meta, audit=audit_path,
                   missing=sum(1 for a in audit if a["kind"] == "MISS"),
                   merged=sum(1 for a in audit if a["kind"] == "CONT"),
                   skipped=sum(1 for a in audit if a["kind"] == "SKIP"),
                   shifted=sum(1 for a in audit if a.get("shifted")))
    if not quiet:
        print("prompt: %s  %.2fs  %d unit / %d note（延续音合并 %d，缺 alias %d，无音素跳过 %d，移调 %d）"
              % (out_wav, summary["duration"], summary["units"], summary["notes"],
                 summary["merged"], summary["missing"], summary["skipped"],
                 summary["shifted"]))
        if loud:
            print("响度  : %.2f LUFS（测量 %.2f，增益 %+.2f dB，限幅 %+.2f dB，真峰 %.2f dBTP）"
                  % (loud.get("out_lufs", float("nan")), loud.get("measured_lufs", float("nan")),
                     loud.get("gain_db", 0.0), loud.get("limiter_db", 0.0),
                     loud.get("out_tp_db", float("nan"))))
        print("meta  : %s" % out_meta)
        if audit_path:
            print("audit : %s" % audit_path)
    return summary


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #
SELFTEST_SCORE = {
    "index": "jp_selftest",
    "language": "English",
    # 句首 か（"- か"）、ら → ー（"a ら" + "a あ" 延音）、再来一个 あ、收尾静音
    "text": "か ら ー あ <SP>",
    "duration": "0.35 0.30 0.45 0.30 0.40",
    "note_pitch": "67 69 71 69 0",
    "note_type": "2 2 2 2 1",
}


def selftest(args):
    """手造 5 note（含句首 `- か`、`ら ー`、`<SP>`）跑通并断言。"""
    out_dir = args.out_dir or os.path.join(HERE, "..", "_research", "jp", "prompt")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    wav = os.path.join(out_dir, "selftest.wav")
    meta = os.path.join(out_dir, "selftest.meta.json")
    audit = os.path.join(out_dir, "selftest.audit.json")
    bank = args.bank or os.path.join(HERE, "..", DEFAULT_BANK)
    print("[selftest] 音源: %s" % os.path.abspath(bank))
    info = render(dict(SELFTEST_SCORE), bank, wav, meta, audit,
                  pitch_mode=args.pitch_mode, max_shift=args.max_shift,
                  body_ms=args.body_ms, trim_prefix_ms=args.trim_prefix_ms,
                  tail_silence_ms=args.tail_silence_ms, f0_mode=args.f0_mode,
                  target_lufs=args.target_lufs, tp_max=args.tp_max,
                  no_limiter=args.no_limiter)

    # 断言
    fails = []
    passes = []

    def check(name, ok, detail):
        print("  [%s] %s: %s" % ("PASS" if ok else "FAIL", name, detail))
        if ok:
            passes.append(name)
        else:
            fails.append(name)

    sr, x = bp.read_wav(wav)
    peak = float(np.abs(x).max())
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    n_notes = len(_seq(SELFTEST_SCORE, "text"))
    n_voiced = sum(1 for w in _seq(SELFTEST_SCORE, "text") if w not in ("<SP>", "SP", ""))
    dur = len(x) / float(sr)
    per_voiced = dur / float(n_voiced)
    with open(audit, encoding="utf-8") as f:
        aud = json.load(f)
    lufs_meas = loudness.lufs(x, sr)

    check("wav 采样率", sr == SR_OUT, "sr=%d" % sr)
    check("非静音", peak > 0.01 and rms > 1e-3, "peak=%.3f rms=%.4f" % (peak, rms))
    check("无 NaN/Inf", bool(np.isfinite(x).all()), "finite=%s" % bool(np.isfinite(x).all()))
    check("长度（每发声 note 0.40–1.50s）",
          0.4 <= per_voiced <= 1.5,
          "总长 %.2fs / %d 个发声 note = %.2fs/note（%d note 共）"
          % (dur, n_voiced, per_voiced, n_notes))
    check("audit 条目数 = note 数", len(aud) == n_notes,
          "audit=%d notes=%d" % (len(aud), n_notes))
    check("LUFS ≈ -20.7 ± 0.3", abs(lufs_meas - (-20.7)) <= 0.3,
          "实测 %.2f LUFS" % lufs_meas)
    check("句首用 `- X` alias",
          aud[0].get("alias", "").startswith("- "), "alias=%r" % aud[0].get("alias"))
    check("第二个音用 `a X`（前一元音 a 的过渡）",
          aud[1].get("alias", "").startswith("a "), "alias=%r" % aud[1].get("alias"))
    with open(meta, encoding="utf-8") as f:
        m = json.load(f)[0]
    check("meta phoneme 数与 duration 数一致",
          len(m["phoneme"].split()) == len(m["duration"].split()),
          "phoneme=%d duration=%d" % (len(m["phoneme"].split()), len(m["duration"].split())))
    print("[selftest] meta.phoneme = %s" % m["phoneme"])
    print("[selftest] 产物: %s | %s | %s" % (wav, meta, audit))
    if fails:
        raise SystemExit("[selftest] 失败: %s" % ", ".join(fails))
    print("[selftest] 全部通过（%d 项）" % len(passes))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", default="", help="official 格式 target meta json")
    ap.add_argument("--bank", default="", help="音源目录（含 B3/D4/F4/A4 子目录）")
    ap.add_argument("--out-wav", default="", help="输出 24kHz mono prompt wav")
    ap.add_argument("--out-meta", default="", help="输出 official 格式 prompt meta json")
    ap.add_argument("--audit-json", default="", help="输出 audit json（每个 unit 的溯源）")
    ap.add_argument("--pitch-mode", choices=["target", "natural", "capped"], default="capped",
                    help="target=全部移到音符音高；natural=保留录音原调；"
                         "capped=只在 |半音| ≤ --max-shift 时移（默认）")
    ap.add_argument("--max-shift", type=float, default=3.0)
    ap.add_argument("--body-ms", type=float, default=220.0,
                    help="preutterance 之后保留的元音体长度（默认 220ms）")
    ap.add_argument("--trim-prefix-ms", type=float, default=0.0,
                    help=">0 时只保留 preutterance 前 N ms（切掉 `a か` 的前一元音前缀）")
    ap.add_argument("--tail-silence-ms", type=float, default=500.0)
    ap.add_argument("--f0-mode", choices=["real", "zero", "omit"], default="real",
                    help="prompt meta 的 f0：real=按实际渲染音高的常数曲线（默认，标注与音频自洽）"
                         "；zero=全 0；omit=不写 f0")
    ap.add_argument("--thresh-db", type=float, default=-20.0,
                    help="句首静音剪裁阈值（相对区域峰值）")
    ap.add_argument("--join-min-ms", type=float, default=30.0)
    ap.add_argument("--join-max-ms", type=float, default=100.0)
    ap.add_argument("--target-lufs", type=float, default=-20.7)
    ap.add_argument("--tp-max", type=float, default=-2.0)
    ap.add_argument("--no-limiter", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="用手造 meta 跑通并断言")
    ap.add_argument("--out-dir", default="", help="selftest 产物目录（默认 _research/jp/prompt）")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest(args)
    for k in ("score", "out_wav", "out_meta"):
        if not getattr(args, k):
            ap.error("--%s 必填（或用 --selftest）" % k.replace("_", "-"))
    bank = args.bank or os.path.join(HERE, "..", DEFAULT_BANK)
    with open(args.score, encoding="utf-8") as f:
        seg = json.load(f)
    if isinstance(seg, list):
        seg = seg[0]
    render(seg, bank, args.out_wav, args.out_meta, args.audit_json,
           pitch_mode=args.pitch_mode, max_shift=args.max_shift,
           body_ms=args.body_ms, trim_prefix_ms=args.trim_prefix_ms,
           tail_silence_ms=args.tail_silence_ms, f0_mode=args.f0_mode,
           thresh_db=args.thresh_db, join_min_ms=args.join_min_ms,
           join_max_ms=args.join_max_ms, target_lufs=args.target_lufs,
           tp_max=args.tp_max, no_limiter=args.no_limiter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
