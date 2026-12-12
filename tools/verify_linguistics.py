#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Linguistic verification for the Mureka-Sampler (zh / yue / en).

Checks everything that can be verified *without* the model (the GPU side lives in
``_research/phase2-exp/run_lang_verify.py``):

  V1  phoneset shape          -- do zh/yue tokens all carry a tone digit, do en
                                 vowels carry stress 0/1/2 while consonants do not
  V2  official meta validity  -- every token of the six official example metas is
                                 in the phoneset, array lengths agree, `<SP>` rows
                                 are type 1
  V3  note_type=3 semantics   -- how many continuation notes exactly repeat the
                                 previous token / text (the "same syllable" rule),
                                 and which ones differ
  V4  round trip              -- official meta -> score -> meta reproduces the
                                 phoneme/duration/pitch/type arrays
  V5  Mandarin coverage       -- every voicebank CV syllable maps to a token, and
                                 polyphones are read with phrase context
  V6  Cantonese producibility -- official yue_target text -> jyutping+tone -> do we
                                 reproduce the official tokens (incl. 入声 -p/-t/-k)
  V7  English producibility   -- official en_target/en_prompt text -> CMUdict ->
                                 do we reproduce the official tokens (stress incl.)
  V8  supersegmental gap      -- if tone (zh/yue) or stress (en) were unavailable
                                 (which is the case on the OpenUtau path), how often
                                 would a guess produce the wrong token?

Usage:
    python tools/verify_linguistics.py                       # all checks
    python tools/verify_linguistics.py --json out/ling.json  # + machine report
    python tools/verify_linguistics.py --check V3 V8         # subset
Exit code is 0 when no check FAILs (WARN does not fail).
"""
import argparse
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import score_to_meta as s2m  # noqa: E402

DEFAULT_PHONESET = os.path.join(ROOT, "build", "ref", "phone_set.json")
DEFAULT_EXAMPLES = os.path.join(ROOT, "_research", "sv-research", "SoulX-Singer",
                                "example", "audio")
DEFAULT_BANK = os.path.join(ROOT, "data", "voicebanks",
                            "东方栀子_Era_CVVCHN -酡颜-")
DEFAULT_CMUDICT = os.path.join(ROOT, "_research", "OpenUtau", "OpenUtau.Core",
                               "G2p", "Data", "g2p-arpabet.zip")

EXAMPLES = ["zh_prompt", "zh_target", "music", "yue_target", "en_prompt", "en_target"]

_results = []          # [(id, status, message, detail)]


def report(cid, status, message, detail=None):
    _results.append({"id": cid, "status": status, "message": message,
                     "detail": detail or {}})
    mark = {"PASS": "ok  ", "WARN": "warn", "FAIL": "FAIL"}[status]
    print("  [%s] %-3s %s" % (mark, cid, message))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data[0] if isinstance(data, list) else data


def meta_arrays(seg):
    return {
        "phoneme": seg["phoneme"].split(),
        "duration": [float(x) for x in seg["duration"].split()],
        "note_pitch": [int(x) for x in seg["note_pitch"].split()],
        "note_type": [int(x) for x in seg["note_type"].split()],
        "text": seg.get("text", "").split(),
    }


# --------------------------------------------------------------------------- #
# V1 phoneset shape
# --------------------------------------------------------------------------- #
def check_phoneset(phones):
    zh = [p for p in phones if p.startswith("zh_")]
    yue = [p for p in phones if p.startswith("yue_")]
    en = [p for p in phones if p.startswith("en_")]
    problems = []
    for p in zh:
        if not re.fullmatch(r"zh_[a-z:]+[1-5]", p):
            problems.append(p)
    for p in yue:
        if not re.fullmatch(r"yue_[a-z]+[1-6]", p):
            problems.append(p)
    en_v = [p for p in en if re.fullmatch(r"en_[A-Z]+[012]", p)]
    en_c = [p for p in en if re.fullmatch(r"en_[A-Z]+", p)]
    unclassified = [p for p in en if p not in en_v and p not in en_c]
    zh_tone = Counter(p[-1] for p in zh)
    yue_tone = Counter(p[-1] for p in yue)
    detail = {"zh": len(zh), "yue": len(yue), "en": len(en),
              "en_vowels_with_stress": len(en_v), "en_consonants": len(en_c),
              "en_unclassified": unclassified[:8],
              "zh_tones": dict(sorted(zh_tone.items())),
              "yue_tones": dict(sorted(yue_tone.items())),
              "has_sep": "<SEP>" in phones, "bad_shape": problems[:8]}
    ok = not problems and not unclassified and (len(en_v) % 3 == 0)
    report("V1", "PASS" if ok else "FAIL",
           "phoneset %d (zh %d / yue %d / en %d = %d 元音×3 + %d 辅音), "
           "<SEP>=%s" % (len(phones), len(zh), len(yue), len(en), len(en_v),
                         len(en_c), "<SEP>" in phones), detail)
    return detail


# --------------------------------------------------------------------------- #
# V2 official metas are well formed against the phoneset
# --------------------------------------------------------------------------- #
def check_official(phones, exdir):
    phoneset = set(phones)
    bad, per_file = [], {}
    for name in EXAMPLES:
        path = os.path.join(exdir, name + ".json")
        if not os.path.isfile(path):
            bad.append("%s: missing" % name)
            continue
        seg = load_json(path)
        a = meta_arrays(seg)
        n = len(a["phoneme"])
        if not (len(a["duration"]) == len(a["note_pitch"]) == len(a["note_type"]) == n):
            bad.append("%s: array length mismatch" % name)
        for i, tok in enumerate(a["phoneme"]):
            parts = [tok] if not tok.startswith("en_") else \
                    ["en_" + x for x in tok[3:].split("-")]
            for p in parts:
                if p not in phoneset:
                    bad.append("%s[%d]: %s not in phoneset" % (name, i, p))
            if tok == "<SP>" and a["note_type"][i] != 1:
                bad.append("%s[%d]: <SP> with note_type %d" % (name, i, a["note_type"][i]))
            if tok != "<SP>" and a["note_type"][i] == 1:
                bad.append("%s[%d]: non-rest with note_type 1" % (name, i))
        per_file[name] = {"notes": n, "types": dict(sorted(Counter(a["note_type"]).items())),
                          "lang": seg.get("language")}
    report("V2", "PASS" if not bad else "FAIL",
           "%d 个官方示例全部合法（token 均在 phone set、数组等长、<SP> vs type1）"
           % len(per_file), {"files": per_file, "problems": bad[:10]})
    return per_file


# --------------------------------------------------------------------------- #
# V3 note_type=3 semantics
# --------------------------------------------------------------------------- #
def check_continuation(exdir):
    rows = []
    for name in EXAMPLES:
        path = os.path.join(exdir, name + ".json")
        if not os.path.isfile(path):
            continue
        a = meta_arrays(load_json(path))
        for i, ty in enumerate(a["note_type"]):
            if ty != 3 or i == 0:
                continue
            same_tok = a["phoneme"][i] == a["phoneme"][i - 1]
            same_txt = (bool(a["text"]) and i < len(a["text"])
                        and a["text"][i] == a["text"][i - 1])
            rows.append({"file": name, "i": i,
                         "prev": a["phoneme"][i - 1], "cur": a["phoneme"][i],
                         "text": a["text"][i] if i < len(a["text"]) else "",
                         "same_token": same_tok, "same_text": same_txt})
    n = len(rows)
    same_tok = sum(r["same_token"] for r in rows)
    diff = [r for r in rows if not r["same_token"]]
    report("V3", "PASS" if n else "WARN",
           "type=3 共 %d 处；token 完全相同 %d 处，不同 %d 处（%s）"
           % (n, same_tok, len(diff),
              ", ".join("%s:%s→%s" % (r["file"], r["prev"], r["cur"]) for r in diff[:4])),
           {"total": n, "same_token": same_tok, "differences": diff[:12]})
    return {"total": n, "same_token": same_tok, "differences": diff}


# --------------------------------------------------------------------------- #
# V4 round trip
# --------------------------------------------------------------------------- #
def check_roundtrip(phones, exdir):
    bad, ok_files = [], []
    for name in EXAMPLES:
        path = os.path.join(exdir, name + ".json")
        if not os.path.isfile(path):
            continue
        seg = load_json(path)
        try:
            sc = s2m.meta_to_score(seg)
            seg2 = s2m.build_meta(sc, phoneset=phones, control="score",
                                  f0_mode="none", fill_gaps=False,
                                  dur_decimals=2)
        except Exception as exc:
            bad.append("%s: %s" % (name, exc))
            continue
        a, b = meta_arrays(seg), meta_arrays(seg2)
        for key in ("phoneme", "note_type", "note_pitch"):
            if a[key] != b[key]:
                for i, (x, y) in enumerate(zip(a[key], b[key])):
                    if x != y:
                        bad.append("%s: %s[%d] %r != %r" % (name, key, i, x, y))
                        break
        if len(a["duration"]) != len(b["duration"]) or any(
                abs(x - y) > 0.006 for x, y in zip(a["duration"], b["duration"])):
            bad.append("%s: duration mismatch" % name)
        else:
            ok_files.append(name)
    report("V4", "PASS" if not bad else "FAIL",
           "meta→score→meta 往返在 %d 个官方示例上逐音一致（phoneme/type/pitch/duration）"
           % len(ok_files), {"ok": ok_files, "problems": bad[:10]})
    return {"ok": ok_files, "problems": bad}


# --------------------------------------------------------------------------- #
# V5 Mandarin coverage + polyphones
# --------------------------------------------------------------------------- #
# expected tokens use *citation* tones: the official meta tags 一 as zh_yi1 in
# every occurrence, so the model is trained on citation tones, not spoken sandhi
POLYPHONES = [
    ("为什么", ["wei4", "shen2", "me5"]),
    ("为了", ["wei4", "le5"]),
    ("以为", ["yi3", "wei2"]),
    ("你好", ["ni3", "hao3"]),
    ("长大", ["zhang3", "da4"]),
    ("长江", ["chang2", "jiang1"]),
    ("重要", ["zhong4", "yao4"]),
    ("重新", ["chong2", "xin1"]),
    ("得了", ["de2", "le5"]),
    ("好的", ["hao3", "de5"]),
    ("一只", ["yi1", "zhi1"]),
    ("一样", ["yi1", "yang4"]),
]


def check_mandarin(phones, bank):
    phoneset = set(phones)
    # (a) voicebank syllable coverage: presamp [VOWEL] index == what the
    # phonemizer can sing, so every one of them must map to a phoneset token
    try:
        import build_cvvc_prompt as cv
        _entries, vowels, _consonants = cv.load_bank(bank)
        syls = set(vowels)
    except Exception as exc:
        report("V5a", "WARN", "无法读取音源清单：%s" % exc, {})
        syls = set()
    # the bank spells ü as lv/lue/nue while the phoneset spells it lu:/lu:e/nu:e,
    # so every syllable has to be normalised before it can be looked up
    norm = {s: s2m._normalise_zh_syllable(s) for s in syls}
    respelled = sorted(s for s, n in norm.items() if s != n)
    missing = sorted(s for s, n in norm.items() if not any(
        ("zh_" + n) + str(tone) in phoneset for tone in (1, 2, 3, 4, 5)))
    if syls:
        report("V5a", "PASS" if not missing else "WARN",
               "音源 presamp 音节 %d 个 -> SoulX token 覆盖 %d/%d（%d 个需换拼写，如 %s）%s"
               % (len(syls), len(syls) - len(missing), len(syls), len(respelled),
                  ", ".join("%s->%s" % (s, norm[s]) for s in respelled[:3]),
                  "" if not missing else "；真缺 %s" % missing),
               {"syllables": len(syls), "respelled": len(respelled),
                "respelled_examples": {s: norm[s] for s in respelled[:8]},
                "missing": missing})

    # (b) polyphones: isolated char vs whole sentence, and citation vs spoken tone
    iso_bad, sent_bad, sandhi_diff = [], [], []
    for sentence, expect in POLYPHONES:
        got_sentence = [t[3:] for t in s2m.g2p_mandarin(list(sentence))]
        got_spoken = [t[3:] for t in s2m.g2p_mandarin(list(sentence), sandhi="spoken")]
        got_iso = []
        for ch in sentence:
            got_iso.extend(t[3:] for t in s2m.g2p_mandarin([ch]))
        if got_sentence != expect:
            sent_bad.append({"sentence": sentence, "expect": expect, "got": got_sentence})
        if got_iso != expect:
            iso_bad.append({"sentence": sentence, "expect": expect, "got": got_iso})
        if got_spoken != got_sentence:
            sandhi_diff.append({"sentence": sentence, "citation": got_sentence,
                                "spoken": got_spoken})
    report("V5b", "PASS" if not sent_bad else "WARN",
           "多音字（%d 例，本调约定）：整句上下文正确 %d/%d，逐字单独送 %d/%d —— %s；"
           "一/不 变调被归一化到本调的有 %d 例"
           % (len(POLYPHONES), len(POLYPHONES) - len(sent_bad), len(POLYPHONES),
              len(POLYPHONES) - len(iso_bad), len(POLYPHONES),
              "整句必须用于取调" if sent_bad != iso_bad else "两者一致",
              len(sandhi_diff)),
           {"sentence_failures": sent_bad, "isolated_failures": iso_bad,
            "sandhi_normalised": sandhi_diff})
    return {"missing": missing, "sentence_failures": sent_bad,
            "isolated_failures": iso_bad}


# --------------------------------------------------------------------------- #
# V5c Mandarin token reproduction on the official lyrics
# --------------------------------------------------------------------------- #
def check_mandarin_tokens(exdir):
    """Rebuild the official zh tokens from the official text with our own G2P.

    This is the real test of the Mandarin front end: `music.json` has 86 notes of
    real lyrics, so any polyphone, sandhi or neutral-tone mistake shows up here.
    """
    import difflib
    total = agree = 0
    diffs = []
    for name in ("zh_prompt", "zh_target", "music"):
        path = os.path.join(exdir, name + ".json")
        if not os.path.isfile(path):
            continue
        a = meta_arrays(load_json(path))
        if not a["text"]:
            continue
        chars = [(i, tx) for i, (tx, ph) in enumerate(zip(a["text"], a["phoneme"]))
                 if tx and tx != "<SP>" and len(tx) == 1 and s2m._HANZI_RE.fullmatch(tx)]
        if not chars:
            continue
        idx = [i for i, _ in chars]
        words = [tx for _, tx in chars]
        # continuation notes repeat the previous syllable: feed the unique sequence
        if len(words) != len(idx):
            continue
        got = s2m.g2p_mandarin(words)
        marks = "^"
        for i, tok, mine in zip(idx, words, got):
            official = a["phoneme"][i]
            total += 1
            if official == mine:
                agree += 1
            else:
                diffs.append({"file": name, "i": i, "char": tok,
                              "official": official, "ours": mine})
    report("V5c", "PASS" if not diffs else "WARN",
           "中文 token 复现：官方歌词 %d/%d 与我们自己的 G2P 完全一致%s"
           % (agree, total, "" if not diffs else "；%d 处不同，如 %s"
              % (len(diffs), ", ".join("%s %s→%s/%s" % (d["char"], d["official"],
                                                        d["ours"], d["file"]) for d in diffs[:3]))),
           {"agree": agree, "total": total, "differences": diffs[:15]})
    return {"agree": agree, "total": total, "differences": diffs}


# --------------------------------------------------------------------------- #
# V6 Cantonese producibility
# --------------------------------------------------------------------------- #
def check_cantonese(phones, exdir):
    phoneset = set(phones)
    path = os.path.join(exdir, "yue_target.json")
    if not os.path.isfile(path):
        report("V6", "WARN", "没有官方 yue_target.json", {})
        return {}
    seg = load_json(path)
    a = meta_arrays(seg)
    ref = [t for t in a["phoneme"] if t != "<SP>"]
    if s2m._cantonese_g2p() is None:
        report("V6", "WARN",
               "缺 ToJyutping（pip install ToJyutping），跳过粤语可复现性；"
               "官方示例 %d 个 token 已全部在 phone set 内" % len(ref),
               {"notes": len(ref)})
        return {"notes": len(ref), "backend": None}
    # the official file marks sustained syllables as extra type-3 notes; drop them
    # (and the matching repeated text) so both sides describe one syllable each
    keep = [i for i, ty in enumerate(a["note_type"]) if ty != 3]
    ref_seq = [a["phoneme"][i] for i in keep if a["phoneme"][i] != "<SP>"]
    chars = [a["text"][i] for i in keep
             if i < len(a["text"]) and len(a["text"][i]) == 1 and a["phoneme"][i] != "<SP>"]
    got = s2m.g2p_cantonese(chars) if chars else []
    mismatch = [{"i": i, "official": x, "ours": y}
                for i, (x, y) in enumerate(zip(ref_seq, got)) if x != y]
    if len(ref_seq) != len(got):
        mismatch.append({"length": [len(ref_seq), len(got)]})
    entering = [t for t in ref if re.fullmatch(r"yue_[a-z]+[ptk][1-6]", t)]
    entering_ok = sum(1 for t in entering if t in phoneset)
    report("V6", "PASS" if not mismatch else "WARN",
           "粤语：官方 %d 个音节中 %d 个可被 hanzi->jyutping+tone 复现"
           "（%d 处不同）；入声 %d 个全部在 phone set"
           % (len(ref_seq), len(ref_seq) - len(mismatch), len(mismatch), entering_ok),
           {"notes": len(ref_seq), "mismatch": mismatch[:12],
            "entering_tones": len(entering)})
    return {"backend": "ToJyutping", "notes": len(ref_seq),
            "mismatch": mismatch[:12], "entering": len(entering)}


# --------------------------------------------------------------------------- #
# V7 English producibility (CMUdict from OpenUtau's g2p pack)
# --------------------------------------------------------------------------- #
def load_cmudict(zip_path):
    if not os.path.isfile(zip_path):
        return None
    with zipfile.ZipFile(zip_path) as z:
        lines = z.read("dict.txt").decode("utf-8", errors="replace").splitlines()
    out = {}
    for line in lines:
        if line.startswith(";;;"):
            continue
        parts = line.split("  ")
        if len(parts) != 2:
            continue
        word, phones = parts[0].strip().lower(), parts[1].split()
        out.setdefault(word, phones)          # keep the first (usually 1) reading
    return out


def check_english(phones, exdir, cmudict_zip):
    phoneset = set(phones)
    cmu = load_cmudict(cmudict_zip)
    if cmu is None:
        report("V7", "WARN", "找不到 OpenUtau 的 g2p-arpabet 包（%s）" % cmudict_zip, {})
        return {}
    stats, unknown, mismatch = {}, [], []
    for name in ("en_prompt", "en_target"):
        path = os.path.join(exdir, name + ".json")
        if not os.path.isfile(path):
            continue
        a = meta_arrays(load_json(path))
        words = [w for w in a["text"] if w and w != "<SP>"]
        hit = 0
        for w in sorted(set(words)):
            key = re.sub(r"[^a-z']", "", w.lower())
            if key in cmu:
                hit += 1
            else:
                unknown.append({"file": name, "word": w})
        # phone-level: every official ARPA symbol must be producible by the dict
        official = set()
        for tok in a["phoneme"]:
            if tok.startswith("en_"):
                official.update(tok[3:].split("-"))
        producible = set()
        for phones_list in cmu.values():
            producible.update(phones_list)
        missing = sorted(p for p in official if p not in producible)
        stats[name] = {"words": len(set(words)), "in_dict": hit}
        if missing:
            mismatch.append({"file": name, "missing_phones": missing})
    # (b) token-level: does word -> CMUdict reproduce the official hyphen-joined token?
    agree, disagree = 0, []
    for name in ("en_prompt", "en_target"):
        path = os.path.join(exdir, name + ".json")
        if not os.path.isfile(path):
            continue
        a = meta_arrays(load_json(path))
        for tok, word in zip(a["phoneme"], a["text"] + [""] * len(a["phoneme"])):
            if not tok.startswith("en_") or not word:
                continue
            key = re.sub(r"[^a-z']", "", word.lower())
            phones_list = cmu.get(key)
            if not phones_list:
                continue
            mine = "en_" + "-".join(phones_list)
            if mine == tok:
                agree += 1
            else:
                disagree.append({"word": word, "official": tok, "cmudict": mine})
    total = agree + len(disagree)
    report("V7b", "PASS" if not disagree else "WARN",
           "英语 token 级复现：%d/%d 与官方完全一致（含重音位）%s"
           % (agree, total, "" if not disagree else "；%d 处不同，如 %s"
              % (len(disagree), disagree[:2])),
           {"agree": agree, "total": total, "differences": disagree[:10]})

    report("V7", "PASS" if not unknown and not mismatch else "WARN",
           "英语：官方示例词表 %s 覆盖；CMUdict（OpenUtau g2p-arpabet，%d 词）"
           "可产出官方全部 ARPA 符号=%s"
           % (", ".join("%s %d/%d" % (k, v["in_dict"], v["words"]) for k, v in stats.items()),
              len(cmu), not mismatch),
           {"files": stats, "unknown_words": unknown[:12],
            "missing_phones": mismatch})
    return {"files": stats, "unknown": unknown, "missing_phones": mismatch}


# --------------------------------------------------------------------------- #
# V8 supersegmental gap (tone / stress unavailable on the OpenUtau path)
# --------------------------------------------------------------------------- #
def check_gap(phones, exdir):
    """How wrong is a *guess* when tone/stress cannot be carried?

    The OpenUtau 13-arg protocol never passes the lyric, so on that path the tone
    (zh/yue) and the stress digit (en) are unknown.  This measures the cost of the
    two guess strategies actually available to us, against the official metas:

      * constant -- always use the sampler's tone_default (5) / stress 0;
      * majority -- per syllable base, use the tone that is most frequent in the
        phrase being sung (we do have the phrase's alias list).
    """
    phoneset = set(phones)
    detail = {}
    for name, prefix in (("music", "zh_"), ("yue_target", "yue_")):
        path = os.path.join(exdir, name + ".json")
        if not os.path.isfile(path):
            continue
        a = meta_arrays(load_json(path))
        toks = [t for t in a["phoneme"] if t != "<SP>"]
        if not toks:
            continue
        bases = [t[len(prefix):-1] for t in toks]
        official = [t[-1] for t in toks]
        const_tone = "5"
        const_wrong = sum(1 for o in official if o != const_tone)
        maj = Counter()
        for b, o in zip(bases, official):
            maj[(b, o)] += 1
        best_per_base = {}
        for (b, o), c in maj.items():
            if b not in best_per_base or c > maj[(b, best_per_base[b])]:
                best_per_base[b] = o
        maj_wrong = sum(1 for b, o in zip(bases, official)
                        if best_per_base.get(b, const_tone) != o)
        detail[name] = {
            "notes": len(toks),
            "constant_tone": const_tone,
            "constant_wrong": round(const_wrong / len(toks), 3),
            "majority_wrong": round(maj_wrong / len(toks), 3),
            "tone_hist": dict(sorted(Counter(official).items())),
        }
    path = os.path.join(exdir, "en_target.json")
    if os.path.isfile(path):
        a = meta_arrays(load_json(path))
        vow, wrong = 0, 0
        for tok in a["phoneme"]:
            if not tok.startswith("en_"):
                continue
            for part in tok[3:].split("-"):
                if re.fullmatch(r"[A-Z]+[012]", part):
                    vow += 1
                    if part[-1] != "0":
                        wrong += 1
        detail["en"] = {"vowels": vow,
                        "stress0_wrong": round(wrong / max(1, vow), 3)}
    zh, yue, en = detail.get("music", {}), detail.get("yue_target", {}), detail.get("en", {})
    report("V8", "WARN",
           "超音段缺口：恒猜声调 5 -> 中文 %.1f%% 错、粤语 %.1f%% 错（按音节取众数仍有 "
           "%.1f%% / %.1f%% 错）；英文恒猜重音 0 -> %.1f%% 元音会错。"
           "13 参协议不携带歌词，声调/重音必须新增通道"
           % (100 * zh.get("constant_wrong", 0), 100 * yue.get("constant_wrong", 0),
              100 * zh.get("majority_wrong", 0), 100 * yue.get("majority_wrong", 0),
              100 * en.get("stress0_wrong", 0)), detail)
    return detail


# --------------------------------------------------------------------------- #
def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phoneset", default=DEFAULT_PHONESET)
    ap.add_argument("--examples", default=DEFAULT_EXAMPLES)
    ap.add_argument("--bank", default=DEFAULT_BANK)
    ap.add_argument("--cmudict", default=DEFAULT_CMUDICT)
    ap.add_argument("--check", nargs="*", default=None,
                    help="subset, e.g. V1 V3 V8")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    phones = s2m.load_phoneset(args.phoneset)
    want = set(c.upper() for c in args.check) if args.check else None

    def on(cid):
        return want is None or cid[:2].upper() in want or cid.upper() in want

    print("Mureka-Sampler linguistic verification")
    print("  phoneset : %s (%d tokens)" % (os.path.relpath(args.phoneset, ROOT), len(phones)))
    print("  examples : %s" % os.path.relpath(args.examples, ROOT))
    if on("V1"):
        check_phoneset(phones)
    if on("V2"):
        check_official(phones, args.examples)
    if on("V3"):
        check_continuation(args.examples)
    if on("V4"):
        check_roundtrip(phones, args.examples)
    if on("V5"):
        check_mandarin(phones, args.bank)
    if on("V5C"):
        check_mandarin_tokens(args.examples)
    if on("V6"):
        check_cantonese(phones, args.examples)
    if on("V7"):
        check_english(phones, args.examples, args.cmudict)
    if on("V8"):
        check_gap(phones, args.examples)

    fails = [r for r in _results if r["status"] == "FAIL"]
    warns = [r for r in _results if r["status"] == "WARN"]
    print("\nsummary: %d pass, %d warn, %d fail" % (
        len(_results) - len(fails) - len(warns), len(warns), len(fails)))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(_results, f, ensure_ascii=False, indent=1)
        print("report: %s" % args.json)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
