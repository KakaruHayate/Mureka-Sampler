#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Japanese mora -> SoulX-Singer phone tokens.

SoulX-Singer's phoneset has no Japanese: it knows `zh_*` (pinyin), `yue_*`
(jyutping) and `en_*` (ARPAbet with stress digits).  To sing Japanese we
therefore spell each mora with ARPAbet phones and emit the model's English
per-note syntax `en_<ph>-<ph>-...`, which `DataProcessor.preprocess` splits into
`en_ph`, `<SEP>`, `en_ph`, ... inside that note (`soulxsinger/utils/data_processor.py`).

The mapping is a deliberate approximation (see docs/phase2/jp-ja-notes.md):
vowels a/i/u/e/o -> AA1/IY1/UW1/EH1/OW1, consonants 1:1, っ duplicates the next
consonant, ー repeats the previous vowel, ん -> N, を -> OW1.
"""
import re

__all__ = ["VOWEL_PHONE", "MORA_TABLE", "mora_split", "mora_to_phones",
           "mora_to_token", "text_to_morae", "to_hiragana"]

# Japanese vowel -> ARPAbet (stress 1: every mora is a stressed nucleus here)
VOWEL_PHONE = {"a": "AA1", "i": "IY1", "u": "UW1", "e": "EH1", "o": "OW1"}

# kana -> romaji (only the syllables this bank / normal lyrics need; long tail
# entries are the usual loan-word digraphs).  The romaji is parsed into phones by
# `romaji_to_phones`, so `sha` -> SH + AA1 etc.
MORA_TABLE = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "ゐ": "i", "ゑ": "e", "を": "o", "ん": "n",
    "ゔ": "vu",
    # digraphs (拗音)
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "きぇ": "kye",
    "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho", "しぇ": "she",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo", "じぇ": "je",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "ちぇ": "che",
    "ぢゃ": "ja", "ぢゅ": "ju", "ぢょ": "jo",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo", "にぇ": "nye",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo", "ひぇ": "hye",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo", "びぇ": "bye",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo", "ぴぇ": "pye",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo", "みぇ": "mye",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo", "りぇ": "rye",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "ふゅ": "fyu",
    "てぃ": "ti", "てゅ": "tyu", "でぃ": "di", "でゅ": "dyu",
    "とぅ": "tu", "どぅ": "du", "つぁ": "tsa", "つぃ": "tsi",
    "つぇ": "tse", "つぉ": "tso",
    "うぃ": "wi", "うぇ": "we", "うぉ": "wo", "いぇ": "ye",
    "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo",
    "すぃ": "si", "ずぃ": "zi", "ずぇ": "tse", "くぁ": "kwa",
    "くぃ": "kwi", "くぇ": "kwe", "くぉ": "kwo", "ぐぁ": "gwa",
    "ぐぃ": "gwi", "ぐぇ": "gwe", "ぐぉ": "gwo",
}

# romaji consonant cluster -> phones
_CONS = {
    "k": ["K"], "ky": ["K", "Y"], "g": ["G"], "gy": ["G", "Y"],
    "s": ["S"], "sh": ["SH"], "sy": ["SH"], "z": ["Z"], "zy": ["JH"],
    "j": ["JH"], "jy": ["JH"],
    "t": ["T"], "ch": ["CH"], "ty": ["CH"], "ts": ["T", "S"],
    "d": ["D"], "dy": ["JH"], "dh": ["D"],
    "n": ["N"], "ny": ["N", "Y"],
    "h": ["HH"], "hy": ["HH", "Y"],
    "f": ["F"], "fy": ["F", "Y"],
    "b": ["B"], "by": ["B", "Y"],
    "p": ["P"], "py": ["P", "Y"],
    "m": ["M"], "my": ["M", "Y"],
    "y": ["Y"], "r": ["R"], "ry": ["R", "Y"],
    "w": ["W"], "v": ["V"],
}

_VOWEL_RE = re.compile(r"^(.*?)([aiueo])$")

_SPECIAL = {"っ": "Q", "ッ": "Q", "ー": "-", "": ""}


def _kata_to_hira(s):
    out = []
    for ch in s:
        o = ord(ch)
        if 0x30A1 <= o <= 0x30F6:      # katakana -> hiragana
            out.append(chr(o - 0x60))
        elif ch == "ー":
            out.append("ー")
        else:
            out.append(ch)
    return "".join(out)


def to_hiragana(s):
    """Normalize katakana to hiragana (keeps ー and non-kana as-is)."""
    return _kata_to_hira(s)


def mora_split(hira):
    """Split a hiragana string into morae (small kana / っ / ー handled)."""
    hira = to_hiragana(hira)
    out = []
    i = 0
    small = set("ゃゅょぁぃぅぇぉゎ")
    while i < len(hira):
        ch = hira[i]
        if ch in small and out:
            out[-1] += ch
            i += 1
            continue
        if ch in "っーん":
            out.append(ch)
            i += 1
            continue
        if i + 1 < len(hira) and hira[i + 1] in small:
            out.append(hira[i:i + 2])
            i += 2
            continue
        out.append(ch)
        i += 1
    return out


def romaji_to_phones(romaji):
    """'kya' -> ['K', 'Y', 'AA1']; 'n' -> ['N']; 'a' -> ['AA1']."""
    if romaji == "n":
        return ["N"]
    m = _VOWEL_RE.match(romaji)
    if not m:
        return []
    cons, vow = m.group(1), m.group(2)
    if not cons:
        return [VOWEL_PHONE[vow]]
    phones = list(_CONS.get(cons, []))
    if not phones:
        # unknown cluster: spell it letter by letter so nothing is silently lost
        for c in cons:
            phones.extend(_CONS.get(c, []))
    return phones + [VOWEL_PHONE[vow]]


def mora_to_phones(mora, prev_phones=None, next_mora=None):
    """Phones for one mora; handles っ (geminate) and ー (lengthen)."""
    h = mora
    if h == "っ":
        nxt = MORA_TABLE.get(to_hiragana(next_mora or "")) if next_mora else None
        if nxt:
            ps = romaji_to_phones(nxt)
            cons = [p for p in ps if not p.endswith(("0", "1", "2"))]
            if cons:
                return [cons[0]]
        return []
    if h == "ー":
        if prev_phones:
            for p in reversed(prev_phones):
                if p.endswith(("0", "1", "2")):
                    return [p]
                return [p]
        return []
    rj = MORA_TABLE.get(to_hiragana(h))
    if rj is None:
        return []
    return romaji_to_phones(rj)


def mora_to_token(mora, prev_phones=None, next_mora=None):
    """One mora -> model token ('en_K-AA1'), or '' when the mora is unvoiced."""
    ps = mora_to_phones(mora, prev_phones, next_mora)
    if not ps:
        return ""
    return "en_" + "-".join(ps)


def text_to_morae(text, reading=None):
    """Japanese text -> list of morae with their phones.

    `reading` (hiragana/katakana) is used when the surface form has kanji.
    Returns [dict(mora=..., phones=[...], token='en_...')].
    """
    src = reading if reading else text
    ms = mora_split(src)
    out = []
    prev = None
    for i, m in enumerate(ms):
        nxt = ms[i + 1] if i + 1 < len(ms) else None
        ps = mora_to_phones(m, prev, nxt)
        out.append(dict(mora=m, phones=ps,
                        token=("en_" + "-".join(ps)) if ps else ""))
        if ps:
            prev = ps
    return out


if __name__ == "__main__":
    tests = ["あかり", "がっこう", "きょう", "しゃしん", "コーヒー", "んま",
             "ふぁんたじー", "ちゃいむ", "つき", "らーめん"]
    for t in tests:
        ms = text_to_morae(t)
        print(t, "->", [(m["mora"], m["token"]) for m in ms])
