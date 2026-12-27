"""Build ``tests/polybench_gold.json`` — a curated PolyBench regression fixture.

PolyBench (github.com/Chunhui-Lu/PolyBench) is a Mandarin polyphone benchmark
whose gold pinyin is annotated inline as ``CHAR{pinyin}`` (the braces FOLLOW the
annotated character). The sentences are DeepSeek-generated and the pinyin labels
were produced by Qwen3-Omni, then hand-verified against 《现代汉语词典》/汉典 for
the rows kept here. This script re-runs the *reading-selection* layer — misaki's
ZHFrontend pypinyin config (large_pinyin + phrases) + jieba.posseg segmentation
+ ``lazy_pinyin`` TONE3, with :func:`paradee_zh.polyphone_overrides.apply_overrides`
applied — over every annotation and keeps the rows where our reading agrees with
the gold. That agreement set is the regression gate: it pins the polyphone
readings the frontend gets right (and, after a new override is added, the row
that motivated it), so a future edit that flips a reading goes red.

The fixture is a committed snapshot. The PolyBench TSVs themselves are *not*
packaged (they live in the gitignored ``tmp/polybench_audit/data`` scratch dir,
like the CPP g2pM and danielwei0214 audits). Regenerate with::

    python3 -I evaluation/build_polybench_gold.py [data_dir] [--max-focus N]

where ``data_dir`` holds ``Main.txt`` / ``DictWords.txt`` / ``ALLinONE.txt``
(default ``tmp/polybench_audit/data``).

Policy (keeps the fixture comprehensive on the gaps but bounded):
  * FOCUS chars — the polyphones the audit surfaced (see ``FOCUS_CHARS``) —
    contribute every passing row up to ``--max-focus`` per char, so the fixture
    is dense on exactly the readings we curate.
  * Everything else contributes at most one row per distinct ``(char, reading)``
    pair (``--max-other``), broad coverage of the correct-reading space without
    shipping all ~8k passing annotations.
  * Failing rows (our reading != gold) are reported, never shipped: they are
    either label errors, deferred/dialectal rows, or a gap a pin has not covered
    yet. The report groups them by char so the next audit round can triage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Trigger misaki's pypinyin config (large_pinyin + phrases_dict + 地 override),
# then layer our curated overrides on top — the same order the demo and the
# CPP/PolyBench audit scripts use.
from misaki.zh_frontend import ZHFrontend
from paradee_zh.polyphone_overrides import SOLO_OVERRIDES, apply_overrides

import jieba.posseg as psg
from pypinyin import Style, lazy_pinyin

ZHFrontend()
apply_overrides()

# --- tone-marked -> TONE3 (v for ü, 5 for neutral), identical to audit.py -----
# pypinyin TONE3 = base syllable (no mark) + tone digit appended at the END.
_BASE = {
    "ā": "a", "á": "a", "ǎ": "a", "à": "a",
    "ē": "e", "é": "e", "ě": "e", "è": "e",
    "ī": "i", "í": "i", "ǐ": "i", "ì": "i",
    "ō": "o", "ó": "o", "ǒ": "o", "ò": "o",
    "ū": "u", "ú": "u", "ǔ": "u", "ù": "u",
    "ǖ": "v", "ǘ": "v", "ǚ": "v", "ǜ": "v",
    "ü": "v", "Ü": "v",
}
_TONE_OF = {
    "ā": "1", "á": "2", "ǎ": "3", "à": "4",
    "ē": "1", "é": "2", "ě": "3", "è": "4",
    "ī": "1", "í": "2", "ǐ": "3", "ì": "4",
    "ō": "1", "ó": "2", "ǒ": "3", "ò": "4",
    "ū": "1", "ú": "2", "ǔ": "3", "ù": "4",
    "ǖ": "1", "ǘ": "2", "ǚ": "3", "ǜ": "4",
}


def to_tone3(syl: str) -> str | None:
    s = syl.strip().lower()
    if not s:
        return None
    out: list[str] = []
    tone = ""
    for ch in s:
        if ch in _BASE:
            out.append(_BASE[ch])
            if ch in _TONE_OF:
                tone = _TONE_OF[ch]
        else:
            out.append(ch)
    return "".join(out) + (tone if tone else "5")


def char_readings(sentence: str) -> list[str]:
    """Per-char pinyin+TONE3 (neutral=5), mirroring ZHFrontend.__call__."""
    out: list[str] = []
    for word, _pos in psg.lcut(sentence):
        pys = lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True)
        if len(pys) != len(word):
            pys = [
                lazy_pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True)[0]
                if lazy_pinyin(ch, style=Style.TONE3)
                else ch
                for ch in word
            ]
        out.extend(pys)
    return out


def parse_annotations(sent: str) -> tuple[str, dict[int, str]]:
    """Walk ``sent``, return (clean, gold) where gold maps clean_index -> tone-marked
    syllable. The braces FOLLOW the char they annotate (CHAR{pinyin})."""
    clean_chars: list[str] = []
    gold: dict[int, str] = {}
    i = 0
    n = len(sent)
    while i < n:
        ch = sent[i]
        clean_chars.append(ch)
        ci = len(clean_chars) - 1
        if i + 1 < n and sent[i + 1] == "{":
            j = sent.find("}", i + 1)
            if j != -1:
                gold[ci] = sent[i + 2: j]
                i = j + 1
                continue
        i += 1
    return "".join(clean_chars), gold


# Polyphones the PolyBench audit surfaced (mismatches our reading layer got
# wrong, verified against 现汉/汉典 and pinned this round in
# polyphone_overrides.py). The fixture is dense on these. Refined each audit
# round: the first round's chars above, the codex (gpt-6.2-sol) round's chars
# below (FOCUS_CHARS_CODEX), unioned with the SOLO_OVERRIDES single-char
# flips (the defaults we reorder; PolyBench surfaces gaps for several of
# them too).
FOCUS_CHARS: set[str] = set(
    "了干行和着上落转蒙场冲数相把卷差散磨过闷片为绷搂扎长朴夫当得垛糊家"
)

# Codex independent audit (gpt-6.2-sol) round — the additional PolyBench
# chars whose readings were verified against 《现代汉语词典》(7th ed.) and
# pinned in the codex block of polyphone_overrides.py. Three bare-word pins
# that collided with dual-sense 现汉7 entries (发蒙/血晕/浆糊) were resolved
# as sense-specific phrase pins (发蒙读物/产后血晕) or left to the layer;
# the chars stay focused because the surrounding pins (欺上蒙下/蒙蒙亮,
# 取得/必得, 倒茶 …) are real gaps.
FOCUS_CHARS_CODEX: set[str] = set(
    "丁与中乐事仆价传伯作供侥侯倒倔倡冠分切划刨券削剿劈卜卡参句叨召号吧员呢"
    "咳咽哄哈哩啰喝喳嘀囊囤圈地坊堡处头夹奔好姥子宿将尽尾屏属岗帖应弹强悄扇"
    "扒折抡抹担拉拓拧挑挣掺撒撮擂斗晃晕曲更曾术杆杠栅桔椅楷槛模殷没泡泥济涌"
    "涨淋溜澄瀑炮熬燕爪父率王琢瓦畜瘩的禅种空笼答簸累结给绰综绿缉耙肋肖肚脯"
    "膀膏舍色艾芦茄荫菲葛蔓藏蜡血衰褪见觉角论调贾车载辟还适逮遂那都里重量钢"
    "钥钻镐降陶露靡骨"
)

ATTRIBUTION = (
    "Curated subset of PolyBench (github.com/Chunhui-Lu/PolyBench), a Mandarin "
    "polyphone-sentence benchmark. Sentences are DeepSeek-generated; inline "
    "{pinyin} gold labels were produced by Qwen3-Omni and hand-verified against "
    "《现代汉语词典》(7th ed.) / 汉典 / 普通话异读词审音表 for the rows kept here. "
    "PolyBench ships no LICENSE file; this repo curates and re-states the "
    "per-sentence gold readings as a regression gate (see ATTRIBUTION.md)."
)


def _read_tsv(path: Path, n_cols: int) -> list[list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) == n_cols:
            rows.append(cols)
    return rows


def _datasets(data_dir: Path):
    """Yield (source, category, annotated_sentence) for every PolyBench row."""
    main = data_dir / "Main.txt"
    if main.exists():
        # row: Polyphone, Pinyin, Meaning, Word, Sentence, Category
        for r in _read_tsv(main, 6):
            yield "Main", r[5], r[4]
    dw = data_dir / "DictWords.txt"
    if dw.exists():
        # row: Character, Pronunciation, Word, Word w/ Pinyin, Meaning, Category
        for r in _read_tsv(dw, 6):
            yield "DictWords", r[5], r[3]
    ao = data_dir / "ALLinONE.txt"
    if ao.exists():
        # row: Char, Sentence
        for r in _read_tsv(ao, 2):
            yield "ALLinONE", "allinone", r[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data_dir", nargs="?", default=None,
                    help="dir with Main.txt/DictWords.txt/ALLinONE.txt "
                         "(default tmp/polybench_audit/data)")
    ap.add_argument("--out", default=None,
                    help="fixture path (default tests/polybench_gold.json)")
    ap.add_argument("--max-focus", type=int, default=12,
                    help="max passing rows per FOCUS char")
    ap.add_argument("--max-other", type=int, default=1,
                    help="max rows per distinct (char, reading) outside focus")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    data_dir = Path(args.data_dir) if args.data_dir else repo / "tmp/polybench_audit/data"
    out_path = Path(args.out) if args.out else repo / "tests/polybench_gold.json"
    if not data_dir.exists():
        print(f"!! data dir not found: {data_dir}", file=sys.stderr)
        return 2

    # focus = curated gap chars, unioned with the solo-flipped chars (the
    # single-char defaults we reorder; PolyBench surfaces gaps for several of
    # them too). The multi-char override words are covered by
    # test_polyphone_overrides.py + the regression sample, so their (sometimes
    # non-polyphone) characters are deliberately not densified here.
    focus = set(FOCUS_CHARS) | set(FOCUS_CHARS_CODEX) | set(SOLO_OVERRIDES)

    seen_pass_other: set[tuple[str, str]] = set()
    focus_count: dict[str, int] = defaultdict(int)
    other_count: dict[tuple[str, str], int] = defaultdict(int)
    rows: list[dict] = []
    fails: list[tuple] = []
    n_ann = n_pass = n_fail = 0

    for source, cat, annotated in _datasets(data_dir):
        try:
            clean, gold = parse_annotations(annotated)
        except Exception:
            continue
        if not clean or not gold:
            continue
        readings = char_readings(clean)
        for ci, gold_marked in gold.items():
            if ci >= len(readings):
                continue
            g = to_tone3(gold_marked)
            if g is None:
                continue
            g = g.replace("u:", "v").replace("ü", "v")
            got = readings[ci].strip().lower()
            n_ann += 1
            ch = clean[ci]
            if got != g:
                n_fail += 1
                fails.append((source, cat, ch, got, g, gold_marked, clean))
                continue
            n_pass += 1
            if ch in focus:
                if focus_count[ch] < args.max_focus:
                    focus_count[ch] += 1
                    rows.append({"s": clean, "i": ci, "c": ch, "g": g,
                                 "src": source, "kind": "focus"})
            else:
                key = (ch, g)
                if other_count[key] < args.max_other:
                    other_count[key] += 1
                    rows.append({"s": clean, "i": ci, "c": ch, "g": g,
                                 "src": source, "kind": "regression"})

    fixture = {
        "attribution": ATTRIBUTION,
        "note": ("Rows where the reading-selection layer agrees with the PolyBench "
                 "gold. 'focus' = a polyphone the audit surfaced (dense coverage); "
                 "'regression' = one row per distinct (char, reading) elsewhere. "
                 "Regenerate: python3 -I evaluation/build_polybench_gold.py"),
        "rows": rows,
    }
    out_path.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")

    # --- report ---
    print(f"PolyBench fixture -> {out_path}")
    print(f"  annotations scanned : {n_ann}")
    print(f"  pass (our==gold)    : {n_pass}")
    print(f"  fail (our!=gold)    : {n_fail}")
    print(f"  fixture rows        : {len(rows)} "
          f"(focus {sum(1 for r in rows if r['kind']=='focus')}, "
          f"regression {sum(1 for r in rows if r['kind']=='regression')})")
    by_char: dict[str, list] = defaultdict(list)
    for source, cat, ch, got, g, gm, clean in fails:
        by_char[ch].append((got, g, cat, clean))
    print(f"  failing chars       : {len(by_char)} (top by count)")
    for ch in sorted(by_char, key=lambda c: -len(by_char[c]))[:30]:
        golds = sorted({g for _, g, _, _ in by_char[ch]})
        print(f"    {ch} x{len(by_char[ch])}  golds={golds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())