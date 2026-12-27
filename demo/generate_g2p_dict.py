"""Generate the compact browser G2P dictionary.

Run from the repository root with a Python environment that has pypinyin
installed:

    python demo/generate_g2p_dict.py

The output contains single-character readings and a phrase subset whose
readings differ from the single-character defaults.  The phrase subset is
enough for common polyphones without shipping the full 400k-entry table.
"""

from __future__ import annotations

import json
from pathlib import Path

TONE_MARKS = {
    "ā": ("a", "1"), "á": ("a", "2"), "ǎ": ("a", "3"), "à": ("a", "4"),
    "ē": ("e", "1"), "é": ("e", "2"), "ě": ("e", "3"), "è": ("e", "4"),
    "ī": ("i", "1"), "í": ("i", "2"), "ǐ": ("i", "3"), "ì": ("i", "4"),
    "ō": ("o", "1"), "ó": ("o", "2"), "ǒ": ("o", "3"), "ò": ("o", "4"),
    "ū": ("u", "1"), "ú": ("u", "2"), "ǔ": ("u", "3"), "ù": ("u", "4"),
    "ǖ": ("v", "1"), "ǘ": ("v", "2"), "ǚ": ("v", "3"), "ǜ": ("v", "4"),
}


def tone_digit(pinyin: str) -> str:
    """Convert a tone-marked syllable such as ``nǐ`` to ``ni3``."""

    out = []
    tone = "5"
    for char in pinyin:
        if char in TONE_MARKS:
            base, tone = TONE_MARKS[char]
            out.append(base)
        else:
            out.append(char)
    return "".join(out) + tone


def main() -> None:
    from pypinyin_dict.pinyin_data.pinyin import pinyin_dict
    from pypinyin_dict.phrase_pinyin_data import large_pinyin

    large_pinyin.load()

    singles: dict[str, str] = {}
    for code, value in pinyin_dict.items():
        char = chr(code)
        if "\u4e00" <= char <= "\u9fff":
            singles[char] = tone_digit(value.split(",")[0])

    defaults = dict(singles)
    phrases: dict[str, list[str]] = {}
    for phrase, readings in large_pinyin.phrases_dict.items():
        if not (2 <= len(phrase) <= 4 and all("\u4e00" <= c <= "\u9fff" for c in phrase)):
            continue
        try:
            values = [item[0] for item in readings]
        except Exception:
            continue
        if len(values) != len(phrase):
            continue
        converted = [tone_digit(value) for value in values]
        if any(converted[i] != defaults.get(phrase[i]) for i in range(len(phrase))):
            phrases[phrase] = converted

    # Overrides used by misaki's ZHFrontend.  The first reading is what the
    # browser greedy matcher uses unless a longer phrase matches.
    singles["地"] = "de5"
    phrases.update(
        {
            "开户行": ["kai1", "hu4", "hang2"],
            "发卡行": ["fa4", "ka3", "hang2"],
            "放款行": ["fa4", "kuai3", "hang2"],
            "行号": ["hang2", "hao4"],
            "各地": ["ge4", "di4"],
            "为准": ["wei4", "zhu3"],
        }
    )

    out = Path(__file__).with_name("data") / "g2p_dict.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"singles": singles, "phrases": phrases}, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}: {len(singles)} singles, {len(phrases)} phrases, {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
