"""Curated polyphone / modern-compound overrides for the misaki ZH frontend.

``pypinyin_dict`` (the ``large_pinyin`` phrase dictionary misaki loads) is a
static snapshot.  It can miss recent compounds -- ``空气炸锅`` (air fryer) is
absent -- or carry a non-frying reading for a segment that jieba splits off
(``炸锅`` -> ``zhà guō``, the "oil splatters" sense).  When that happens the
frontend falls back to the single-char default (``炸`` -> ``zhà``) and the
model faithfully synthesizes the wrong tone, because it is phoneme-driven and
cannot re-disambiguate from context.

These overrides are registered with jieba's user dictionary (so segmentation
keeps the word intact) and pypinyin's phrase dictionary (so the reading is the
frying sense) before phonemization.

To add a word, append an entry mapping the word to one tone-numbered pinyin
syllable per character::

    "空气炸锅": ["kong1", "qi4", "zha2", "guo1"],
"""

from __future__ import annotations

# word -> per-character pinyin readings (tone numbers, e.g. "zha2").
POLYPHONE_OVERRIDES: dict[str, list[str]] = {
    "空气炸锅": ["kong1", "qi4", "zha2", "guo1"],
}

_applied = False


def apply_overrides() -> None:
    """Register :data:`POLYPHONE_OVERRIDES` with jieba + pypinyin (idempotent).

    Both dictionaries are global, so this is safe to call once per process;
    repeat calls are no-ops.  Call it before constructing ``ZHG2P`` or before
    phonemizing -- either order works because ``load_phrases_dict`` merges.
    """

    global _applied
    if _applied or not POLYPHONE_OVERRIDES:
        return
    _applied = True

    import jieba
    from pypinyin import load_phrases_dict

    for word, readings in POLYPHONE_OVERRIDES.items():
        # Keep the whole compound as one token so pypinyin looks up the phrase
        # instead of falling back to per-character defaults.
        jieba.add_word(word, freq=1_000_000)
        # pypinyin phrase-dict format: one single-reading list per character.
        load_phrases_dict({word: [[reading] for reading in readings]})