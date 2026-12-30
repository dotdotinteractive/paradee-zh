"""Lightweight English-span G2P for mixed Chinese/English text.

misaki's zh frontend routes Latin-letter spans to ``en_callable``; the
stock ``misaki.en`` needs spacy (C extensions — a dead end under Pyodide)
plus num2words. This module reads the same Kokoro lexicons misaki ships
(``us_gold``/``us_silver`` JSON — pure data, zero new dependencies) so the
CLI, the browser demo and the desktop worker all speak English inside
Mandarin text through one code path.

Token resolution, in order:
1. exact key — acronyms the lexicon knows natively (``AI`` → "ay-eye");
2. case-folded word lookup (``Machine`` → ``machine``);
3. hyphen-removed (``e-mail`` → ``email``);
4. hyphen split, parts kept (``well-known`` → well + known);
5. all-caps 2–6 letter tokens spelled via the uppercase letter-name
   entries (``GPU`` → jee + pee + yoo);
6. otherwise the token is dropped — a skipped unknown word is kinder
   than a mangled one, and the span degrades to the old silent behaviour.

Speakability invariant: entries whose phonemes contain a character outside
the model's ``config.json`` vocab are filtered at load time (a no-op for
the shipped lexicons — 0 of ~183k entries drop today — but it holds even
if misaki's alphabet ever changes). Lexicons load lazily on the first
English span, so pure-Chinese runs pay nothing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# Silver first, gold overwrites (gold is the curated layer).
_LEXICON_FILES = ("us_silver.json", "us_gold.json")
_ACRONYM_RE = re.compile(r"^[A-Z]{2,6}$")

# Cache slots are _*-cache: a same-named def would shadow the variable and
# make the `is None` guard always false (a function is never None).
_lexicon_cache: dict[str, str] | None = None
_vocab_cache: set[str] | None = None


def _vocab() -> set[str]:
    global _vocab_cache
    if _vocab_cache is None:
        config = Path(__file__).with_name("config.json")
        with config.open(encoding="utf-8") as fh:
            _vocab_cache = set(json.load(fh)["vocab"])
    return _vocab_cache


def _reading(value) -> str | None:
    """Gold entries are phoneme strings or {DEFAULT, POS...} dicts; the
    DEFAULT reading is the one to use (no POS context at span level)."""
    if isinstance(value, str):
        return value or None
    if isinstance(value, dict):
        default = value.get("DEFAULT")
        if isinstance(default, str) and default:
            return default
    return None


def _lexicon() -> dict[str, str]:
    global _lexicon_cache
    if _lexicon_cache is None:
        merged: dict[str, str] = {}
        vocab = _vocab()
        try:
            from importlib.resources import files

            base = files("misaki") / "data"
        except Exception:  # pragma: no cover — packaging surprises degrade, not crash
            base = None
        if base is not None:
            for name in _LEXICON_FILES:
                try:
                    payload = json.loads((base / name).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                for word, value in payload.items():
                    reading = _reading(value)
                    if reading is None:
                        continue
                    if any(c not in vocab and not c.isspace() for c in reading):
                        continue  # unspeakable with this model — drop the entry
                    merged[word] = reading
        _lexicon_cache = merged
    return _lexicon_cache


def _spell(token: str) -> str | None:
    """Letter-name spelling for unknown all-caps acronyms; None when any
    letter lacks an entry (dropping beats a half-spelled acronym)."""
    lex = _lexicon()
    parts = []
    for char in token:
        reading = lex.get(char)
        if not reading:
            return None
        parts.append(reading)
    return " ".join(parts)


def _token_reading(token: str) -> str | None:
    lex = _lexicon()
    reading = lex.get(token)
    if reading:
        return reading
    reading = lex.get(token.lower())
    if reading:
        return reading
    if "-" in token:
        unhyphenated = token.replace("-", "")
        reading = lex.get(unhyphenated) or lex.get(unhyphenated.lower())
        if reading:
            return reading
        parts = [p for p in token.split("-") if p]
        if parts:
            readings = [_token_reading(p) for p in parts]
            if all(readings):
                return " ".join(readings)
    if _ACRONYM_RE.match(token):
        return _spell(token)
    return None


def en_to_phonemes(span: str) -> str:
    """Resolve one Latin-letter span — the en_callable contract misaki's
    zh frontend calls with the raw span text. Unknown words drop; the
    returned string keeps misaki's space-joined phoneme style."""
    readings = []
    for token in span.split():
        reading = _token_reading(token)
        if reading:
            readings.append(reading)
    return " ".join(readings)


def preload() -> None:
    """Force both lazy caches to load now.

    Consumers that take a Memory Snapshot (the desktop worker) need this:
    a snapshot carries the Python heap but not the MEMFS files that package
    loading extracted, so on a restore the first English span would hit
    FileNotFoundError reading config.json / the lexicon JSONs. Preloading
    during the snapshot-time warm-up puts the data in the heap, where the
    snapshot can carry it. Pure-CLI and browser runs never call this —
    lazy loading keeps them free of the load cost.
    """
    _vocab()
    _lexicon()