"""Text-to-phoneme frontend: misaki ZHG2P + the curated polyphone overrides
+ the lexicon-backed English-span resolver for mixed text (en_span).

Kept dependency-light — ``misaki`` (and the jieba/pypinyin layer behind it)
are imported lazily — so one module backs every consumer:

* the CLI and tests: ``paradee_zh.Paradee`` delegates here (see tts.py),
* the desktop worker and the browser demo: both do
  ``from paradee_zh import phonemize`` after loading the wheel through
  Pyodide, where numpy/onnxruntime are absent.

The ordering contract lives here and nowhere else: ``ZHG2P()`` construction
runs ``large_pinyin.load()``, which overwrites phrase entries, so
``apply_overrides()`` must run *after* construction (see
polyphone_overrides.py for the table itself).
"""

from __future__ import annotations

_g2p = None


def frontend():
    """Return the constructed ZHG2P frontend with overrides applied (cached)."""
    global _g2p
    if _g2p is None:
        from misaki import zh

        # English spans inside Mandarin text resolve through the bundled
        # Kokoro lexicons (en_span) instead of misaki.en's spacy stack —
        # without an en_callable the frontend marks them ❓ and the model
        # silently drops them.
        from .en_span import en_to_phonemes

        _g2p = zh.ZHG2P(version="1.1", en_callable=en_to_phonemes)
        from .polyphone_overrides import apply_overrides

        apply_overrides()
    return _g2p


def phonemize(text: str) -> str:
    """Return the Paradee-ZH phoneme string (Bopomofo + tone digits) for one
    text part.

    Sentence splitting and the 512-phoneme chunking belong to the callers —
    the JS sides (demo page, desktop worker) own them today.
    """
    return frontend()(text)[0]


def warmup() -> None:
    """Snapshot-complete warm-up: run the frontend once and preload the
    English-span caches.

    The desktop worker takes a Memory Snapshot after its warm-up; the
    snapshot carries the Python heap (frontend state, jieba dictionary,
    lexicon dicts) but not the MEMFS files package loading extracted, so
    every runtime data read must happen *before* the snapshot is taken.
    Browser/CLI consumers warm up with plain ``phonemize`` instead — they
    keep the filesystem and gain nothing from the preload.
    """
    phonemize("你好")
    from .en_span import preload

    preload()