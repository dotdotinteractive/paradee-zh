"""Text-to-phoneme frontend: misaki ZHG2P + the curated polyphone overrides.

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

        _g2p = zh.ZHG2P(version="1.1")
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