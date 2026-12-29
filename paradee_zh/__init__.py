"""paradee-zh: Mandarin Paradee text-to-speech.

The G2P frontend (``phonemize``) imports light — misaki and the
jieba/pypinyin layer stay lazy — so Pyodide consumers (desktop worker,
browser demo) can ``from paradee_zh import phonemize`` without
numpy/onnxruntime being installed. The inference surface (``Paradee``,
``SAMPLE_RATE``, ``MAX_PHONEMES``) resolves lazily from ``tts.py`` via
PEP 562, keeping the plain ``import paradee_zh`` cheap for those consumers
while preserving the eager ``from paradee_zh import Paradee`` for the CLI
and tests.
"""

from __future__ import annotations

from typing import Any

from .g2p import phonemize

__all__ = ["MAX_PHONEMES", "SAMPLE_RATE", "Paradee", "phonemize", "__version__"]

__version__ = "1.0.1"

_LAZY_INFERENCE_ATTRS = ("MAX_PHONEMES", "SAMPLE_RATE", "Paradee")


def __getattr__(name: str) -> Any:
    if name in _LAZY_INFERENCE_ATTRS:
        from . import tts

        return getattr(tts, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")