"""Mandarin inference for the paradee-zh ONNX model.

The model expects phoneme IDs from ``hexgrad/Kokoro-82M-v1.1-zh``.  Text is
converted with misaki's ``ZHG2P(version="1.1")`` frontend, which emits
Bopomofo plus tone digits (and a small set of legacy symbols).
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import onnxruntime as ort

from .zh_sentence_split import sentence_parts

SAMPLE_RATE = 24_000
MAX_PHONEMES = 512
_RELEASE_TAG = "v1.0.0"
_RELEASE_BASE = f"https://github.com/dotdotinteractive/paradee-zh/releases/download/{_RELEASE_TAG}"

_MODELS = {
    "hybrid": (
        "paradee_int8_hybrid.onnx",
        "7e8dd7dcaf4293a9fc39685d5199f6c1e583d779c414e219a455ebbf1c943b7b",
    ),
    "fp32": (
        "paradee.onnx",
        "97bd0c2b605c37b243952df0118c381d410ddc220133c674e2e5e32f85e0b537",
    ),
    "int8": (
        "paradee_int8.onnx",
        "2ec15fa2f9d8643f3fef29db9b631793a409f99d1e69a93ae3ebea3a3afc7e73",
    ),
}


def phoneme_chunks(phonemes: str, max_phonemes: int = MAX_PHONEMES) -> Iterator[str]:
    """Yield phoneme strings of at most ``max_phonemes`` characters.

    Prefer a space boundary when one fits.  Hard-cut otherwise.  This mirrors
    the chunking behaviour expected by the unit tests and keeps every chunk
    below the model's context limit.
    """

    if max_phonemes <= 0:
        raise ValueError("max_phonemes must be positive")
    remaining = phonemes
    while remaining:
        if len(remaining) <= max_phonemes:
            yield remaining
            return
        cut = remaining[:max_phonemes]
        idx = cut.rfind(" ")
        if idx > 0:
            yield cut[:idx]
            remaining = remaining[idx + 1 :].lstrip(" ")
        else:
            yield cut
            remaining = remaining[max_phonemes:]


class Paradee:
    """Single-voice Mandarin Paradee model.

    Parameters
    ----------
    model_path:
        Local ``.onnx`` file.  When omitted, the selected precision is
        downloaded once from the GitHub release and cached under
        ``$PARADEE_ZH_CACHE`` or ``~/.cache/paradee-zh``.
    precision:
        ``"hybrid"`` (default, duration-preserving hybrid int8), ``"fp32"``,
        or ``"int8"`` (plain int8).
    threads:
        Intra-op ONNX Runtime threads.
    """

    def __init__(self, model_path: str | Path | None = None, *, precision: str = "hybrid", threads: int = 4):
        if precision not in _MODELS:
            raise ValueError(f"unknown precision {precision!r}; expected one of {sorted(_MODELS)}")
        self.precision = precision
        self.threads = int(threads)
        self.model_path = Path(model_path) if model_path is not None else self._download_model(precision)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        self._vocab = self._load_vocab()
        self._g2p = None
        self._session = None
        self._duration_session = None
        self._has_voice_input = None

    @staticmethod
    def _load_vocab() -> dict[str, int]:
        config = Path(__file__).with_name("config.json")
        with config.open(encoding="utf-8") as fh:
            return json.load(fh)["vocab"]

    @staticmethod
    def _download_model(precision: str) -> Path:
        filename, expected_sha256 = _MODELS[precision]
        cache_root = Path(os.environ.get("PARADEE_ZH_CACHE") or (Path.home() / ".cache" / "paradee-zh"))
        cache_root.mkdir(parents=True, exist_ok=True)
        path = cache_root / filename
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256:
            return path
        url = f"{_RELEASE_BASE}/{filename}"
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with urllib.request.urlopen(url) as response, tmp_path.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        actual = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        if actual != expected_sha256:
            tmp_path.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {filename}: expected {expected_sha256}, got {actual}")
        tmp_path.replace(path)
        return path

    @property
    def _ort_session(self) -> ort.InferenceSession:
        if self._session is None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(str(self.model_path), options, providers=["CPUExecutionProvider"])
            self._has_voice_input = any(inp.name == "voice" for inp in self._session.get_inputs())
        return self._session

    def _get_duration_session(self) -> ort.InferenceSession:
        """Return an ONNX Runtime session that also exposes phoneme durations.

        The shipped graph only declares ``waveform`` as a graph output.  The
        duration values are produced by the first ``Clip`` node; adding that
        intermediate as a second output does not change the computation.
        """

        if self._duration_session is None:
            import onnx
            from onnx import TensorProto, helper

            model = onnx.load(str(self.model_path))
            if not any(output.name == "/Clip_output_0" for output in model.graph.output):
                model.graph.output.append(
                    helper.make_tensor_value_info("/Clip_output_0", TensorProto.FLOAT, ["batch", "tokens"])
                )
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            self._duration_session = ort.InferenceSession(
                model.SerializeToString(), options, providers=["CPUExecutionProvider"]
            )
        return self._duration_session

    def _g2p_instance(self):
        if self._g2p is None:
            from misaki import zh

            self._g2p = zh.ZHG2P(version="1.1")
            # Layer curated overrides on top of the (now fully initialized)
            # misaki frontend so they win over any large_pinyin entry.
            from .polyphone_overrides import apply_overrides

            apply_overrides()
        return self._g2p

    def phonemize(self, text: str) -> str:
        """Convert Mandarin text to the model's Bopomofo/tone phoneme string."""

        phonemes, _ = self._g2p_instance()(text)
        return phonemes

    def _ids(self, phonemes: str) -> np.ndarray:
        ids = [self._vocab[char] for char in phonemes if char in self._vocab]
        if not ids:
            raise ValueError("no speakable phonemes in input")
        return np.array([[0, *ids, 0]], dtype=np.int64)

    def _run_chunk(self, ids: np.ndarray, speed: float, *, want_durations: bool) -> tuple[np.ndarray, np.ndarray | None]:
        feed: dict[str, np.ndarray] = {
            "input_ids": ids,
            "speed": np.array([float(speed)], dtype=np.float32),
        }
        if self._has_voice_input is None:
            _ = self._ort_session  # populate _has_voice_input
        if self._has_voice_input:
            feed["voice"] = np.array([0], dtype=np.int64)
        waveform = self._ort_session.run(["waveform"], feed)[0][0].astype(np.float32, copy=False)
        durations = None
        if want_durations:
            durations = self._get_duration_session().run(["/Clip_output_0"], feed)[0].astype(np.float32, copy=False)
            if durations.ndim == 2:
                durations = durations[0]
            if len(durations) == len(ids[0]):
                durations = durations[1:-1]
        return waveform, durations

    def generate_from_phonemes(
        self,
        phonemes: str | Iterable[str],
        speed: float = 1.0,
        *,
        return_durations: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Synthesize from a phoneme string (or an iterable of characters)."""

        if not isinstance(phonemes, str):
            phonemes = "".join(phonemes)
        if not phonemes.strip():
            raise ValueError("empty phonemes")
        waves: list[np.ndarray] = []
        all_durations: list[np.ndarray] = []
        for chunk in phoneme_chunks(phonemes):
            if not chunk.strip():
                continue
            ids = self._ids(chunk)
            waveform, durations = self._run_chunk(ids, speed, want_durations=return_durations)
            waves.append(waveform)
            if durations is not None:
                all_durations.append(durations)
        if not waves:
            raise ValueError("no speakable phonemes in input")
        audio = np.concatenate(waves) if len(waves) > 1 else waves[0]
        if return_durations:
            return audio, (np.concatenate(all_durations) if all_durations else np.empty(0, dtype=np.float32))
        return audio

    def __call__(self, text: str, speed: float = 1.0, *, pause_ms: int = 300) -> np.ndarray:
        """Synthesize Chinese text into 24 kHz float32 audio.

        Sentence-sized parts are synthesized separately and joined with a
        silence pause.  The default 300 ms pause matches the validated
        demonstration pipeline.
        """

        if pause_ms < 0:
            raise ValueError("pause_ms must be non-negative")
        parts = [part.strip() for part in sentence_parts(text) if part.strip()]
        if not parts:
            raise ValueError("empty input text")
        waves: list[np.ndarray] = []
        pause = np.zeros(pause_ms * SAMPLE_RATE // 1000, dtype=np.float32)
        for index, part in enumerate(parts):
            phonemes = self.phonemize(part)
            if not phonemes.strip():
                continue
            if waves and pause.size:
                waves.append(pause)
            waves.append(self.generate_from_phonemes(phonemes, speed=speed))
        if not waves:
            raise ValueError("no speakable text in input")
        return np.concatenate(waves) if len(waves) > 1 else waves[0]