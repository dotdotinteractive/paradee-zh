"""Command-line interface for paradee-zh.

Usage::

    python -m paradee_zh "你好，很高兴见到你。" -o hello.wav
    paradee-zh "今天天气真好。" --speed 1.1 --threads 4
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

from .tts import SAMPLE_RATE, Paradee


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 audio as a mono 16-bit PCM WAV file."""

    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    data = (pcm * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paradee-zh", description="Mandarin Paradee text-to-speech")
    parser.add_argument("text", help="Chinese text to synthesize")
    parser.add_argument("-o", "--out", default="out_zh.wav", help="output WAV path (default: out_zh.wav)")
    parser.add_argument("--model-path", default=None, help="local ONNX model path")
    parser.add_argument("--precision", default="hybrid", choices=["hybrid", "fp32", "int8"], help="model precision when downloading")
    parser.add_argument("--speed", type=float, default=1.0, help="speech speed (default: 1.0)")
    parser.add_argument("--pause-ms", type=int, default=300, help="silence between sentences in milliseconds")
    parser.add_argument("--threads", type=int, default=4, help="ONNX intra-op threads")
    args = parser.parse_args(argv)

    tts = Paradee(model_path=args.model_path, precision=args.precision, threads=args.threads)
    audio = tts(args.text, speed=args.speed, pause_ms=args.pause_ms)
    write_wav(args.out, audio)
    print(f"wrote {args.out}: {len(audio) / SAMPLE_RATE:.2f}s @ {SAMPLE_RATE} Hz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())