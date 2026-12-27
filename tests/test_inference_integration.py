import os
import wave

import numpy as np
import pytest

from paradee_zh import Paradee, SAMPLE_RATE

MODEL = os.environ.get('PARADEE_ZH_MODEL')
pytestmark = pytest.mark.skipif(not MODEL, reason='set PARADEE_ZH_MODEL to run the ONNX integration test')


def test_mandarin_onnx_generates_finite_audio_and_durations():
    tts = Paradee(model_path=MODEL, threads=1)
    audio, durations = tts.generate_from_phonemes(tts.phonemize('你好，很高兴见到你。'), return_durations=True)
    assert audio.ndim == 1
    assert len(audio) > SAMPLE_RATE // 2
    assert np.isfinite(audio).all()
    assert np.max(np.abs(audio)) < 0.8
    assert durations.ndim == 1
    assert len(durations) >= 3


def test_multipart_text_adds_sentence_pause():
    tts = Paradee(model_path=MODEL, threads=1)
    one = tts('你好。', pause_ms=0)
    two = tts('你好。你好。', pause_ms=300)
    expected = 2 * len(one) + 300 * SAMPLE_RATE // 1000
    assert abs(len(two) - expected) < 600


def test_cli_writes_pcm16_wav(tmp_path):
    import subprocess, sys
    out = tmp_path / 'hello.wav'
    subprocess.run(
        [sys.executable, '-m', 'paradee_zh', '你好。', '--model-path', MODEL, '-o', str(out)],
        check=True,
    )
    with wave.open(str(out), 'rb') as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == SAMPLE_RATE
        assert w.getnframes() > SAMPLE_RATE // 2
