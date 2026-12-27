from paradee_zh.tts import MAX_PHONEMES, phoneme_chunks


def test_phoneme_chunks_prefers_last_space_that_fits():
    text = 'x' * (MAX_PHONEMES - 10) + ' ' + 'y' * 30
    chunks = list(phoneme_chunks(text))
    assert len(chunks) == 2
    assert chunks[0] == 'x' * (MAX_PHONEMES - 10)
    assert chunks[1] == 'y' * 30


def test_phoneme_chunks_hard_cuts_when_no_space_exists():
    chunks = list(phoneme_chunks('x' * (MAX_PHONEMES + 5)))
    assert chunks == ['x' * MAX_PHONEMES, 'xxxxx']


def test_phoneme_chunks_short_input_is_unchanged():
    assert list(phoneme_chunks('abc')) == ['abc']
