"""Mixed Chinese/English text through the lexicon-backed en_callable.

Pins the contract: known words are phonemized into the model's own
phoneme alphabet (never the ❓ unk), acronyms resolve (lexicon-native
when present, letter-name spelling otherwise), unknown tokens drop
without leaving ❓ behind, and every emitted character is speakable
under the bundled config.json vocab — the invariant tts._ids relies on.
"""

import json
from pathlib import Path

from paradee_zh import g2p
from paradee_zh.en_span import _lexicon, _vocab, en_to_phonemes

CONFIG = Path(__file__).resolve().parent.parent / "paradee_zh" / "config.json"


def test_known_words_are_phonemized_not_unk():
    out = g2p.phonemize("今天学了 machine learning 两个词")
    assert "❓" not in out
    assert "məʃˈin" in out
    assert "lˈɜɹnɪŋ" in out
    # the Mandarin side is untouched: syllable symbols with tone digits
    assert "ㄐ" in out


def test_every_emitted_char_is_speakable():
    vocab = _vocab()
    assert vocab == set(json.loads(CONFIG.read_text(encoding="utf-8"))["vocab"])
    corpus = [
        "今天学了 machine learning 两个词",
        "这个 API 接口很好用",
        "打开 GPU 加速渲染",
        "发 e-mail 给我，别管 well-known 的细节",
        "纯中文句子不受影响",
    ]
    for text in corpus:
        out = g2p.phonemize(text)
        assert "❓" not in out, text
        bad = sorted({c for c in out if c not in vocab and not c.isspace()})
        assert not bad, f"{text}: unspeakable chars {bad}"


def test_acronyms_and_token_fallbacks():
    assert en_to_phonemes("AI") == "ˈAˌI"  # lexicon-native acronym
    assert en_to_phonemes("GPU") == "ʤˈi pˈi jˈu"  # spelled from letter names
    assert en_to_phonemes("Machine") == "məʃˈin"  # case-folded
    assert en_to_phonemes("e-mail") == "ˈimˌAl"  # hyphen removed → email
    assert en_to_phonemes("well-known")  # hyphen split keeps both parts
    assert en_to_phonemes("zorbq") == ""  # unknown token drops
    assert en_to_phonemes("machine zorbq") == "məʃˈin"  # known part survives


def test_lexicon_is_loaded_and_vocab_filtered():
    lex = _lexicon()
    assert len(lex) > 100_000  # both shipped files merged, not a silent empty load
    vocab = _vocab()
    for reading in lex.values():
        assert all(c in vocab or c.isspace() for c in reading)


def test_warmup_preloads_snapshot_caches():
    # Memory Snapshot consumers (the desktop worker) carry the Python heap
    # but not the MEMFS files package loading extracted — warmup() must
    # populate both caches before the snapshot is taken, or a restore hits
    # FileNotFoundError on the first English span.
    from paradee_zh import warmup
    from paradee_zh import en_span as en_span_module

    en_span_module._vocab_cache = None
    en_span_module._lexicon_cache = None
    try:
        warmup()
        assert en_span_module._vocab_cache
        assert len(en_span_module._lexicon_cache) > 100_000
    finally:
        # Leave the lazy state untouched for other tests in the session.
        en_span_module._vocab_cache = None
        en_span_module._lexicon_cache = None