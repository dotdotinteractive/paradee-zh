from misaki import zh

from paradee_zh.polyphone_overrides import POLYPHONE_OVERRIDES, apply_overrides


def _g2p():
    apply_overrides()
    return zh.ZHG2P(version="1.1")


def test_override_table_is_well_formed():
    for word, readings in POLYPHONE_OVERRIDES.items():
        assert isinstance(readings, list) and readings
        # one tone-numbered syllable per character
        assert len(readings) == len(word)
        for r in readings:
            assert r[-1].isdigit(), r


def test_air_fryer_reads_frying_zha_not_bomb_zha():
    # 空气炸锅 (air fryer): 炸 must be zhá (2nd tone, "to fry"), not zhà (4th,
    # "bomb/explosion"). Before the override the frontend fell back to zhà.
    phonemes = _g2p()("空气炸锅")[0]
    assert "ㄓㄚ2" in phonemes, phonemes
    assert "ㄓㄚ4" not in phonemes, phonemes


def test_override_does_not_break_existing_frying_words():
    g2p = _g2p()
    # 油炸 / 炸鱼 were already correct (zhá) and must stay correct.
    assert "ㄓㄚ2" in g2p("油炸")[0]
    assert "ㄓㄚ2" in g2p("炸鱼")[0]