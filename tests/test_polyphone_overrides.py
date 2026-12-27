from misaki import zh
from pypinyin import Style, lazy_pinyin

from paradee_zh.polyphone_overrides import (
    POLYPHONE_OVERRIDES,
    SOLO_OVERRIDES,
    apply_overrides,
)

_G2P = None


def _g2p():
    # ZHG2P() construction re-runs large_pinyin.load(), which overwrites
    # phrase entries — construct once, then apply the overrides (mirrors
    # Paradee._g2p_instance).
    global _G2P
    if _G2P is None:
        _G2P = zh.ZHG2P(version="1.1")
        apply_overrides()
    return _G2P


def _rd(word: str) -> str:
    """TONE3 reading through the same layer misaki uses (jieba + lazy_pinyin)."""
    import jieba.posseg as psg

    out = []
    for w, _pos in psg.lcut(word):
        pys = lazy_pinyin(w, style=Style.TONE3, neutral_tone_with_five=True)
        if len(pys) != len(w):
            pys = [lazy_pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True)[0] for ch in w]
        out.extend(pys)
    return "".join(out)


def test_override_tables_are_well_formed():
    for word, readings in POLYPHONE_OVERRIDES.items():
        assert isinstance(readings, list) and readings
        # one tone-numbered syllable per character
        assert len(readings) == len(word)
        for r in readings:
            assert r[-1].isdigit(), r
    for char, readings in SOLO_OVERRIDES.items():
        assert len(char) == 1
        # tone-marked readings (load_single_dict format), first = default
        for r in readings.split(","):
            assert r and not r[-1].isdigit(), r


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


def test_counting_reduplication_is_contextual():
    g2p = _g2p()
    # 仔细数数/认真数数 = reduplicated verb "count count" (shǔ shǔ, 3rd+3rd;
    # sandhi → shú shǔ 2nd+3rd).  最会数数 = 数(verb)数(noun) "count number"
    # = shǔ shù (3rd+4th).
    assert _rd("数数") == "shu3shu4"  # bare = citation
    assert _rd("仔细数数") == "zi3xi4shu3shu3"
    assert _rd("认真数数") == "ren4zhen1shu3shu3"
    assert _rd("最会数数") == "zui4hui4shu3shu4"

    # Misaki: reduplicated verb sandhis 3+3 → 2+3; citation keeps 3+4.
    for phrase in ("仔细数数", "认真数数"):
        phonemes = g2p(phrase)[0]
        assert "ㄕㄨ2ㄕㄨ3" in phonemes, phonemes
    for phrase in ("最会数数",):
        phonemes = g2p(phrase)[0]
        assert "ㄕㄨ3ㄕㄨ4" in phonemes, phonemes


def test_restored_entries_beat_large_pinyin():
    _g2p()  # ensure the frontend (and large_pinyin.load) ran
    # large_pinyin overwrote or got these wrong; the table restores them.
    assert _rd("分散") == "fen1san4"
    assert _rd("混浊") == "hun4zhuo2"
    assert _rd("混行") == "hun4xing2"
    assert _rd("舍得") == "she3de5"
    assert _rd("赢得") == "ying2de2"
    assert _rd("石磨") == "shi2mo4"
    assert _rd("磨碎") == "mo2sui4"
    assert _rd("尽可能") == "jin3ke3neng2"
    assert _rd("当天") == "dang1tian1"
    assert _rd("率部") == "shuai4bu4"
    assert _rd("高差") == "gao1cha1"
    assert _rd("温差") == "wen1cha1"
    assert _rd("德累斯顿") == "de2lei2si1dun4"
    assert _rd("作坊") == "zuo1fang2"
    assert _rd("佛罗里达") == "fo2luo2li3da2"
    assert _rd("不予") == "bu4yu3"
    assert _rd("少帅") == "shao4shuai4"
    # segmentation collisions / missing-but-common
    assert _rd("局部地区") == "ju2bu4di4qu1"
    assert _rd("率团") == "shuai4tuan2"
    assert _rd("干辣椒") == "gan1la4jiao1"
    assert _rd("长约") == "chang2yue1"
    assert _rd("还得") == "hai2dei3"
    # 炸锅: large_pinyin's zhà guō (splatter sense) → noun "frying pan" zhá guō;
    # 炸锅了 (chaos idiom) keeps zhà
    assert _rd("炸锅") == "zha2guo1"
    assert _rd("炸锅了") == "zha4guo1le5"
    # 菌 family: large_pinyin's jùn (菌丝/菌落/菌种 are correct) → mushroom
    # anatomical terms read jūn regardless of how jieba segments them
    assert _rd("菌盖") == "jun1gai4"
    assert _rd("菌褶") == "jun1zhe3"
    assert _rd("菌柄") == "jun1bing3"
    # 薄荷: large_pinyin's [bò][hé] reads 荷 hé (lotus); 荷 is neutral (he5) in
    # 薄荷 per 现汉7/普通话大陆 (bòhe); 薄 bò (bo4) was already correct
    assert _rd("薄荷") == "bo4he5"


def test_solo_flips_change_fallback_but_keep_phrase_entries():
    _g2p()
    # 为 -> wéi fallback; wèi words keep their entries
    assert _rd("为") == "wei2"
    assert _rd("因为") == "yin1wei4"
    assert _rd("为了") == "wei4le5"
    assert _rd("为何") == "wei4he2"
    assert _rd("描述为") == "miao2shu4wei2"
    assert _rd("人口为") == "ren2kou3wei2"
    assert _rd("晋升为") == "jin4sheng1wei2"
    # purpose-为 pinned to wèi (in order to), missing from dicts
    assert _rd("为纪念") == "wei4ji4nian4"
    assert _rd("为保证") == "wei4bao3zheng4"
    assert _rd("为解决") == "wei4jie3jue2"
    # 佛 -> fó; 仿佛 keeps fú
    assert _rd("佛") == "fo2"
    assert _rd("仿佛") == "fang3fu2"
    assert _rd("大佛") == "da4fo2"
    # 切 -> qiē; 切身/一切 keep qiè
    assert _rd("切") == "qie1"
    assert _rd("切身") == "qie4shen1"
    assert _rd("切菜") == "qie1cai4"
    # 炸 -> zhá; 爆炸/炸弹 keep zhà
    assert _rd("炸") == "zha2"
    assert _rd("爆炸") == "bao4zha4"
    assert _rd("炸串") == "zha2chuan4"
    # 倒 -> dǎo; 倒水 keeps dào; 倒霉 keeps dǎo; 倒是 restored
    assert _rd("倒") == "dao3"
    assert _rd("倒水") == "dao4shui3"
    assert _rd("倒霉") == "dao3mei2"
    assert _rd("刮倒") == "gua1dao3"
    assert _rd("倒是") == "dao4shi4"
    assert _rd("倒不如") == "dao4bu4ru2"
    # pour-倒 pinned to dào (into/out), missing or split by jieba
    assert _rd("倒入") == "dao4ru4"
    assert _rd("倒出") == "dao4chu1"
    # 塞 -> sài; 活塞/塞车 keep sāi; 堵塞 keeps sè; pins work; transliterations
    assert _rd("塞") == "sai4"
    assert _rd("活塞") == "huo2sai1"
    assert _rd("塞车") == "sai1che1"
    assert _rd("塞进") == "sai1jin4"
    assert _rd("堵塞") == "du3se4"
    assert _rd("何塞") == "he2sai4"
    assert _rd("塞尔维亚") == "sai4er3wei2ya4"
    assert _rd("阿塞拜疆") == "a1sai4bai4jiang1"
    # 勒 -> lè; 勒紧 keeps lēi
    assert _rd("勒") == "le4"
    assert _rd("勒紧") == "lei1jin3"
    # 葛 -> gě; 葛藤 keeps gé
    assert _rd("葛") == "ge3"
    assert _rd("葛藤") == "ge2teng2"
    # 差 -> chà fallback (bad sense); difference sense via entries + pins
    assert _rd("差") == "cha4"
    assert _rd("很差") == "hen3cha4"
    assert _rd("成绩差") == "cheng2ji4cha4"
    assert _rd("身体差") == "shen1ti3cha4"
    assert _rd("差不多") == "cha4bu4duo1"
    assert _rd("差劲") == "cha4jin4"
    assert _rd("高差") == "gao1cha1"
    assert _rd("年龄差") == "nian2ling2cha1"
    assert _rd("之差") == "zhi1cha1"
    # 耶 -> yē; 耶稣 keeps its entry
    assert _rd("耶") == "ye1"
    assert _rd("耶稣") == "ye1su1"
    assert _rd("阿利耶夫") == "a1li4ye1fu1"
    # 椎 -> zhuī; 脊椎 keeps its entry
    assert _rd("椎") == "zhui1"
    assert _rd("脊椎") == "ji3zhui1"
    assert _rd("椎管") == "zhui1guan3"


def test_audit_found_pins():
    # Words the CPP benchmark surfaced that no dictionary covers; the module
    # pins them so the frontend reads them correctly.
    _g2p()
    assert _rd("麦格塞塞") == "mai4ge2sai4sai4"
    assert _rd("累迁") == "lei3qian1"
    assert _rd("倒景") == "dao4jing3"
    assert _rd("外差") == "wai4cha1"
    assert _rd("干流") == "gan4liu2"


def test_zhi_classifier_reads_zhi_not_only():
    # 只 classifier: numeral + 只 reads zhī (1st tone, animal/one classifier),
    # not the zhǐ ("only") single-char default. large_pinyin only ships 一只/几只.
    _g2p()
    assert _rd("三只") == "san1zhi1"
    assert _rd("两只") == "liang3zhi1"
    assert _rd("每只") == "mei3zhi1"
    assert _rd("几只") == "ji3zhi1"  # entry already correct
    assert _rd("一只") == "yi1zhi1"  # entry already correct
    # zero collateral: 只 solo + only-sense words keep zhǐ
    assert _rd("只需") == "zhi3xu1"
    assert _rd("只有") == "zhi3you3"
    assert _rd("只是") == "zhi3shi4"
    # 只见: large_pinyin's zhī is wrong → zhǐ jiàn (只见树木不见森林)
    assert _rd("只见") == "zhi3jian4"


def test_jieba_split_words_pinned_so_entry_is_used():
    # large_pinyin entries are correct but jieba splits the word, so the entry
    # is never consulted and the solo fallback wins; add_word pins the token.
    # Surfaced by the danielwei0214 现汉-7th polyphone test set.
    _g2p()
    # 和面 (knead dough) = huó miàn; jieba cuts 和/面儿 → 和 solo hé
    assert _rd("和面") == "huo2mian4"
    # 色子 (dice) = shǎi zi; jieba grabs 着色/子 → 色 solo sè
    assert _rd("色子") == "shai3zi5"
    # 上声 (third tone) = shǎng shēng; jieba cuts 上/声 → 上 solo shàng
    assert _rd("上声") == "shang3sheng1"