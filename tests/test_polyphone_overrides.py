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


def _char_readings(text: str) -> list[str]:
    """Per-char TONE3 readings (neutral=5) through the same layer misaki uses
    (jieba.posseg + lazy_pinyin). Mirrors evaluation/build_polybench_gold.py's
    char_readings so the fixture gate and the builder agree char-for-char."""
    import jieba.posseg as psg

    out = []
    for w, _pos in psg.lcut(text):
        pys = lazy_pinyin(w, style=Style.TONE3, neutral_tone_with_five=True)
        if len(pys) != len(w):
            pys = [lazy_pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True)[0]
                   if lazy_pinyin(ch, style=Style.TONE3) else ch for ch in w]
        out.extend(pys)
    return out


def _rd(word: str) -> str:
    """Joined per-char TONE3 reading (for word-level assertions)."""
    return "".join(_char_readings(word))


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


def test_juan_volume_citations_read_juan4():
    # 卷 as "volume" in book citations reads juàn (4th tone); the juǎn
    # single-char default is the roll/verb sense. large_pinyin ships no
    # 卷+numeral entries — surfaced by the user report
    # （元刘祁《归潜志》卷十二）reading juǎn shí èr. Pinned range mirrors
    # the 只 classifier class; larger numbers compose off the pins.
    _g2p()
    assert _rd("卷二") == "juan4er4"
    assert _rd("卷十") == "juan4shi2"
    assert _rd("卷十一") == "juan4shi2yi1"
    assert _rd("卷十二") == "juan4shi2er4"
    assert _rd("卷二十") == "juan4er4shi2"
    assert _rd("卷三十五") == "juan4san1shi2wu3"  # composed via the 卷三十 pin
    assert _rd("卷上") == "juan4shang4"
    assert _rd("卷末") == "juan4mo4"
    # modern 第N卷 pattern, same class
    assert _rd("第二卷") == "di4er4juan4"
    assert _rd("第十二卷") == "di4shi2er4juan4"
    assert _rd("第二十卷") == "di4er4shi2juan4"
    # the reported citation end to end through misaki (卷十二 = juàn)
    assert "ㄐ元4" in _g2p()("（元刘祁《归潜志》卷十二）")[0]
    # zero collateral: roll/verb/measure senses keep juǎn
    assert _rd("卷起来") == "juan3qi3lai2"
    assert _rd("卷土重来") == "juan3tu3chong2lai2"
    assert _rd("内卷") == "nei4juan3"
    assert _rd("花卷") == "hua1juan3"
    assert _rd("铺盖卷") == "pu1gai4juan3"
    assert _rd("这卷纸") == "zhe4juan3zhi3"
    # noun senses that were already correct keep juàn
    assert _rd("卷宗") == "juan4zong1"
    assert _rd("开卷") == "kai1juan4"
    assert _rd("第一卷") == "di4yi1juan4"
    assert _rd("上卷") == "shang4juan4"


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


def test_polybench_audit_pins():
    """Pins the PolyBench audit (github.com/Chunhui-Lu/PolyBench, position-based)
    surfaced. Each was a real misreading, verified against 《现代汉语词典》(7th
    ed.) / 汉典 / 1985 普通话异读词审音表. One representative per polyphone
    group; the full curated subset is tests/polybench_gold.json (gated by
    test_polybench_gold_subset below)."""
    _g2p()
    # 了 liǎo (verb finish); 了 le5 aspect stays default
    assert _rd("明了") == "ming2liao3"
    assert _rd("了账") == "liao3zhang4"
    # 干 gān (dry/without); 干 gàn "do" stays default
    assert _rd("未干") == "wei4gan1"
    assert _rd("干号") == "gan1hao4"  # 现汉7 ɡānhào (cry without tears)
    # 行 háng (row/expert) / xíng (travel)
    assert _rd("在行") == "zai4hang2"
    assert _rd("行商") == "xing2shang1"
    # 和 huo/huò/huó/hè/hú (温和 left to the layer: 现汉7 lists BOTH wēnhé
    # 气候/性情 and wēn·huo 物体温度 — context-dependent, no blanket pin)
    assert _rd("和泥") == "huo2ni2"
    assert _rd("应和") == "ying4he4"
    assert _rd("和牌") == "hu2pai2"
    # 着 zhuó/zháo/zhāo; 着 zhe aspect stays default
    assert _rd("着笔") == "zhuo2bi3"
    assert _rd("失着") == "shi1zhao1"
    # 上 shang5 locative suffix (PRODUCTIVE)
    assert _rd("脸上") == "lian3shang5"
    assert _rd("桌子上") == "zhuo1zi5shang5"
    # 落 là/lào/luō/luò
    assert _rd("落不是") == "lao4bu4shi5"  # 现汉7 làobú•shi 是轻声
    assert _rd("大大落落") == "da4da5luo1luo1"
    assert _rd("落在后面") == "la4zai4hou4mian4"
    # 转 zhuàn (spin/量词)
    assert _rd("转盘") == "zhuan4pan2"
    # 蒙 měng/mēng
    assert _rd("蒙族") == "meng3zu2"
    assert _rd("蒙骗") == "meng1pian4"
    # 场 cháng (threshing ground)
    assert _rd("翻场") == "fan1chang2"
    # 冲 chòng (toward)
    assert _rd("冲着") == "chong4zhe5"
    # 数 shǔ (count)
    assert _rd("数一下") == "shu3yi1xia4"
    # 相 xiàng (appearance)
    assert _rd("站相") == "zhan4xiang4"
    # 把 bà (handle)
    assert _rd("茶壶把") == "cha2hu2ba4"
    # 卷 juàn (volume) / juǎn (roll)
    assert _rd("第一卷") == "di4yi1juan4"
    assert _rd("卷起来") == "juan3qi3lai2"
    # 差 chā (difference) / chāi (dispatch)
    assert _rd("公差") == "gong1cha1"
    assert _rd("差人") == "chai1ren2"
    # 散 sǎn (powder)
    assert _rd("健胃散") == "jian4wei4san3"
    # 磨 mò (mill) / 琢磨 zuó mo (ponder)
    assert _rd("一盘磨") == "yi1pan2mo4"
    assert _rd("琢磨") == "zuo2mo5"
    # 过 guo5 aspect (V+过) / guō surname (PRODUCTIVE)
    assert _rd("吃过") == "chi1guo5"
    assert _rd("上过当") == "shang4guo5dang4"
    assert _rd("过先生") == "guo1xian1sheng5"
    # 闷 mēn (stuffy) / mèn (sulks)
    assert _rd("太闷") == "tai4men1"
    assert _rd("生闷气") == "sheng1men4qi4"
    # 片 piàn (piece/photo/film) / piān (拉洋片, 现汉7)
    assert _rd("照片") == "zhao4pian4"
    assert _rd("拉洋片") == "la1yang2pian1"
    # 为 wèi (for)
    assert _rd("为你") == "wei4ni3"
    assert _rd("为人民服务") == "wei4ren2min2fu2wu4"
    # 绷 bèng (taut/crack) / běng (tense)
    assert _rd("绷硬") == "beng4ying4"
    assert _rd("绷不住") == "beng3bu4zhu4"
    # 搂 lōu (gather/rake, 现汉7)
    assert _rd("搂柴火") == "lou1chai2huo5"
    assert _rd("把账搂一搂") == "ba3zhang4lou1yi1lou1"
    # 扎 zā (bind/tie)
    assert _rd("捆扎") == "kun3za1"
    # 长 cháng (long) / zhǎng (chief)
    assert _rd("很长") == "hen3chang2"
    assert _rd("乡长") == "xiang1zhang3"
    # 朴 pǔ (simple) / piáo (surname) / pò (tree)
    assert _rd("质朴") == "zhi4pu3"
    assert _rd("朴老师") == "piao2lao3shi1"
    assert _rd("朴树") == "po4shu4"
    # 夫 fu5 (大夫 doctor, neutral)
    assert _rd("大夫") == "dai4fu5"
    # 当 dàng (以为)
    assert _rd("我当你") == "wo3dang4ni3"
    # 得 de5 potential-complement / dé / děi (PRODUCTIVE)
    assert _rd("拿得动") == "na2de5dong4"
    assert _rd("退让不得") == "tui4rang4bu4de5"
    assert _rd("值得") == "zhi2de2"
    assert _rd("得三个月") == "dei3san1ge4yue4"
    # 垛 duò (stack/pile)
    assert _rd("麦垛") == "mai4duo4"
    assert _rd("柴火垛") == "chai2huo5duo4"
    # 糊 hū (plaster) / hù (paste-food)
    assert _rd("糊上") == "hu1shang4"
    assert _rd("芝麻糊") == "zhi1ma5hu4"
    # 家 jia5 neutral suffix (PRODUCTIVE)
    assert _rd("孩子家") == "hai2zi5jia5"


def test_codex_audit_pins():
    """Representative pins from the codex (gpt-6.2-sol) independent audit of the
    same PolyBench mismatch set — each verified against 《现代汉语词典》(7th ed.)
    before merging (tmp/polybench_audit/merge_codex.py triaged 426 pins: 62
    already matched, 4 corrected in place, 16 redundant, 344 added here). The
    full curated subset is tests/polybench_gold.json (gated by
    test_polybench_gold_subset below)."""
    _g2p()
    # 得 dé/dei/de (obtain; must; needs)
    assert _rd("取得") == "qu3de2"
    assert _rd("必得") == "bi4dei3"
    # 倒 dào (pour) / dǎo (fall)
    assert _rd("倒茶") == "dao4cha2"
    # 上 shang5 (locative, neutral)
    assert _rd("早上") == "zao3shang5"
    # 血 xuè (blood, literary/medical register); 血晕 dual-sense (现汉7 xiěyùn
    # 口语外伤 / xuèyùn 中医产后) — pin only the 中医 phrase, 血晕 left to layer
    assert _rd("产后血晕") == "chan3hou4xue4yun4"
    # 发蒙 dual-sense (fāmēng 口 犯糊涂 / fāméng 识字) — pin only the 识字 phrase
    assert _rd("发蒙读物") == "fa1meng2du2wu4"
    # 晕 yūn (faint) / yùn (vertigo)
    assert _rd("眩晕") == "xuan4yun4"
    assert _rd("晕过去") == "yun1guo4qu5"
    # 咳 ké (cough) / hāi (interjection)
    assert _rd("干咳") == "gan1ke2"
    assert _rd("百日咳") == "bai3ri4ke2"
    # 降 xiáng (surrender) / jiàng (descend)
    assert _rd("降将") == "xiang2jiang4"
    assert _rd("一物降一物") == "yi1wu4xiang2yi1wu4"
    # 弹 tán (pluck/fluff) / dàn (bullet)
    assert _rd("弹棉花") == "tan2mian2hua5"
    assert _rd("反弹") == "fan3tan2"
    # 号 háo (cry/wail) / hào (name/bugle)
    assert _rd("起床号") == "qi3chuang2hao4"
    assert _rd("号哭") == "hao2ku1"
    # 冠 guàn (put a name on top) / guān (cap)
    assert _rd("冠名权") == "guan4ming2quan2"
    # 种 zhòng (plant, verb) / zhǒng (seed)
    assert _rd("种麦子") == "zhong4mai4zi5"
    # 觉 jiào (sleep) / jué (feel)
    assert _rd("睡懒觉") == "shui4lan3jiao4"
    # 载 zǎi (year) / zài (carry)
    assert _rd("三年五载") == "san1nian2wu3zai3"
    # 中 zhòng (hit/fit) / zhōng (middle)
    assert _rd("中意") == "zhong4yi4"
    # 那 nā (surname/name) / nà (that)
    assert _rd("那英") == "na1ying1"
    # 还 huán (return) / hái (still)
    assert _rd("还书") == "huan2shu1"
    # 囤 tún (stockpile, verb) / dùn (bin)
    assert _rd("囤粮") == "tun2liang2"
    # 呢 ní (wool fabric) / ne (particle)
    assert _rd("呢大衣") == "ni2da4yi1"
    # 挑 tiāo (pick/carry) / tiǎo (poke)
    assert _rd("挑刺") == "tiao3ci4"
    # 挣 zhèng (break free) / zhēng (struggle)
    assert _rd("挣开") == "zheng4kai1"
    # 削 xiāo (slice, colloquial) / xuē (reduce, literary)
    assert _rd("削面") == "xiao1mian4"
    # 姥 lao5 (grandma, colloquial) / mǔ (older woman)
    assert _rd("姥姥") == "lao3lao5"
    # 给 jǐ (supply, literary) / gěi (give)
    assert _rd("给付") == "ji3fu4"
    # 贾 gǔ (merchant) / jiǎ (surname)
    assert _rd("书贾") == "shu1gu3"
    # 悄 qiāo (quiet, reduplicated) / qiǎo (sorrowful)
    assert _rd("忧心悄悄") == "you1xin1qiao3qiao3"
    # 笼 lǒng (cover, verb) / lóng (cage)
    assert _rd("笼住") == "long3zhu4"
    # 脯 fǔ (dried fruit) / pú (chest)
    assert _rd("桃脯") == "tao2fu3"
    # 喝 hē (drink) / hè (shout, 喝道)
    assert _rd("大喝一声") == "da4he4yi1sheng1"
    # 曾 céng (once, adverb) / zēng (grandfather)
    assert _rd("何曾") == "he2ceng2"
    # 楷 jiē (黄连木/楷树) / kǎi (model)
    assert _rd("楷树") == "jie1shu4"
    # 蔓 màn (spread, literary) / wàn (tendril) / mán (蔓菁)
    assert _rd("枝蔓") == "zhi1man4"
    # 燕 Yān (surname/place) / yàn (swallow)
    assert _rd("燕青") == "yan1qing1"
    # 见 xiàn (appear, literary) / jiàn (see)
    assert _rd("层见叠出") == "ceng2xian4die2chu1"
    # 哄 hōng (uproar, reduplicated) / hǒng (coax) / hòng (commotion)
    assert _rd("乱哄哄") == "luan4hong1hong1"
    # 遂 suì (succeed, literary) / suí (半身不遂)
    assert _rd("毛遂自荐") == "mao2sui4zi4jian4"
    # 艾 yì (chastise, literary) / ài (mugwort)
    assert _rd("惩艾") == "cheng2yi4"
    # 叨 dāo (chatter, reduplicated) / tāo (grateful)
    assert _rd("叨叨") == "dao1dao5"
    # 茄 qié (eggplant) / jiā (雪茄)
    assert _rd("茄泥") == "qie2ni2"
    # 参 shēn (ginseng) / cān (participate) / cēn ( uneven)
    assert _rd("参须") == "shen1xu1"
    # 栅 zhà (fence) / shān (grid)
    assert _rd("木栅") == "mu4zha4"
    # 骨 gǔ (bone) / gū (bone, 骨头 colloquial)
    assert _rd("骨头") == "gu3tou5"
    # 绿 lǜ (green) / lù (绿营, the Green Standard army)
    assert _rd("绿营") == "lu4ying2"
    # 禅 shàn (abdicate, 受禅) / chán (Zen)
    assert _rd("受禅") == "shou4shan4"
    # 差 chāi•shi (errand, 现汉7 名) — bare pin kept for the common job sense;
    # chàshì (不中用) left to the layer (fixture row is a nonsense DeepSeek
    # sentence, drops on rebuild)
    assert _rd("差事") == "chai1shi5"
    # 夹 jiā (sandwich/jacket) / gā (夹肢窝)
    assert _rd("夹克") == "jia1ke4"
    # 伯 bó (uncle) / bǎi (大伯子)
    assert _rd("伯伯") == "bo2bo5"
    # 钥 yuè (key, literary) / yào (key, colloquial)
    assert _rd("密钥") == "mi4yue4"
    # 畜 xù (raise, verb) / chù (animal)
    assert _rd("牧畜") == "mu4xu4"
    # 答 dā (answer, 滴答/答理) / dá (answer)
    assert _rd("滴答") == "di1da1"
    # 剿 chāo (quote old texts, 剿说) / jiǎo (sweep out)
    assert _rd("剿说") == "chao1shuo1"
    # 簸 bǒ (winnow) / bò (bòluó 簸箩, basket)
    assert _rd("簸箩") == "bo4luo5"
    # 坊 fāng (workshop) / fáng (lane)
    assert _rd("豆腐坊") == "dou4fu5fang2"
    # 句 gōu (高句丽) / jù (sentence)
    assert _rd("句丽") == "gou1li2"
    # 乐 yuè (music) / lè (happy)
    assert _rd("乐手") == "yue4shou3"


def test_polybench_gold_subset():
    """Comprehensive PolyBench regression gate.

    tests/polybench_gold.json is the curated set of PolyBench annotations where
    the reading layer agrees with the gold (focus = the polyphones the audit
    surfaced, dense; regression = one row per distinct (char, reading) elsewhere).
    A future edit that flips one of these readings goes red here. Regenerate with
    ``python3 -I evaluation/build_polybench_gold.py`` (needs the PolyBench TSVs
    in tmp/polybench_audit/data)."""
    import json
    from pathlib import Path

    fixture = json.loads(
        (Path(__file__).parent / "polybench_gold.json").read_text(encoding="utf-8")
    )
    _g2p()  # ensure the frontend + overrides are loaded
    cache: dict[str, str] = {}
    fails = []
    for r in fixture["rows"]:
        s, i, g = r["s"], r["i"], r["g"]
        rd = cache.get(s)
        if rd is None:
            rd = _char_readings(s)
            cache[s] = rd
        if i >= len(rd) or rd[i] != g:
            fails.append((s, i, r["c"], rd[i] if i < len(rd) else "?", g))
    total = len(fixture["rows"])
    assert not fails, (
        f"{len(fails)}/{total} PolyBench rows disagree:\n"
        + "\n".join(
            f"  …{s[max(0, i - 6):i]}[{c}] got={got} gold={gold}"
            for s, i, c, got, gold in fails[:25]
        )
    )