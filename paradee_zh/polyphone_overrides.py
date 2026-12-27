"""Curated polyphone overrides for the misaki ZH frontend.

Auditing misaki against the CPP polyphone benchmark (kakaobrain/g2pM test
set, 10,254 sentences) surfaced three distinct failure modes; this module
covers all of them:

1. **Single-char default bias.**  pypinyin falls back to the *first* reading
   in ``PINYIN_DICT`` for a character it has no phrase entry for.  The
   current built-in data (pypinyin 0.56.0, verified) already lists the
   written-language reading first for 为/佛/切/炸/倒/塞/勒/葛/耶/椎, so
   those flips are defensive pins — they keep the table's behavior
   independent of which dictionary data ships (the demo bundles its own
   pinned wheels).  ``差`` is the one genuine reorder: the built-in order
   is chā-first, but the productive
   everyday pattern is the "bad" sense (N差 = 很差/成绩差/质量差/身体差), so
   the flip puts chà first; the difference sense keeps its readings
   (高差/落差/温差/时差/电位差 below, 年龄差/之差/身高差/体重差/视力差/听力差
   pinned below, 误差/偏差/差距/差额/差价/差值/标准差/差不多/差劲/差一点
   built-in).  Phrase-dict entries always beat single-char fallbacks, so
   the opposite readings that *do* have entries (因为/仿佛/切身/爆炸/倒水/
   活塞/差不多/差劲/差一点/脊椎/耶稣/勒紧/葛藤 …) are unaffected — each flip
   was verified against its opposite-reading word list.

2. **``large_pinyin`` wrong or clobbering entries.**  misaki loads
   ``pypinyin_dict``'s ``large_pinyin`` (~411k phrases), which *overwrites*
   pypinyin's smaller built-in dict — including built-in entries that were
   correct (分散 -> sǎn, 混浊 -> hún, 舍得 -> shè, 赢得 -> de, 石磨 -> mó,
   尽可能 -> jìn).  It also ships wrong readings of its own (磨碎 -> mò,
   当天 -> dàng, 率部 -> lǜ, 高差/落差/温差/时差/电位差 -> chà, 德累斯顿 ->
   lèi, 作坊 -> fāng, 佛罗里达 -> fú, 不予 -> yú, 混行 -> hún, 少帅 -> shǎo,
   折衷 -> shé, 倒是 -> dǎo, 塞尔维亚/阿塞拜疆/塞内加尔/地塞米松/塞上曲 ->
   sāi, 塞塞 -> sāi, 菌盖/菌褶/菌柄 -> jùn, 只见 -> zhī).  :data:`POLYPHONE_OVERRIDES`
   restores or pins the correct reading.

3. **Segmentation collisions.**  jieba keeps some compounds as one token
   (局部地区, 子空间, 干辣椒, 长约, 率军队 …) while pypinyin's internal
   matcher re-splits them and grabs a shorter adverbial entry (局部地 + 区 ->
   ``de5 qu1``) or per-char defaults.  ``jieba.add_word`` pins the token and
   the phrase entry supplies the reading.  The reverse also happens: a correct
   ``large_pinyin`` entry is never consulted because jieba splits the word
   (和面 -> huó miàn cut as 和/面儿, 色子 -> shǎi zi cut as 着色/子, 上声 ->
   shǎng shēng cut as 上/声); ``add_word`` pins the token so the entry is used.

The table also pins common words that no dictionary covers — surfaced by the
benchmark and user testing: purpose-为 (为纪念/为庆祝/为保证 … -> wèi), pour-倒
(倒入/倒掉/倒出 … -> dào), the open numeral-只 classifier class (两只/三只/…/
万只 -> zhī, while 只 solo stays zhǐ for 只需), and rare names (累迁, 麦格塞塞).

Ordering matters: ``ZHG2P()`` construction runs ``large_pinyin.load()``,
which overwrites phrase entries, so call :func:`apply_overrides` *after*
constructing the frontend (``Paradee._g2p_instance`` does this).  The
function is re-runnable and cheap — every new ``ZHG2P`` re-runs the large
load, so re-apply after each construction.

To add a word, append an entry mapping the word to one tone-numbered pinyin
syllable per character::

    "空气炸锅": ["kong1", "qi4", "zha2", "guo1"],

To flip a single-char default, edit :data:`SOLO_OVERRIDES` (char -> comma-
separated tone-marked readings, first = default)::

    "为": "wéi,wèi",
"""

from __future__ import annotations

# char -> comma-separated tone-marked readings, first = single-char default.
# Phrase-dict entries (built-in, large_pinyin, or POLYPHONE_OVERRIDES) keep
# priority; this only changes what an unlisted word falls back to.
SOLO_OVERRIDES: dict[str, str] = {
    "为": "wéi,wèi",  # X为Y copula (描述为/人口为/晋升为); 因为/为了/为何 keep wèi
    "佛": "fó,fú,bó,bì",  # 大佛/佛山; 仿佛 keeps fú via its entry
    "切": "qiē,qiè,qì",  # 切菜/切掉; 切身/一切/亲切 keep qiè via entries
    "炸": "zhá,zhà",  # 炸串/油炸-sense; 爆炸/炸弹 keep zhà via entries
    "倒": "dǎo,dào",  # 刮倒/吹倒; 倒水 keeps dào, 倒霉 keeps dǎo via entries
    "塞": "sài,sāi,sè",  # transliterations + frontier sense; 活塞/塞车 keep sāi, 堵塞 keeps sè
    "勒": "lè,lēi,lei",  # transliterations (儒勒·凡尔纳); 勒紧/勒住 keep lēi via entries
    "葛": "gě,gé",  # surname (葛底斯堡); 葛藤/葛布 keep gé via entries
    "差": "chà,chā,chāi,cī,chài,cuō,jiē",  # N差 bad sense (很差/成绩差/身体差); difference sense via entries + pins
    "耶": "yē,yé,xié",  # 耶稣-sense + transliterations (-耶夫); 耶稣 has an entry
    "椎": "zhuī,chuí",  # 椎管/寰椎 (medical); chuí is rare/literary
}

# word -> per-character pinyin readings (tone numbers, e.g. "zha2").
POLYPHONE_OVERRIDES: dict[str, list[str]] = {
    # --- modern compound absent from every dictionary ---
    "空气炸锅": ["kong1", "qi4", "zha2", "guo1"],
    # --- contextual reading of 数数 ---
    # 仔细数数/认真数数 = reduplicated verb "count count" (shǔ shǔ, 3rd+3rd;
    # misaki sandhi renders 2nd+3rd = shú shǔ — NOT the 看看/说说 neutral).
    # 会数数/最会数数 = 数(verb)数(noun) "count number" = shǔ shù (3rd+4th).
    "仔细数数": ["zi3", "xi4", "shu3", "shu3"],
    "认真数数": ["ren4", "zhen1", "shu3", "shu3"],
    "会数数": ["hui4", "shu3", "shu4"],
    # --- 炸锅: large_pinyin's zhà guō is the splatter sense; the noun "frying
    #     pan" (and 空气炸锅) reads zhá guō, while 炸锅了 keeps zhà ---
    "炸锅": ["zha2", "guo1"],
    "炸锅了": ["zha4", "guo1", "le5"],
    # --- restore correct readings large_pinyin overwrote or got wrong ---
    "分散": ["fen1", "san4"],
    "混浊": ["hun4", "zhuo2"],
    "混行": ["hun4", "xing2"],
    "舍得": ["she3", "de5"],
    "赢得": ["ying2", "de2"],
    "石磨": ["shi2", "mo4"],
    "磨碎": ["mo2", "sui4"],
    "尽可能": ["jin3", "ke3", "neng2"],
    "当天": ["dang1", "tian1"],
    "率部": ["shuai4", "bu4"],
    "高差": ["gao1", "cha1"],
    "落差": ["luo4", "cha1"],
    "温差": ["wen1", "cha1"],
    "时差": ["shi2", "cha1"],
    "电位差": ["dian4", "wei4", "cha1"],
    "菌盖": ["jun1", "gai4"],  # large_pinyin's jùn is wrong (mushroom cap)
    "菌褶": ["jun1", "zhe3"],  # large_pinyin's jùn is wrong (mushroom gills)
    "菌柄": ["jun1", "bing3"],  # large_pinyin's jùn is wrong (mushroom stipe)
    "德累斯顿": ["de2", "lei2", "si1", "dun4"],
    "作坊": ["zuo1", "fang2"],
    "折衷": ["zhe2", "zhong1"],
    "佛罗里达": ["fo2", "luo2", "li3", "da2"],
    "塞上曲": ["sai4", "shang4", "qu3"],
    "塞尔维亚": ["sai4", "er3", "wei2", "ya4"],
    "阿塞拜疆": ["a1", "sai4", "bai4", "jiang1"],
    "塞内加尔": ["sai4", "nei4", "jia1", "er3"],
    "地塞米松": ["di4", "sai4", "mi3", "song1"],
    "麦格塞塞": ["mai4", "ge2", "sai4", "sai4"],  # large_pinyin's 塞塞 -> sai1 is wrong
    "不予": ["bu4", "yu3"],
    "倒是": ["dao4", "shi4"],
    "少帅": ["shao4", "shuai4"],
    # --- pin readings for tokens jieba keeps whole but pypinyin re-splits ---
    "局部地区": ["ju2", "bu4", "di4", "qu1"],
    # --- missing but common ---
    "率团": ["shuai4", "tuan2"],
    "率军": ["shuai4", "jun1"],  # entry already correct; add_word pins segmentation
    "子空间": ["zi3", "kong1", "jian1"],  # entry correct; add_word pins segmentation
    "长约": ["chang2", "yue1"],
    "干辣椒": ["gan1", "la4", "jiao1"],
    "还得": ["hai2", "dei3"],
    # --- purpose-为: 为 + VP takes wèi (in order to), missing from dicts ---
    "为纪念": ["wei4", "ji4", "nian4"],
    "为庆祝": ["wei4", "qing4", "zhu4"],
    "为保证": ["wei4", "bao3", "zheng4"],
    "为便于": ["wei4", "bian4", "yu2"],
    "为迎接": ["wei4", "ying2", "jie1"],
    "为避免": ["wei4", "bi4", "mian3"],
    "为适应": ["wei4", "shi4", "ying4"],
    "为配合": ["wei4", "pei4", "he2"],
    "为节省": ["wei4", "jie2", "sheng3"],
    "为解决": ["wei4", "jie3", "jue2"],
    # --- pour-倒: 倒 + directional complement takes dào, missing or split ---
    "倒入": ["dao4", "ru4"],
    "倒掉": ["dao4", "diao4"],
    "倒出": ["dao4", "chu1"],  # entry exists but jieba splits 倒/出; add_word pins it
    "倒进": ["dao4", "jin4"],
    "倒满": ["dao4", "man3"],
    "倒油": ["dao4", "you2"],
    # --- 差 measurement: N差 takes chā (difference), missing from dicts ---
    "年龄差": ["nian2", "ling2", "cha1"],
    "之差": ["zhi1", "cha1"],
    "身高差": ["shen1", "gao1", "cha1"],
    "体重差": ["ti3", "zhong4", "cha1"],
    "视力差": ["shi4", "li4", "cha1"],
    "听力差": ["ting1", "li4", "cha1"],
    # --- 只 classifier: numeral + 只 reads zhī (one/animal classifier), but
    #     large_pinyin only ships 一只/几只; the rest fall back to the zhǐ
    #     ("only") single-char default.  Pin the realistic numeral range so the
    #     open "numeral + 只" class reads zhī (只 solo stays zhǐ for 只需 etc.) ---
    "两只": ["liang3", "zhi1"],
    "三只": ["san1", "zhi1"],
    "四只": ["si4", "zhi1"],
    "五只": ["wu3", "zhi1"],
    "六只": ["liu4", "zhi1"],
    "七只": ["qi1", "zhi1"],
    "八只": ["ba1", "zhi1"],
    "九只": ["jiu3", "zhi1"],
    "十只": ["shi2", "zhi1"],
    "多只": ["duo1", "zhi1"],
    "各只": ["ge4", "zhi1"],
    "每只": ["mei3", "zhi1"],
    "数只": ["shu4", "zhi1"],
    "整只": ["zheng3", "zhi1"],
    "半只": ["ban4", "zhi1"],
    "百只": ["bai3", "zhi1"],
    "千只": ["qian1", "zhi1"],
    "万只": ["wan4", "zhi1"],
    "只见": ["zhi3", "jian4"],  # large_pinyin's zhī is wrong (只见树木 = zhǐ jiàn)
    # --- large_pinyin entry is correct but jieba splits the word, so the entry
    #     is never consulted and the solo fallback wins; add_word pins the token
    #     (surfaced by the danielwei0214 现汉-7th polyphone test set) ---
    "和面": ["huo2", "mian4"],  # 和面/和面儿 = huó miàn (knead); jieba cuts 和/面儿
    "色子": ["shai3", "zi5"],  # 色子 = shǎi zi (dice); jieba grabs 着色/子
    "上声": ["shang3", "sheng1"],  # 上声 = shǎng shēng (third tone); jieba cuts 上/声
    # --- 薄荷 = bò he: 荷 is neutral (轻声) in 薄荷 per 现汉7/汉典/普通话大陆
    #     (大陆 bòhe ㄅㄛˋ ˙ㄏㄜ), while large_pinyin's [bò][hé] reads 荷 hé
    #     (lotus); 薄 bò (bo4) was already correct.  Surfaced by user testing. ---
    "薄荷": ["bo4", "he5"],
    # --- benchmark-surfaced words missing from every dictionary ---
    "倒景": ["dao4", "jing3"],  # 凌倒景 (literary: reversed/reflected light)
    "外差": ["wai4", "cha1"],  # heterodyne (physics)
    "干流": ["gan4", "liu2"],  # main stream (geography); jieba splits 干/流
    # --- historical ---
    "累迁": ["lei3", "qian1"],  # repeatedly promoted (历史官职用语)
    # --- pins protecting the SOLO_OVERRIDES flips (colloquial readings) ---
    "塞进": ["sai1", "jin4"],
    "塞入": ["sai1", "ru4"],
    "塞住": ["sai1", "zhu4"],
    "倒不如": ["dao4", "bu4", "ru2"],
}


def apply_overrides() -> None:
    """Register the override tables with jieba + pypinyin (re-runnable).

    ``ZHG2P()`` construction runs ``large_pinyin.load()``, which overwrites
    phrase entries, so call this *after* each construction.  Phrase entries
    first, then the single-char priority flips (``load_single_dict`` also
    retrains pypinyin's internal segmenter).
    """

    import jieba
    from pypinyin import load_phrases_dict, load_single_dict

    for word, readings in POLYPHONE_OVERRIDES.items():
        # Keep the whole compound as one token so pypinyin looks up the phrase
        # instead of falling back to per-character defaults.
        jieba.add_word(word, freq=1_000_000)
        # pypinyin phrase-dict format: one single-reading list per character.
        load_phrases_dict({word: [[reading] for reading in readings]})

    load_single_dict({ord(char): readings for char, readings in SOLO_OVERRIDES.items()})
