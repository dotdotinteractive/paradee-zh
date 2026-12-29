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
万只 -> zhī, while 只 solo stays zhǐ for 只需), volume-citation 卷 (《归潜志》
卷十二-style 卷N / 第N卷 -> juàn, while roll senses stay juǎn), and rare names
(累迁, 麦格塞塞).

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
    # ======================================================================
    # PolyBench audit (github.com/Chunhui-Lu/PolyBench, position-based).
    # Each entry is a real misreading the audit surfaced, verified against
    # 《现代汉语词典》(7th ed.) / 汉典 / 1985 普通话异读词审音表. Grouped by
    # polyphone char. A few are PRODUCTIVE patterns — V+过 aspect = guo5,
    # V+得 potential complement = de5, N+上 locative = shang5, N+家 = jia5 —
    # pinned here as the specific benchmark words (a frontend rule would be
    # the longer-term fix). Regression gate: tests/polybench_gold.json,
    # regenerated by evaluation/build_polybench_gold.py.
    # ======================================================================
    # --- 了 liǎo (verb "finish/accomplish"); 了 le5 aspect stays default ---
    "明了": ["ming2", "liao3"],
    "了无": ["liao3", "wu2"],  # 了无进展 (none at all)
    "了账": ["liao3", "zhang4"],  # settle an account
    "了得": ["liao3", "de2"],  # 了不得 / 了不起
    # --- 干 gān (dry / "without"); 干 gàn "do" stays default ---
    "未干": ["wei4", "gan1"],  # not yet dry
    "干先生": ["gan1", "xian1", "sheng1"],  # surname Gān
    "干禄": ["gan1", "lu4"],  # literary: seek office
    "干号": ["gan1", "hao4"],  # cry without tears (现汉7 ɡānhào; 干嚎 gānháo synonym)
    "干打雷": ["gan1", "da3", "lei2"],  # thunder without rain
    # --- 行 háng (row/ranking/expert) / xíng (travel) ---
    "在行": ["zai4", "hang2"],  # expert (háng)
    "双行": ["shuang1", "hang2"],  # double row (háng)
    "行商": ["xing2", "shang1"],  # itinerant merchant (xíng)
    # --- 和 huo/huò/huó/hè/hú ---
    # 温和 left to the layer: 现汉7 lists BOTH wēnhé (气候/性情不严厉) and
    # wēn·huo (物体不冷不热, 粥还～呢) — context-dependent, no blanket pin.
    "和药": ["huo4", "yao4"],  # mix powder/medicine (huò)
    "和弄": ["huo4", "nong4"],  # stir/mix (huò)
    "和泥": ["huo2", "ni2"],  # knead with water (huó)
    "应和": ["ying4", "he4"],  # echo/respond (hè)
    "和诗": ["he4", "shi1"],  # reply with a poem (hè)
    "一唱百和": ["yi1", "chang4", "bai3", "he4"],  # (hè)
    "奉和": ["feng4", "he4"],  # (hè)
    "和牌": ["hu2", "pai2"],  # mahjong win (hú)
    # --- 着 zhuó/zháo/zhāo; 着 zhe aspect stays default ---
    "着笔": ["zhuo2", "bi3"],  # put pen to (zhuó)
    "着风": ["zhao2", "feng1"],  # catch a draft/illness (zháo)
    "猜着": ["cai1", "zhao2"],  # guess correctly (zháo)
    "失着": ["shi1", "zhao1"],  # a bad move (zhāo)
    "昏着": ["hun1", "zhao1"],  # a foolish move (zhāo)
    # --- 上 shang5 locative suffix (N+上); PRODUCTIVE ---
    "脸上": ["lian3", "shang5"],
    "墙上": ["qiang2", "shang5"],
    "会上": ["hui4", "shang5"],
    "书上": ["shu1", "shang5"],
    "桌子上": ["zhuo1", "zi5", "shang5"],
    "地上": ["di4", "shang5"],
    "身上": ["shen1", "shang5"],
    "头上": ["tou2", "shang5"],
    # --- 落 là/lào/luō/luò ---
    "落不是": ["lao4", "bu4", "shi5"],  # blame (lào; 现汉7 làobú•shi, 是轻声)
    "落埋怨": ["lao4", "man2", "yuan4"],  # (lào; 埋怨 mán yuàn)
    "落忍": ["lao4", "ren3"],  # bear/endure (lào, 不落忍)
    "大大落落": ["da4", "da5", "luo1", "luo1"],  # 方言 natural (luō)
    "落下来": ["luo4", "xia4", "lai2"],  # fall (luò)
    "落在后面": ["la4", "zai4", "hou4", "mian4"],  # fall behind (là)
    "落了字": ["la4", "le5", "zi4"],  # omit a character (là)
    # --- 转 zhuàn (spin/rotate/量词) ---
    "转盘": ["zhuan4", "pan2"],
    "转圈子": ["zhuan4", "quan1", "zi5"],
    "绕一转": ["rao4", "yi1", "zhuan4"],  # 转 = 量词 (zhuàn)
    # --- 蒙 měng/mēng ---
    "蒙族": ["meng3", "zu2"],  # Mongol (měng)
    "蒙药": ["meng3", "yao4"],  # (měng)
    "蒙骗": ["meng1", "pian4"],  # deceive (mēng)
    "蒙人": ["meng1", "ren2"],  # (mēng)
    # --- 场 cháng (threshing ground / event 量词) ---
    "翻场": ["fan1", "chang2"],  # turn threshed grain (cháng)
    # --- 冲 chòng (toward/pungent) ---
    "冲着": ["chong4", "zhe5"],
    "冲着我": ["chong4", "zhe5", "wo3"],
    # --- 数 shǔ (count); 数 shù "number" mostly built-in ---
    "数一下": ["shu3", "yi1", "xia4"],  # count (shǔ)
    "数说": ["shu3", "shuo1"],  # enumerate/recount (shǔ)
    "数到": ["shu3", "dao4"],  # count to (shǔ)
    # --- 相 xiàng (appearance/phase) ---
    "聪明相": ["cong1", "ming5", "xiang4"],  # 明 kept neutral (layer reading)
    "可怜相": ["ke3", "lian2", "xiang4"],
    "狼狈相": ["lang2", "bei4", "xiang4"],
    "站相": ["zhan4", "xiang4"],  # the way one stands
    "坐相": ["zuo4", "xiang4"],
    # --- 把 bà (handle) ---
    "茶壶把": ["cha2", "hu2", "ba4"],
    "掸子把": ["dan3", "zi5", "ba4"],
    # --- 卷 juàn (volume) / juǎn (roll) ---
    "卷一": ["juan4", "yi1"],
    # 卷+N citations (《X》卷N): large_pinyin ships no 卷+numeral entries, so
    # the juǎn ("roll") single-char default wins — surfaced by the user report
    # （元刘祁《归潜志》卷十二）reading juǎn shí èr. Pin the realistic citation
    # range, same approach as the 只 classifier class; numbers above the pins
    # compose off them (卷三十五 -> 卷三十+五, verified). 卷+百/千 combos lose
    # the jieba DP race to the number word and stay out of range.
    "卷二": ["juan4", "er4"],
    "卷三": ["juan4", "san1"],
    "卷四": ["juan4", "si4"],
    "卷五": ["juan4", "wu3"],
    "卷六": ["juan4", "liu4"],
    "卷七": ["juan4", "qi1"],
    "卷八": ["juan4", "ba1"],
    "卷九": ["juan4", "jiu3"],
    "卷十": ["juan4", "shi2"],
    "卷十一": ["juan4", "shi2", "yi1"],
    "卷十二": ["juan4", "shi2", "er4"],
    "卷十三": ["juan4", "shi2", "san1"],
    "卷十四": ["juan4", "shi2", "si4"],
    "卷十五": ["juan4", "shi2", "wu3"],
    "卷十六": ["juan4", "shi2", "liu4"],
    "卷十七": ["juan4", "shi2", "qi1"],
    "卷十八": ["juan4", "shi2", "ba1"],
    "卷十九": ["juan4", "shi2", "jiu3"],
    "卷二十": ["juan4", "er4", "shi2"],
    "卷三十": ["juan4", "san1", "shi2"],
    "卷四十": ["juan4", "si4", "shi2"],
    "卷五十": ["juan4", "wu3", "shi2"],
    "卷六十": ["juan4", "liu4", "shi2"],
    "卷七十": ["juan4", "qi1", "shi2"],
    "卷八十": ["juan4", "ba1", "shi2"],
    "卷九十": ["juan4", "jiu3", "shi2"],
    # 卷+positional (classical division markers of a book)
    "卷上": ["juan4", "shang4"],
    "卷中": ["juan4", "zhong1"],
    "卷下": ["juan4", "xia4"],
    "卷末": ["juan4", "mo4"],
    "卷首": ["juan4", "shou3"],
    "第一卷": ["di4", "yi1", "juan4"],
    # 第N卷 (modern ordinal citations), same juàn class as 卷N above
    "第二卷": ["di4", "er4", "juan4"],
    "第三卷": ["di4", "san1", "juan4"],
    "第四卷": ["di4", "si4", "juan4"],
    "第五卷": ["di4", "wu3", "juan4"],
    "第六卷": ["di4", "liu4", "juan4"],
    "第七卷": ["di4", "qi1", "juan4"],
    "第八卷": ["di4", "ba1", "juan4"],
    "第九卷": ["di4", "jiu3", "juan4"],
    "第十卷": ["di4", "shi2", "juan4"],
    "第十一卷": ["di4", "shi2", "yi1", "juan4"],
    "第十二卷": ["di4", "shi2", "er4", "juan4"],
    "第十三卷": ["di4", "shi2", "san1", "juan4"],
    "第十四卷": ["di4", "shi2", "si4", "juan4"],
    "第十五卷": ["di4", "shi2", "wu3", "juan4"],
    "第十六卷": ["di4", "shi2", "liu4", "juan4"],
    "第十七卷": ["di4", "shi2", "qi1", "juan4"],
    "第十八卷": ["di4", "shi2", "ba1", "juan4"],
    "第十九卷": ["di4", "shi2", "jiu3", "juan4"],
    "第二十卷": ["di4", "er4", "shi2", "juan4"],
    "上卷": ["shang4", "juan4"],
    "十万卷": ["shi2", "wan4", "juan4"],
    "查卷": ["cha2", "juan4"],  # exam paper (juàn)
    "卷起来": ["juan3", "qi3", "lai2"],  # roll (juǎn)
    # --- 差 chā (difference) / chāi (dispatch/job) ---
    "十减七的差": ["shi2", "jian3", "qi1", "de5", "cha1"],  # difference (chā)
    "公差": ["gong1", "cha1"],  # tolerance/common difference (chā)
    "差可": ["cha1", "ke3"],  # 书 barely (chā)
    "天气差暖": ["tian1", "qi4", "cha1", "nuan3"],  # 书 rather (chā)
    "差人": ["chai1", "ren2"],  # dispatch (chāi)
    # --- 散 sǎn (powder/loose) ---
    "健胃散": ["jian4", "wei4", "san3"],  # medicinal powder (sǎn)
    "丸散膏丹": ["wan2", "san3", "gao1", "dan1"],  # four medicine forms (sǎn)
    # --- 磨 mò (mill/grind) / 琢磨 zuó mo (ponder) ---
    "一盘磨": ["yi1", "pan2", "mo4"],  # grindstone (mò)
    "磨豆腐": ["mo4", "dou4", "fu5"],  # grind beans (mò)
    "磨麦子": ["mo4", "mai4", "zi5"],  # (mò)
    "琢磨": ["zuo2", "mo5"],  # ponder (zuó mo, neutral)
    # --- 过 guo5 aspect (V+过) / guō surname; PRODUCTIVE ---
    "吃过": ["chi1", "guo5"],
    "开过": ["kai1", "guo5"],
    "来过": ["lai2", "guo5"],
    "吃过亏": ["chi1", "guo5", "kui1"],
    "上过当": ["shang4", "guo5", "dang4"],  # 过 aspect + 当 dàng (上当)
    "罪过": ["zui4", "guo5"],  # (guo5 neutral)
    "过先生": ["guo1", "xian1", "sheng5"],  # surname Guō
    # --- 闷 mēn (stuffy/steep) / mèn (sulks) ---
    "太闷": ["tai4", "men1"],
    "闷一会": ["men1", "yi1", "hui4"],  # steep (mēn)
    "闷头": ["men1", "tou2"],  # 闷头大睡 (mēn)
    "闷在家": ["men1", "zai4", "jia1"],  # cooped up (mēn)
    "闷沉沉": ["men1", "chen2", "chen2"],  # (mēn)
    "生闷气": ["sheng1", "men4", "qi4"],  # sulk (mèn)
    # --- 片 piàn (piece/photo/film) / piān (拉洋片) ---
    "照片": ["zhao4", "pian4"],
    "影片": ["ying3", "pian4"],  # jieba splits 影/片; add_word pins it
    "铁片子": ["tie3", "pian4", "zi5"],
    "片子": ["pian4", "zi5"],
    "拉洋片": ["la1", "yang2", "pian1"],  # folk slide-show (piān, 现汉7)
    # --- 为 wèi (for); extends the purpose-为 block above ---
    "为吕氏": ["wei4", "lv3", "shi4"],
    "为你": ["wei4", "ni3"],
    "为他": ["wei4", "ta1"],
    "为这件事": ["wei4", "zhe4", "jian4", "shi4"],
    "为人民服务": ["wei4", "ren2", "min2", "fu2", "wu4"],
    # --- 绷 bèng (taut/crack) / běng (tense/hold back) ---
    "绷硬": ["beng4", "ying4"],
    "绷直": ["beng4", "zhi2"],
    "绷了一道缝": ["beng4", "le5", "yi1", "dao4", "feng4"],  # crack (bèng)
    "绷劲": ["beng3", "jin4"],  # hold back tension (běng)
    "绷着劲": ["beng3", "zhe5", "jin4"],  # (běng) + 着 aspect
    "绷不住": ["beng3", "bu4", "zhu4"],  # can't hold back (běng)
    # --- 搂 lōu (gather/rake/pull/tally, 现汉7) ---
    "搂柴火": ["lou1", "chai2", "huo5"],
    "搂干草": ["lou1", "gan1", "cao3"],
    "搂起袖子": ["lou1", "qi3", "xiu4", "zi5"],
    "搂着裙子": ["lou1", "zhe5", "qun2", "zi5"],
    "搂扳机": ["lou1", "ban1", "ji1"],  # pull trigger (〈方〉)
    "把账搂一搂": ["ba3", "zhang4", "lou1", "yi1", "lou1"],  # tally (〈方〉)
    # --- 扎 zā (bind/tie/bundle) ---
    "扎起来": ["za1", "qi3", "lai5"],
    "扎着皮带": ["za1", "zhe5", "pi2", "dai4"],
    "一扎干草": ["yi1", "za1", "gan1", "cao3"],  # a bundle (zā, 量词)
    "捆扎": ["kun3", "za1"],
    "绑扎": ["bang3", "za1"],
    # --- 长 cháng (long) / zhǎng (chief) ---
    "很长": ["hen3", "chang2"],
    "时间长": ["shi2", "jian1", "chang2"],
    "长时间": ["chang2", "shi2", "jian1"],
    "见长": ["jian4", "chang2"],  # excel (cháng)
    "乡长": ["xiang1", "zhang3"],  # township head (zhǎng)
    # --- 朴 pǔ (simple) / piáo (surname) / pò (tree) ---
    "诚朴": ["cheng2", "pu3"],
    "质朴": ["zhi4", "pu3"],
    "古朴": ["gu3", "pu3"],
    "朴老师": ["piao2", "lao3", "shi1"],  # surname Piáo
    "姓朴": ["xing4", "piao2"],  # (piáo)
    "朴树": ["po4", "shu4"],  # hackberry (pò)
    # --- 夫 fu5 (大夫 doctor, neutral) ---
    "大夫": ["dai4", "fu5"],
    # --- 当 dàng (以为); 我当你 = I suppose you ---
    "我当你": ["wo3", "dang4", "ni3"],  # 以为 (dàng)
    # --- 得 de5 potential-complement / dé / děi; PRODUCTIVE ---
    "拿得动": ["na2", "de5", "dong4"],  # can lift (de5)
    "办得到": ["ban4", "de5", "dao4"],  # can achieve (de5)
    "过得去": ["guo4", "de5", "qu4"],  # passable (de5)
    "退让不得": ["tui4", "rang4", "bu4", "de5"],  # 不得=can't (de5, 现汉7)
    "去得": ["qu4", "de5"],  # can go (de5)
    "要得": ["yao4", "de5"],  # OK 〈口〉 (de5)
    "还得了": ["hai2", "de2", "liao3"],  # how terrible (现汉7 得了 déliǎo 反问; cf. 还得了一个奖 dé·le)
    "值得": ["zhi2", "de2"],  # worth (dé)
    "得三个月": ["dei3", "san1", "ge4", "yue4"],  # need (děi)
    "就得": ["jiu4", "dei3"],  # must (děi)
    "得多少": ["dei3", "duo1", "shao3"],  # need how much (děi)
    # --- 垛 duò (stack/pile/量词) ---
    "麦垛": ["mai4", "duo4"],
    "砖垛": ["zhuan1", "duo4"],
    "一垛": ["yi1", "duo4"],
    "两垛": ["liang3", "duo4"],
    "垛起来": ["duo4", "qi3", "lai2"],
    "柴火垛": ["chai2", "huo5", "duo4"],
    # --- 糊 hū (plaster/涂) / hù (paste-food) ---
    "糊上": ["hu1", "shang4"],  # plaster on (hū)
    "糊墙缝": ["hu1", "qiang2", "feng4"],  # (hū)
    "糊了一层泥": ["hu1", "le5", "yi1", "ceng2", "ni2"],  # (hū)
    "芝麻糊": ["zhi1", "ma5", "hu4"],  # sesame paste (hù)
    "辣椒糊": ["la4", "jiao1", "hu4"],  # chili paste (hù)
    # --- 家 jia5 neutral suffix (N+家); PRODUCTIVE ---
    "孩子家": ["hai2", "zi5", "jia5"],
    "姑娘家": ["gu1", "niang5", "jia5"],
    # ======================================================================
    # Codex independent audit (gpt-6.2-sol) — additional real gaps from the
    # same PolyBench mismatch set (github.com/Chunhui-Lu/PolyBench), each
    # verified against 《现代汉语词典》(7th ed.). Grouped by the audited
    # character; pins the specific benchmark word/phrase. The 4 keys that
    # differed from the earlier PolyBench block (还得了/落不是/落埋怨/干号)
    # were corrected in place there.
    # ======================================================================
    # --- 得 ---
    "取得": ["qu3", "de2"],
    "必得": ["bi4", "dei3"],
    # --- 倒 ---
    "倒找": ["dao4", "zhao3"],
    "倒茶": ["dao4", "cha2"],
    "倒垃圾": ["dao4", "la1", "ji1"],
    "倒不开身": ["dao3", "bu4", "kai1", "shen1"],
    # --- 上 ---
    "早上": ["zao3", "shang5"],
    "皇上": ["huang2", "shang5"],
    # --- 着 ---
    "着人": ["zhuo2", "ren2"],
    "着即": ["zhuo2", "ji2"],
    "高着儿": ["gao1", "zhao1", "er5"],
    # --- 当 ---
    "当村": ["dang4", "cun1"],
    "当家子": ["dang4", "jia1", "zi5"],
    # --- 行 ---
    "车行": ["che1", "hang2"],
    "立身行道": ["li4", "shen1", "xing2", "dao4"],
    # --- 溜 ---
    "檐溜": ["yan2", "liu4"],
    "一溜烟": ["yi1", "liu4", "yan1"],
    "一溜风": ["yi1", "liu4", "feng1"],
    "冰溜": ["bing1", "liu4"],
    # --- 干 ---
    "河干": ["he2", "gan1"],
    # --- 哩/喳 ---
    "嘁哩喀喳": ["qi1", "li5", "ka1", "cha1"],
    # --- 哩 ---
    "嘁哩喀嚓": ["qi1", "li5", "ka1", "cha1"],
    "哩哩啦啦": ["li1", "li5", "la1", "la1"],
    # --- 喳 ---
    "嘁嘁喳喳": ["qi1", "qi1", "cha1", "cha1"],
    # --- 拉 ---
    "拉拉蛄": ["la4", "la4", "gu3"],
    "拉家常": ["la1", "jia1", "chang2"],
    "沙拉": ["sha1", "la1"],
    # --- 转 ---
    "打转": ["da3", "zhuan4"],
    "旋转": ["xuan2", "zhuan4"],
    # --- 蒙 ---
    # 发蒙 left to the layer: 现汉7 lists BOTH fāmēng (口, 犯糊涂 — 头发发蒙/
    # 直发蒙) and fāméng (识字 — 发蒙读物); the bare-word pin would kill the
    # common colloquial sense. Pin only the 识字 phrase codex cited.
    "发蒙读物": ["fa1", "meng2", "du2", "wu4"],
    "欺上蒙下": ["qi1", "shang4", "meng1", "xia4"],
    "蒙蒙亮": ["meng1", "meng1", "liang4"],
    # --- 场 ---
    "起场": ["qi3", "chang2"],
    # --- 垛 ---
    "箭垛子": ["jian4", "duo4", "zi5"],
    "柴垛": ["chai2", "duo4"],
    # --- 数 ---
    "数其罪": ["shu3", "qi2", "zui4"],
    "难以计数": ["nan2", "yi3", "ji4", "shu3"],
    # 浆糊 left to the layer (codex-audit collision): 现汉7 headword is 糨糊
    # jiàng·hu (糊 neutral); the variant 浆糊's 浆 reading is ambiguous, and
    # the pin would force one token in 糯米浆糊墙 where 浆 (paste) and 糊
    # (hú, 糊墙 per 现汉7) are separate. The 浆糊{hu} benchmark row stays a gap.
    # --- 了 ---
    "不得了": ["bu4", "de2", "liao3"],
    # --- 闷 ---
    "闷气": ["men4", "qi4"],
    "闷头儿": ["men1", "tou2", "er5"],
    # --- 相 ---
    "三相": ["san1", "xiang4"],
    "相态": ["xiang4", "tai4"],
    "外相": ["wai4", "xiang4"],
    # --- 哈 ---
    "打哈哈": ["da3", "ha1", "ha5"],
    "哈士蟆": ["ha4", "shi4", "ma2"],
    "大麻哈鱼": ["da4", "ma2", "ha3", "yu2"],
    "大马哈鱼": ["da4", "ma3", "ha3", "yu2"],
    # --- 搂 ---
    "搂头盖脸": ["lou1", "tou2", "gai4", "lian3"],
    # --- 片 ---
    "唱片儿": ["chang4", "pian1", "er5"],
    "无声片": ["wu2", "sheng1", "pian1"],
    "彩色片儿": ["cai3", "se4", "pian1", "er5"],
    # --- 把 ---
    "花把": ["hua1", "ba4"],
    "梨把": ["li2", "ba4"],
    "把子功": ["ba3", "zi5", "gong1"],
    "拜把子": ["bai4", "ba3", "zi5"],
    # --- 卷 ---
    "敦煌卷子": ["dun1", "huang2", "juan4", "zi5"],
    # --- 散 ---
    "散户": ["san3", "hu4"],
    # --- 磨 ---
    "磨房": ["mo4", "fang2"],
    # --- 家 ---
    "老人家": ["lao3", "ren2", "jia5"],
    "娘家": ["niang2", "jia5"],
    "冤家": ["yuan1", "jia5"],
    # --- 扎 ---
    "跳布扎": ["tiao4", "bu4", "zha2"],
    # --- 划 ---
    "划得着": ["hua2", "de5", "zhao2"],
    "划不着": ["hua2", "bu4", "zhao2"],
    # --- 价 ---
    "成天价": ["cheng2", "tian1", "jie5"],
    "震天价响": ["zhen4", "tian1", "jie5", "xiang3"],
    # --- 血 ---
    # 血晕 left to the layer: 现汉7 lists BOTH xiěyùn (口, 外伤红紫) and
    # xuèyùn (中医, 产后晕厥); the bare-word pin would kill the colloquial
    # sense (fixture: 摔伤血晕). Pin only the 中医 phrase codex cited.
    "产后血晕": ["chan3", "hou4", "xue4", "yun4"],
    # --- 杠 ---
    "顶门杠": ["ding3", "men2", "gang4"],
    "丝杠": ["si1", "gang4"],
    "红杠": ["hong2", "gang4"],
    # --- 肚 ---
    "腿肚子": ["tui3", "du4", "zi5"],
    "拉肚子": ["la1", "du4", "zi5"],
    "香肚": ["xiang1", "du3"],
    "小肚儿": ["xiao3", "du3", "er5"],
    # --- 拧 ---
    "拧螺丝": ["ning3", "luo2", "si1"],
    "拧不开": ["ning3", "bu4", "kai1"],
    "说拧": ["shuo1", "ning3"],
    # --- 泡 ---
    "月亮泡": ["yue4", "liang5", "pao1"],
    "豆腐泡": ["dou4", "fu5", "pao1"],
    # --- 重 ---
    "买重": ["mai3", "chong2"],
    "重写": ["chong2", "xie3"],
    "重读生": ["chong2", "du2", "sheng1"],
    # --- 累 ---
    "成千累万": ["cheng2", "qian1", "lei3", "wan4"],
    # --- 子 ---
    "子猪": ["zi3", "zhu1"],
    "枪子儿": ["qiang1", "zi3", "er5"],
    "算盘子儿": ["suan4", "pan2", "zi3", "er5"],
    "石头子儿": ["shi2", "tou5", "zi3", "er5"],
    # --- 切 ---
    "不切实际": ["bu4", "qie4", "shi2", "ji4"],
    "望闻问切": ["wang4", "wen2", "wen4", "qie4"],
    # --- 斗 ---
    "斗宿": ["dou3", "xiu4"],
    # --- 扒 ---
    "扒草": ["pa2", "cao3"],
    "扒走": ["pa2", "zou3"],
    "扒羊肉": ["pa2", "yang2", "rou4"],
    "扒白菜": ["pa2", "bai2", "cai4"],
    # --- 担 ---
    "货郎担": ["huo4", "lang2", "dan4"],
    "零担": ["ling2", "dan4"],
    # --- 奔 ---
    "嫦娥奔月": ["chang2", "e2", "ben1", "yue4"],
    # --- 空 ---
    "抽空": ["chou1", "kong4"],
    # 结结巴巴 left to the layer: 现汉7 lists 结巴 jiē•ba (no 结结巴巴
    # headword); the codex pin's jie5 for the second 结 is unsupported, and
    # the layer's default (jie1 jie1, matching danielwei gold) is right.
    # --- 调 ---
    "调拨": ["diao4", "bo1"],
    # --- 啰 ---
    "啰唣": ["luo2", "zao4"],
    "喽啰": ["lou2", "luo2"],
    # --- 宿 ---
    "整宿": ["zheng3", "xiu3"],
    "通宿": ["tong1", "xiu3"],
    # --- 头 ---
    "苗头": ["miao2", "tou5"],
    "扣头": ["kou4", "tou5"],
    "饶头": ["rao2", "tou5"],
    # --- 里 ---
    "稀里哗啦": ["xi1", "li5", "hua1", "la1"],
    "稀里糊涂": ["xi1", "li5", "hu2", "tu5"],
    "噼里啪啦": ["pi1", "li5", "pa1", "la1"],
    # --- 卡 ---
    "设卡": ["she4", "qia3"],
    # --- 处 ---
    "处处": ["chu4", "chu4"],
    # --- 地 ---
    "铺地": ["pu1", "di4"],
    "水泥地": ["shui3", "ni2", "di4"],
    # --- 色 ---
    "掉色": ["diao4", "shai3"],
    # --- 好 ---
    "偏好": ["pian1", "hao4"],
    # --- 折 ---
    "亏折": ["kui1", "she2"],
    # --- 角 ---
    "菱角": ["ling2", "jiao3"],
    "角斗士": ["jue2", "dou4", "shi4"],
    # --- 应 ---
    "应时": ["ying4", "shi2"],
    "应急需": ["ying4", "ji2", "xu1"],
    "应声而倒": ["ying4", "sheng1", "er2", "dao3"],
    # --- 抹 ---
    "抹墙": ["mo4", "qiang2"],
    "抹桌子": ["ma1", "zhuo1", "zi5"],
    # --- 供 ---
    "蜜供": ["mi4", "gong4"],
    # --- 舍 ---
    "敝舍": ["bi4", "she4"],
    "猪舍": ["zhu1", "she4"],
    "牛舍": ["niu2", "she4"],
    "舍侄": ["she4", "zhi2"],
    # --- 钢 ---
    "钢刀布": ["gang4", "dao1", "bu4"],
    # --- 炮 ---
    "炮羊肉": ["bao1", "yang2", "rou4"],
    "炮姜": ["pao2", "jiang1"],
    # --- 济 ---
    "济源": ["ji3", "yuan2"],
    "济阳": ["ji3", "yang2"],
    "济济": ["ji3", "ji3"],
    # --- 都 ---
    "瓷都": ["ci2", "du1"],
    "煤都": ["mei2", "du1"],
    # --- 涨 ---
    "昏头涨脑": ["hun1", "tou2", "zhang4", "nao3"],
    # --- 圈 ---
    "垫圈": ["dian4", "quan1"],
    # --- 弹 ---
    "弹棉花": ["tan2", "mian2", "hua5"],
    "弹羊毛": ["tan2", "yang2", "mao2"],
    "弹去": ["tan2", "qu4"],
    "弹琵琶": ["tan2", "pi2", "pa5"],
    "反弹": ["fan3", "tan2"],
    # --- 膏 ---
    "膏笔": ["gao4", "bi3"],
    "膏墨": ["gao4", "mo4"],
    # --- 撒 ---
    "海撒": ["hai3", "sa3"],
    "遗撒": ["yi2", "sa3"],
    # --- 澄 ---
    "澄浆泥": ["deng4", "jiang1", "ni2"],
    # --- 丁 ---
    "丁丁": ["zheng1", "zheng1"],
    # --- 分 ---
    "分上": ["fen4", "shang5"],
    "自分": ["zi4", "fen4"],
    "水分子": ["shui3", "fen1", "zi3"],
    # --- 号 ---
    "起床号": ["qi3", "chuang2", "hao4"],
    "号哭": ["hao2", "ku1"],
    # --- 传 ---
    "吕梁英雄传": ["lv3", "liang2", "ying1", "xiong2", "zhuan4"],
    # --- 尽 ---
    "想尽": ["xiang3", "jin4"],
    "尽其所有": ["jin4", "qi2", "suo3", "you3"],
    # --- 杆 ---
    "拉杆": ["la1", "gan1"],
    "钢笔杆": ["gang1", "bi3", "gan3"],
    "烟袋杆": ["yan1", "dai4", "gan3"],
    # --- 员 ---
    "伍员": ["wu3", "yun2"],
    # --- 刨 ---
    "刨刃": ["bao4", "ren4"],
    "平刨": ["ping2", "bao4"],
    "槽刨": ["cao2", "bao4"],
    "刨木头": ["bao4", "mu4", "tou5"],
    # --- 没 ---
    "没膝": ["mo4", "xi1"],
    "抄没": ["chao1", "mo4"],
    # --- 的 ---
    "的当": ["di2", "dang4"],
    "打的": ["da3", "di1"],
    "的姐": ["di1", "jie3"],
    # 面的 left to the layer: 现汉7 面的 miàndí (出租车) is correct but the
    # pin makes jieba cut 上面的 as 上/面的, breaking the far more common
    # 上面+的 (de5). The rare taxi sense stays a gap.
    # --- 降 ---
    "降将": ["xiang2", "jiang4"],
    "宁死不降": ["ning4", "si3", "bu4", "xiang2"],
    "一物降一物": ["yi1", "wu4", "xiang2", "yi1", "wu4"],
    # --- 咽 ---
    "声咽": ["sheng1", "ye4"],
    "悲咽": ["bei1", "ye4"],
    "咽部": ["yan1", "bu4"],
    "舌咽神经": ["she2", "yan1", "shen2", "jing1"],
    # --- 咳 ---
    "干咳": ["gan1", "ke2"],
    "百日咳": ["bai3", "ri4", "ke2"],
    # --- 种 ---
    "种麦子": ["zhong4", "mai4", "zi5"],
    "种棉花": ["zhong4", "mian2", "hua5"],
    # --- 冠 ---
    "冠上": ["guan4", "shang4"],
    "冠名权": ["guan4", "ming2", "quan2"],
    # --- 晃 ---
    "白晃晃": ["bai2", "huang3", "huang3"],
    "金晃晃": ["jin1", "huang3", "huang3"],
    # --- 晕 ---
    "眩晕": ["xuan4", "yun4"],
    "晕过去": ["yun1", "guo4", "qu5"],
    # --- 钻 ---
    "水钻": ["shui3", "zuan4"],
    "钻木取火": ["zuan1", "mu4", "qu3", "huo3"],
    # --- 扇 ---
    "隔扇": ["ge2", "shan4"],
    # --- 掺 ---
    "掺兑": ["chan1", "dui4"],
    # --- 菲 ---
    "菲酌": ["fei3", "zhuo2"],
    # --- 率 ---
    "率代表团": ["shuai4", "dai4", "biao3", "tuan2"],
    # --- 琢 ---
    "精雕细琢": ["jing1", "diao1", "xi4", "zhuo2"],
    "琢成": ["zhuo2", "cheng2"],
    # --- 属 ---
    "属文": ["zhu3", "wen2"],
    "连属": ["lian2", "zhu3"],
    # --- 熬 ---
    "熬白菜": ["ao1", "bai2", "cai4"],
    "熬豆腐": ["ao1", "dou4", "fu5"],
    # --- 瘩 ---
    "疙瘩": ["ge1", "da5"],
    # --- 褪 ---
    "褪去": ["tui4", "qu4"],
    # --- 撮 ---
    "撮子": ["zuo3", "zi5"],
    # --- 藏 ---
    "道藏": ["dao4", "zang4"],
    "藏香": ["zang4", "xiang1"],
    "藏医": ["zang4", "yi1"],
    # --- 卜 ---
    "胜败可卜": ["sheng4", "bai4", "ke3", "bu3"],
    "卜宅": ["bu3", "zhai2"],
    # --- 王 ---
    "王天下": ["wang4", "tian1", "xia4"],
    # --- 仆 ---
    "颠仆": ["dian1", "pu1"],
    # --- 爪 ---
    "棘爪": ["ji2", "zhua3"],
    "猫爪": ["mao1", "zhua3"],
    # --- 曲 ---
    "曲肱而枕": ["qu1", "gong1", "er2", "zhen3"],
    "是非曲直": ["shi4", "fei1", "qu1", "zhi2"],
    # --- 肋 ---
    "两肋": ["liang3", "lei4"],
    "左肋": ["zuo3", "lei4"],
    "肋膜": ["lei4", "mo2"],
    # --- 更 ---
    "更名改姓": ["geng1", "ming2", "gai3", "xing4"],
    # --- 肖 ---
    "酷肖": ["ku4", "xiao4"],
    # --- 吧 ---
    "吧女": ["ba1", "nv3"],
    "氧吧": ["yang3", "ba1"],
    # --- 岗 ---
    "山岗": ["shan1", "gang3"],
    # --- 泥 ---
    "泥墙": ["ni4", "qiang2"],
    "执泥": ["zhi2", "ni4"],
    # --- 荫 ---
    "余荫": ["yu2", "yin4"],
    "绿树成荫": ["lv4", "shu4", "cheng2", "yin1"],
    "绿荫": ["lv4", "yin1"],
    # --- 将 ---
    "门将": ["men2", "jiang4"],
    # --- 觉 ---
    "睡懒觉": ["shui4", "lan3", "jiao4"],
    "囫囵觉": ["hu2", "lun2", "jiao4"],
    # --- 屏 ---
    "屏迹": ["bing3", "ji4"],
    # --- 载 ---
    "三年五载": ["san1", "nian2", "wu3", "zai3"],
    # --- 涌 ---
    "河涌": ["he2", "chong1"],
    # --- 淋 ---
    "淋盐": ["lin4", "yan2"],
    "过淋": ["guo4", "lin4"],
    # --- 量 ---
    "酌量": ["zhuo2", "liang2"],
    # --- 堡 ---
    "地堡": ["di4", "bao3"],
    "汉堡包": ["han4", "bao3", "bao1"],
    # --- 强 ---
    "强笑": ["qiang3", "xiao4"],
    "强辩": ["qiang3", "bian4"],
    "强不知以为知": ["qiang3", "bu4", "zhi1", "yi3", "wei2", "zhi1"],
    # --- 缉 ---
    "缉边": ["qi1", "bian1"],
    # --- 辟 ---
    "辟易": ["bi4", "yi4"],
    "辟邪说": ["pi4", "xie2", "shuo1"],
    # --- 膀 ---
    "膀肿": ["pang1", "zhong3"],
    # --- 擂 ---
    "守擂": ["shou3", "lei4"],
    "摆擂": ["bai3", "lei4"],
    "对擂": ["dui4", "lei4"],
    # --- 露 ---
    "露拙": ["lou4", "zhuo1"],
    # --- 囊 ---
    "窝囊": ["wo1", "nang5"],
    # --- 囊/揣 ---
    "囊揣": ["nang1", "chuai4"],
    # --- 无/南 ---
    "南无": ["na1", "mo2"],
    # --- 瓦 ---
    "瓦瓦": ["wa4", "wa3"],
    # --- 中 ---
    "中意": ["zhong4", "yi4"],
    # --- 父 ---
    "庆父不死": ["qing4", "fu3", "bu4", "si3"],
    # --- 召 ---
    "召公": ["shao4", "gong1"],
    # --- 论 ---
    "上论": ["shang4", "lun2"],
    "下论": ["xia4", "lun2"],
    # --- 那 ---
    "那英": ["na1", "ying1"],
    # --- 抡 ---
    "抡材": ["lun2", "cai2"],
    # --- 芦 ---
    "油葫芦": ["you2", "hu2", "lu3"],
    # --- 还 ---
    "还书": ["huan2", "shu1"],
    # --- 囤 ---
    "囤粮": ["tun2", "liang2"],
    # --- 尾 ---
    "三尾儿": ["san1", "yi3", "er5"],
    # --- 拓 ---
    "碑拓": ["bei1", "ta4"],
    # --- 呢 ---
    "呢大衣": ["ni2", "da4", "yi1"],
    "线呢": ["xian4", "ni2"],
    # --- 帖 ---
    "留言帖": ["liu2", "yan2", "tie3"],
    # --- 侥 ---
    "僬侥": ["jiao1", "yao2"],
    # --- 券 ---
    "打券": ["da3", "xuan4"],
    # --- 挑 ---
    "挑刺": ["tiao3", "ci4"],
    "挑笔": ["tiao3", "bi3"],
    # --- 挣 ---
    "挣开": ["zheng4", "kai1"],
    # --- 削 ---
    "削面": ["xiao1", "mian4"],
    # --- 适 ---
    "南宫适": ["nan2", "gong1", "kuo4"],
    # --- 侯 ---
    "闽侯县": ["min3", "hou4", "xian4"],
    # --- 姥 ---
    "姥姥": ["lao3", "lao5"],
    # --- 给 ---
    "家给户足": ["jia1", "ji3", "hu4", "zu2"],
    "给付": ["ji3", "fu4"],
    # --- 耙 ---
    "粪耙": ["fen4", "pa2"],
    "耙开": ["pa2", "kai1"],
    # --- 贾 ---
    "书贾": ["shu1", "gu3"],
    # --- 倡 ---
    "倡优": ["chang1", "you1"],
    # --- 倔 ---
    "倔脾气": ["jue4", "pi2", "qi5"],
    "倔犟": ["jue2", "jiang4"],
    # --- 殷 ---
    "殷其雷": ["yin3", "qi2", "lei2"],
    # --- 衰 ---
    "等衰": ["deng3", "cui1"],
    # --- 悄 ---
    "忧心悄悄": ["you1", "xin1", "qiao3", "qiao3"],
    # --- 陶 ---
    "皋陶": ["gao1", "yao2"],
    # --- 笼 ---
    "笼住": ["long3", "zhu4"],
    # --- 脯 ---
    "兔脯": ["tu4", "fu3"],
    "桃脯": ["tao2", "fu3"],
    # --- 逮 ---
    "力有未逮": ["li4", "you3", "wei4", "dai4"],
    # --- 绰 ---
    "绰起": ["chao1", "qi3"],
    # --- 综 ---
    "综丝": ["zeng4", "si1"],
    # --- 椅 ---
    "椅桐": ["yi1", "tong2"],
    # --- 喝 ---
    "大喝一声": ["da4", "he4", "yi1", "sheng1"],
    # --- 曾 ---
    "何曾": ["he2", "ceng2"],
    # --- 楷 ---
    "楷树": ["jie1", "shu4"],
    # --- 蔓 ---
    "枝蔓": ["zhi1", "man4"],
    # --- 槛 ---
    "兽槛": ["shou4", "jian4"],
    "牢槛": ["lao2", "jian4"],
    # --- 蜡 ---
    "蜡祭": ["zha4", "ji4"],
    # --- 劈 ---
    "劈账": ["pi3", "zhang4"],
    # --- 燕 ---
    "燕云十六州": ["yan1", "yun2", "shi2", "liu4", "zhou1"],
    "燕青": ["yan1", "qing1"],
    # --- 瀑 ---
    "瀑河": ["bao4", "he2"],
    # --- 靡 ---
    "颓靡": ["tui2", "mi3"],
    # --- 见 ---
    "层见叠出": ["ceng2", "xian4", "die2", "chu1"],
    "层出叠见": ["ceng2", "chu1", "die2", "xian4"],
    # --- 哄 ---
    "乱哄哄": ["luan4", "hong1", "hong1"],
    # --- 遂 ---
    "毛遂自荐": ["mao2", "sui4", "zi4", "jian4"],
    "不遂": ["bu4", "sui4"],
    # --- 车 ---
    "车炮": ["ju1", "pao4"],
    # --- 艾 ---
    "惩艾": ["cheng2", "yi4"],
    # --- 术 ---
    "莪术": ["e2", "zhu2"],
    # --- 叨 ---
    "叨叨": ["dao1", "dao5"],
    # --- 作 ---
    "石作": ["shi2", "zuo1"],
    # --- 茄 ---
    "茄泥": ["qie2", "ni2"],
    # --- 参 ---
    "参须": ["shen1", "xu1"],
    # --- 栅 ---
    "木栅": ["mu4", "zha4"],
    # --- 骨 ---
    "骨头": ["gu3", "tou5"],
    # --- 桔 ---
    "桔槔": ["jie2", "gao1"],
    # --- 绿 ---
    "绿营": ["lu4", "ying2"],
    # --- 禅 ---
    "受禅": ["shou4", "shan4"],
    # --- 模 ---
    "铅模": ["qian1", "mu2"],
    # --- 嘀 ---
    "嘀里嘟噜": ["di1", "li5", "du1", "lu1"],
    # --- 镐 ---
    "鹤嘴镐": ["he4", "zui3", "gao3"],
    # --- 事 ---
    "差事": ["chai1", "shi5"],
    # --- 矫/情 ---
    "矫情自饰": ["jiao3", "qing2", "zi4", "shi4"],
    # --- 与 ---
    "与闻": ["yu4", "wen2"],
    # --- 夹 ---
    "夹克": ["jia1", "ke4"],
    # --- 伯 ---
    "伯伯": ["bo2", "bo5"],
    # --- 钥 ---
    "密钥": ["mi4", "yue4"],
    # --- 畜 ---
    "牧畜": ["mu4", "xu4"],
    # --- 葛 ---
    "葛麻": ["ge2", "ma2"],
    # --- 答 ---
    "滴答": ["di1", "da1"],
    # --- 剿 ---
    "剿说": ["chao1", "shuo1"],
    # --- 簸 ---
    "簸箩": ["bo4", "luo5"],
    # --- 坊 ---
    "豆腐坊": ["dou4", "fu5", "fang2"],
    # --- 句 ---
    "句丽": ["gou1", "li2"],
    # --- 乐 ---
    "乐手": ["yue4", "shou3"],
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

    # Keep the whole compound as one token so pypinyin looks up the phrase
    # instead of falling back to per-character defaults.
    for word in POLYPHONE_OVERRIDES:
        jieba.add_word(word, freq=1_000_000)
    # pypinyin phrase-dict format: one single-reading list per character.
    # One batched call: every load_* call retrains pypinyin's segmenter
    # (mmseg.retrain, ~60 ms per call in CPython), so a per-entry loop here
    # would retrain once per word — a per-entry loop used to cost ~39 s.
    load_phrases_dict(
        {word: [[reading] for reading in readings]
         for word, readings in POLYPHONE_OVERRIDES.items()}
    )

    load_single_dict({ord(char): readings for char, readings in SOLO_OVERRIDES.items()})
