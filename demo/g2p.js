/* Browser-side Mandarin G2P for paradee-zh.
 *
 * This is a small, self-contained approximation of misaki's
 * ZHG2P(version="1.1") frontend: greedy phrase matching over a compact
 * pypinyin-derived dictionary, basic tone sandhi, erhua handling, and
 * conversion from tone-numbered pinyin to Bopomofo + tone digits.
 *
 * It is intentionally dependency-free so the demo can run from a static
 * file server.  For production parity, use the Python `paradee_zh` package.
 */

const INITIALS = [
  "zh", "ch", "sh",
  "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
  "j", "q", "x", "r", "z", "c", "s",
];

const ZH_MAP = {
  b: "ㄅ", p: "ㄆ", m: "ㄇ", f: "ㄈ", d: "ㄉ", t: "ㄊ", n: "ㄋ", l: "ㄌ",
  g: "ㄍ", k: "ㄎ", h: "ㄏ", j: "ㄐ", q: "ㄑ", x: "ㄒ", zh: "ㄓ", ch: "ㄔ",
  sh: "ㄕ", r: "ㄖ", z: "ㄗ", c: "ㄘ", s: "ㄙ", a: "ㄚ", o: "ㄛ", e: "ㄜ",
  ie: "ㄝ", ai: "ㄞ", ei: "ㄟ", ao: "ㄠ", ou: "ㄡ", an: "ㄢ", en: "ㄣ",
  ang: "ㄤ", eng: "ㄥ", er: "ㄦ", i: "ㄧ", u: "ㄨ", v: "ㄩ", ii: "ㄭ",
  iii: "十", ve: "月", ia: "压", ian: "言", iang: "阳", iao: "要",
  in: "阴", ing: "应", iong: "用", iou: "又", ong: "中", ua: "穵",
  uai: "外", uan: "万", uang: "王", uei: "为", uen: "文", ueng: "瓮",
  uo: "我", van: "元", vn: "云", R: "R",
};

for (const char of ";:,.!?/—…\"()“” 12345R") {
  ZH_MAP[char] = char;
}

const NEUTRAL_FINAL_CHARS = new Set(["的", "地", "得", "了", "着", "过", "吧", "呢", "啊", "吗", "嘛", "啦", "呀", "哟", "呐", "嘛", "咧", "噻"]);
const NOT_ERHUA = new Set([
  "虐儿", "为儿", "护儿", "瞒儿", "救儿", "替儿", "有儿", "一儿", "我儿", "俺儿", "妻儿",
  "拐儿", "聋儿", "乞儿", "患儿", "幼儿", "孤儿", "婴儿", "婴幼儿", "连体儿", "脑瘫儿",
  "流浪儿", "体弱儿", "混血儿", "蜜雪儿", "舫儿", "友儿", "应采儿", "可儿", "侄儿",
  "孙儿", "侄孙儿", "女儿", "男儿", "红孩儿", "花儿", "虫儿", "马儿", "鸟儿", "猪儿",
  "猫儿", "狗儿", "少儿",
]);

function isCjk(char) {
  return char >= "\u4e00" && char <= "\u9fff";
}

function isDigit(char) {
  return char >= "0" && char <= "9";
}

function mapPunctuation(text) {
  return text
    .replace(/、/g, ", ")
    .replace(/，/g, ", ")
    .replace(/。/g, ". ")
    .replace(/．/g, ". ")
    .replace(/！/g, "! ")
    .replace(/：/g, ": ")
    .replace(/；/g, "; ")
    .replace(/？/g, "? ")
    .replace(/«/g, ' “')
    .replace(/»/g, '” ')
    .replace(/《/g, ' “')
    .replace(/》/g, '” ')
    .replace(/「/g, ' “')
    .replace(/」/g, '” ')
    .replace(/【/g, ' “')
    .replace(/】/g, '” ')
    .replace(/（/g, " (")
    .replace(/）/g, ") ")
    .trim();
}

const DIGITS = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];
const UNITS = ["", "十", "百", "千"];
const BIG_UNITS = ["", "万", "亿", "兆"];

function chineseIntegerDigits(value) {
  return String(value).split("").map((digit) => DIGITS[Number(digit)]).join("");
}

function sectionToChinese(section) {
  const digits = String(section).padStart(4, "0").split("").map(Number);
  let result = "";
  let zeroPending = false;
  for (let i = 0; i < 4; i++) {
    const digit = digits[i];
    const unit = UNITS[3 - i];
    if (digit === 0) {
      if (result) zeroPending = true;
      continue;
    }
    if (zeroPending) {
      result += "零";
      zeroPending = false;
    }
    if (!(section < 20 && i === 2 && digit === 1)) {
      result += DIGITS[digit];
    }
    result += unit;
  }
  return result;
}

function arabicIntegerToChinese(value) {
  if (value === 0) return "零";
  if (value < 0) return "负" + arabicIntegerToChinese(-value);
  const sections = [];
  let remaining = value;
  let index = 0;
  while (remaining > 0) {
    sections.push(remaining % 10000);
    remaining = Math.floor(remaining / 10000);
    index++;
  }
  let result = "";
  let needZero = false;
  for (let i = sections.length - 1; i >= 0; i--) {
    const section = sections[i];
    if (section === 0) {
      if (result && i > 0) needZero = true;
      continue;
    }
    if (needZero) {
      result += "零";
      needZero = false;
    }
    result += sectionToChinese(section) + BIG_UNITS[i];
  }
  return result;
}

function arabicNumberToChinese(raw) {
  if (raw.includes(".")) {
    const [intPart, fracPart] = raw.split(".");
    const intChinese = intPart === "0" ? "零" : arabicIntegerToChinese(Number(intPart));
    return `${intChinese}点${fracPart.split("").map((digit) => DIGITS[Number(digit)]).join("")}`;
  }
  // Years and other four-digit codes are read digit by digit in this demo.
  if (/^\d{4}$/.test(raw)) return chineseIntegerDigits(raw);
  return arabicIntegerToChinese(Number(raw));
}

function convertDigits(text) {
  return text.replace(/\d+(?:\.\d+)?/g, arabicNumberToChinese);
}

function splitInitialFinal(syllable) {
  const match = syllable.match(/^(.+?)([1-5])$/);
  if (!match) return null;
  const base = match[1];
  const tone = match[2];

  if (base.startsWith("yu")) {
    return { initial: "", final: `v${base.slice(2)}${tone}` };
  }
  if (base.startsWith("y")) {
    const rest = base.slice(1);
    const finalBase = base === "yi"
      ? "i"
      : base === "yong"
        ? "iong"
        : rest.startsWith("i")
          ? rest
          : `i${rest}`;
    return { initial: "", final: `${finalBase}${tone}` };
  }
  if (base.startsWith("w")) {
    return { initial: "", final: base === "wu" ? `u${tone}` : `u${base.slice(1)}${tone}` };
  }
  for (const initial of INITIALS) {
    if (!base.startsWith(initial)) continue;
    let finalBase = base.slice(initial.length);
    if (finalBase === "i" && ["z", "c", "s"].includes(initial)) finalBase = "ii";
    if (finalBase === "i" && ["zh", "ch", "sh", "r"].includes(initial)) finalBase = "iii";
    if (["j", "q", "x"].includes(initial)) {
      if (finalBase === "ue") finalBase = "ve";
      if (finalBase === "iu") finalBase = "iou";
      if (finalBase === "ui") finalBase = "iou";
      if (finalBase === "un") finalBase = "vn";
      if (finalBase === "uan") finalBase = "van";
      if (finalBase === "uang") finalBase = "iong";
    }
    if (["ch", "sh", "zh"].includes(initial) && finalBase === "un") finalBase = "uen";
    if (finalBase === "ui") finalBase = "uei";
    if (finalBase === "iu") finalBase = "iou";
    return { initial, final: `${finalBase}${tone}` };
  }
  return { initial: "", final: `${base}${tone}` };
}

function convertSyllable(syllable) {
  const split = splitInitialFinal(syllable);
  if (!split) return "❓";
  let result = "";
  if (split.initial) result += ZH_MAP[split.initial] ?? "❓";
  const finalMatch = split.final.match(/^(.+?)([1-5])$/);
  if (!finalMatch) return "❓";
  const [, finalBase, tone] = finalMatch;
  if (finalBase.includes("R")) {
    const before = finalBase.slice(0, finalBase.indexOf("R"));
    result += (ZH_MAP[before] ?? "❓") + "R" + tone;
  } else {
    result += (ZH_MAP[finalBase] ?? "❓") + tone;
  }
  return result;
}

function setTone(syllable, tone) {
  return syllable.replace(/[1-5]$/, tone);
}

function applyToneSandhi(units) {
  // units: [{ text, chars: string[], syllables: string[] }]
  for (const unit of units) {
    const syllables = unit.syllables;
    if (syllables.length === 0) continue;

    // 不 + tone-4 -> bu2.
    syllables.forEach((syllable, index) => {
      if (syllable === "bu4" && index + 1 < syllables.length && syllables[index + 1].endsWith("4")) {
        syllables[index] = "bu2";
      }
    });
    // 一 + tone-4/5 -> yi2; otherwise yi4 in ordinary words.
    const onlyYiAndDigits = [...unit.text].every((char) => char === "一" || isDigit(char));
    if (!onlyYiAndDigits) {
      syllables.forEach((syllable, index) => {
        if (syllable !== "yi1" || index + 1 >= syllables.length) return;
        const nextTone = syllables[index + 1].at(-1);
        syllables[index] = nextTone === "4" || nextTone === "5" ? "yi2" : "yi4";
      });
    }
    // Two-syllable third-tone sandhi.
    if (syllables.length === 2 && syllables.every((s) => s.endsWith("3"))) {
      syllables[0] = setTone(syllables[0], "2");
    }
    // Neutral tone for common particles and 的/地/得.
    const lastChar = unit.chars.at(-1);
    if ((NEUTRAL_FINAL_CHARS.has(lastChar) || lastChar === "个" || unit.text === "行李") && !syllables.at(-1).endsWith("5")) {
      syllables[syllables.length - 1] = setTone(syllables.at(-1), "5");
    }
    if ((lastChar === "们" || lastChar === "子") && unit.chars.length > 1) {
      syllables[syllables.length - 1] = setTone(syllables.at(-1), "5");
    }
  }
  // Approximate third-tone sandhi across adjacent syllables in a Chinese run.
  // This covers common two-syllable words such as 你好 without needing jieba.
  const positions = [];
  for (const unit of units) {
    for (let i = 0; i < unit.syllables.length; i++) positions.push([unit, i]);
  }
  for (let i = 0; i + 1 < positions.length; i++) {
    const [unit, index] = positions[i];
    const [, nextIndex] = positions[i + 1];
    const nextUnit = positions[i + 1][0];
    if (unit.syllables[index].endsWith("3") && nextUnit.syllables[nextIndex].endsWith("3")) {
      unit.syllables[index] = setTone(unit.syllables[index], "2");
      i++;
    }
  }
  return units;
}

function applyErhua(units) {
  for (const unit of units) {
    const chars = unit.chars;
    const syllables = unit.syllables;
    if (chars.length < 2 || chars.at(-1) !== "儿") continue;
    const lastTwo = chars.slice(-2).join("");
    if (NOT_ERHUA.has(lastTwo) || !/^(er2|er5)$/.test(syllables.at(-1))) continue;
    const previous = syllables.at(-2);
    const match = previous.match(/^(.+?)([1-5])$/);
    if (!match) continue;
    syllables[syllables.length - 2] = `${match[1]}R${match[2]}`;
    syllables.pop();
    chars.pop();
  }
  return units;
}

function phonemizeChinese(run, dictionary) {
  const units = [];
  let index = 0;
  while (index < run.length) {
    let matched = null;
    for (let length = Math.min(4, run.length - index); length >= 2; length--) {
      const candidate = run.slice(index, index + length);
      if (dictionary.phrases[candidate]) {
        matched = { text: candidate, syllables: [...dictionary.phrases[candidate]] };
        break;
      }
    }
    if (!matched) {
      const char = run[index];
      const reading = dictionary.singles[char];
      matched = reading
        ? { text: char, syllables: [reading] }
        : { text: char, syllables: ["❓"] };
    }
    matched.chars = [...matched.text];
    units.push(matched);
    index += matched.text.length;
  }

  applyErhua(applyToneSandhi(units));
  const parts = [];
  for (const unit of units) {
    const converted = unit.syllables.map(convertSyllable).join("");
    if (converted) parts.push(converted);
  }
  return parts.join("/");
}

export function sentenceParts(text) {
  const END = new Set("。！？!?…");
  const CLOSE = new Set("”’\"'」』）)]〉》");
  const source = String(text).trim();
  if (!source) return [];
  const parts = [];
  let start = 0;
  let index = 0;
  while (index < source.length) {
    if (!END.has(source[index])) {
      index += 1;
      continue;
    }
    let end = index + 1;
    while (end < source.length && (END.has(source[end]) || CLOSE.has(source[end]))) end += 1;
    const part = source.slice(start, end).trim();
    if (part) parts.push(part);
    start = end;
    index = end;
  }
  const tail = source.slice(start).trim();
  if (tail) parts.push(tail);
  return parts.length ? parts : [source];
}

export function phonemize(text, dictionary) {
  const normalized = convertDigits(mapPunctuation(text));
  let output = "";
  let buffer = "";
  const flush = () => {
    if (!buffer) return;
    const converted = phonemizeChinese(buffer, dictionary);
    if (converted) output += (output && !output.endsWith("/") && !output.endsWith(" ") ? "/" : "") + converted;
    buffer = "";
  };
  for (const char of normalized) {
    if (isCjk(char)) {
      buffer += char;
    } else {
      flush();
      if (char === " ") {
        if (output && !output.endsWith(" ")) output += " ";
      } else if (/[A-Za-z]/.test(char)) {
        // The teacher's English-less zh frontend marks English as ❓, which
        // the model vocabulary drops.  Keep the demo's focus on Mandarin.
      } else {
        output += char;
      }
    }
  }
  flush();
  return output;
}

export function phonemeIds(phonemes, vocab) {
  const ids = [...phonemes].filter((char) => char in vocab).map((char) => vocab[char]);
  if (!ids.length) throw new Error("no speakable phonemes in input");
  return [0, ...ids, 0];
}