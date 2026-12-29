# paradee-zh

An unofficial Mandarin text-to-speech model distilled from
[`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)
with the [Paradee](https://github.com/sahilmahendrakar/paradee) method.

The shipped model is a single female Mandarin voice, `zf_001`, running at
24 kHz from a small ONNX graph. The recommended artifact is
`paradee_int8_hybrid.onnx` (about 9 MB): it preserves duration and selected
synthesis-head weights in FP16 while storing the large matrices in INT8.

This project is **not affiliated with** the upstream Paradee author. It is a
Mandarin derivative built by fine-tuning released Paradee v1.3 weights on
Kokoro v1.1-zh teacher data.

> **Made for [VocabDict](https://vocabplayer.com/download)** — paradee-zh will
> power pronunciation in VocabDict's built-in Chinese dictionaries.

## Browser demo

A pure browser demo is in [`demo/`](demo/) and is also published at
<https://dotdotinteractive.github.io/paradee-zh/>. Serve that folder with any
static file server and open it in a browser; it boots Pyodide, installs the
`paradee_zh` wheel (the same artifact the desktop worker loads: misaki
frontend plus the curated polyphone overrides), then uses ONNX Runtime Web to
convert typed Chinese text to audio locally — no backend.

## Quick start

```bash
pip install paradee-zh
python -m paradee_zh "你好，很高兴见到你。" -o hello.wav
```

From this repository, without installing the package first:

```bash
uv run --extra test pytest -q
PARADEE_ZH_MODEL=/path/to/paradee_int8_hybrid.onnx uv run pytest -q
```

The first run without `--model-path` downloads the selected ONNX model from
the `v1.0.0` GitHub release and verifies its SHA-256 checksum. A Hugging Face
upload is planned; the release assets make the package usable before then.

## Python API

```python
from paradee_zh import Paradee

tts = Paradee()  # downloads and caches the hybrid INT8 model
audio = tts("今天天气真好，我们去公园散步吧。", speed=1.0)
audio.tofile("speech.f32")  # float32, mono, 24 kHz

print(tts.phonemize("你好。"))
audio, durations = tts.generate_from_phonemes(
    tts.phonemize("你好，很高兴见到你。"),
    return_durations=True,
)
```

`Paradee` accepts `precision="hybrid"`, `"fp32"`, or `"int8"`. The plain INT8
graph is smallest, but the hybrid graph is recommended because plain INT8
showed duration drift at `0.8x` speed.

## How text is converted

The ONNX graph consumes phoneme IDs, not raw characters. The package uses
misaki's Chinese frontend, `ZHG2P(version="1.1")`, which emits Bopomofo plus
tone digits. Text is split on Chinese terminal punctuation while keeping
closing quotes and repeated punctuation with the sentence they close. Parts
are joined with a 300 ms silence by default.

`pypinyin_dict` (misaki's phrase dictionary) is a static snapshot that
overwrites pypinyin's smaller built-in dict — sometimes clobbering correct
entries (分散, 舍得, 赢得, 石磨, 尽可能, 当天 …) and missing recent compounds
(空气炸锅). A curated two-layer table in `paradee_zh/polyphone_overrides.py`
corrects the frontend; it was validated against the CPP polyphone benchmark
(kakaobrain/g2pM test set, 10,254 sentences):

- `POLYPHONE_OVERRIDES` — word → per-character readings, registered with
  jieba (pins segmentation) and pypinyin (phrase dict beats single-char
  defaults). Restores entries `large_pinyin` broke, adds missing common
  words, and fixes tokens jieba keeps whole but pypinyin re-splits
  (局部地区 → `dì qū`, not `de qū`). Example: 空气炸锅 reads `zhá` (frying)
  rather than `zhà` (bomb). The table also pins words the benchmark
  surfaced that no dictionary covers (purpose-为: 为纪念/为保证…; pour-倒:
  倒入/倒出…; 差 measurement: 年龄差/身高差…).
- `SOLO_OVERRIDES` — pins single-char fallback priorities so open classes
  get the written-language default: 为→wéi (描述为/人口为 copula;
  因为/为了/为何 keep wèi), 佛→fó, 切→qiē, 炸→zhá, 倒→dǎo, 塞→sài, 勒→lè,
  葛→gě, 耶→yē, 椎→zhuī — matching the current pypinyin data (defensive
  pins), plus the one genuine reorder 差→chà (N差 bad sense: 很差/成绩差/
  身体差; the difference sense keeps entries and pins: 高差/落差/温差/时差/
  电位差, 年龄差/之差/身高差, 误差/偏差/差距/差额/差价/差值/标准差/差不多/
  差劲/差一点). Phrase entries for the opposite readings (仿佛/切身/爆炸/
  倒水/活塞/差不多/脊椎/耶稣/勒紧/葛藤) keep priority.

Applied after `ZHG2P()` construction (construction re-runs
`large_pinyin.load()`, which overwrites phrase entries); `paradee_zh/g2p.py`
owns this ordering and `phonemize()` goes through it. Add entries to fix more
words, then re-run `tools/release_frontend.py` to refresh the demo wheel.

Single unsplit sentences longer than 512 phoneme tokens are rejected. Split
long text before calling the model.

## Model artifacts

| Artifact | Size | Notes |
|---|---:|---|
| `paradee_int8_hybrid.onnx` | 9.08 MB | Recommended default |
| `paradee.onnx` | 34.78 MB | FP32 reference / high fidelity |
| `paradee_int8.onnx` | 8.46 MB | Smallest; duration gate failed at `0.8x` |

The artifacts are published as GitHub release assets for `v1.0.0`. The
vocabulary and voice configuration used by the package is bundled in
`paradee_zh/config.json`.

## Quality

Selected results from `evaluation/FINAL_REPORT.md`:

- Fresh 36 held-out prompts: student UTMOS 3.53 vs teacher 3.66; student CER
  0.046 vs teacher 0.061.
- Independent 65 prompts: student UTMOS 3.43 vs teacher 3.61; student CER
  0.062 vs teacher 0.076.
- Independent 65 shipping WAVs: 82.5x realtime on a single CPU thread.
- The recommended hybrid graph passed a 65-prompt × 3-speed duration gate:
  p95 relative drift 0.890%, worst 1.681%.

These metrics are distillation metrics against the Kokoro teacher. They are
not a substitute for human listening.

## Samples

See [`samples/`](samples/) for teacher/student pairs from the fresh36 set.
The full listening page and evaluation details are in
[`evaluation/FINAL_REPORT.md`](evaluation/FINAL_REPORT.md).

## Training

See [`training/README.md`](training/README.md). In short:

1. Initialize from released Paradee v1.3.
2. Generate teacher intermediates with Kokoro-82M-v1.1-zh.
3. Re-render canonical CPU audio.
4. Fine-tune the text side, including a Tatoeba supplement.
5. Adapt the v2 decoder head, including a small question/exclamation/request
   subset.
6. Export FP32 ONNX and create the hybrid INT8 graph.

The large teacher shards and intermediate checkpoints are not committed.
The training corpus, Tatoeba attribution, evaluation prompts, scripts, and
metrics are included.

## License and attribution

The code is licensed under Apache-2.0. See `LICENSE`, `LICENSE.paradee`, and
`NOTICE`.

Some training sentences came from Tatoeba contributors under
[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). Per-sentence
attribution is in `data/zh_tatoeba_attribution_v3.jsonl` and summarized in
`ATTRIBUTION.md`.

The teacher model is used only for training and evaluation; it is not bundled
in the ONNX model.

## Chinese

中文说明见 [`README.zh-CN.md`](README.zh-CN.md)。