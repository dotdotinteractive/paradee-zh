# paradee-zh

简体中文（默认） · [English](#english)

一个用 [Paradee](https://github.com/sahilmahendrakar/paradee) 方法、从
[`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)
蒸馏得到的普通话文本转语音模型。

发布模型只有一个中文音色：`zf_001`，采样率 24 kHz，默认使用
`paradee_int8_hybrid.onnx`（约 9 MB）。它保留 duration 路径和关键
synthesis-head 权重为 FP16，其余大矩阵使用 INT8。

本项目是 Paradee 的**非官方普通话衍生版**，不是上游官方语言版本。它从已发布的
Paradee v1.3 权重出发，在 Kokoro v1.1-zh teacher 数据上微调得到。

## 多音字：专门优化，减少误读

普通话一字多音极多（行、还、差、倒、为、切、炸……），通用 G2P 在词典
覆盖不到的地方常给错默认音。paradee-zh 把多音字消歧当作前端的核心工作，
而不是附带项：一张人工校对的两层 override 表（`polyphone_overrides.py`）
叠在 misaki `ZHG2P` 之上——词级表修复静态词库改错的常用词、补齐现代复合词
（空气炸锅读 zhá 油炸义，不读 zhà 炸弹义；局部地区读 dì qū 而非 de qū），
单字表钉住开放类的书面语默认音（为→wéi、切→qiē、倒→dǎo、塞→sài……），
并把 差→chà 的形容词坏义排到差值义之前。整张表对照 CPP 多音字基准
（kakaobrain/g2pM test 集，10,254 句）逐句验证，配回归门禁
（`tests/polybench_gold.json`），改表必须过测试。前端以同一份
`paradee_zh` wheel 发布，Python 包、浏览器 demo、桌面词典 worker 加载
同一产物——消歧行为跨端一致。完整机制与构造顺序契约见「文本前端」。

## 浏览器 demo

纯浏览器 demo 在 [`demo/`](demo/)，也已发布在
<https://dotdotinteractive.github.io/paradee-zh/>。用任意静态服务器打开该目录
即可：页面启动 Pyodide，安装 `paradee_zh` wheel（与桌面 worker 加载的是同一份
产物：misaki 前端加多音字 override 表），再用 ONNX Runtime Web 把输入的中文
直接合成为音频，不需要后端。

## 快速开始

```bash
pip install paradee-zh
python -m paradee_zh "你好，很高兴见到你。" -o hello.wav
```

在仓库内测试：

```bash
uv run --extra test pytest -q
PARADEE_ZH_MODEL=/path/to/paradee_int8_hybrid.onnx uv run pytest -q
```

不传 `--model-path` 时，包会从 `v1.0.0` GitHub Release 下载选定的 ONNX
模型并校验 SHA-256。Hugging Face 版本计划稍后上传，Release 资产已经可以
让包在那之前直接使用。

## Python API

```python
from paradee_zh import Paradee

tts = Paradee()  # 默认 hybrid INT8
audio = tts("今天天气真好，我们去公园散步吧。", speed=1.0)
print(tts.phonemize("你好。"))
audio, durations = tts.generate_from_phonemes(
    tts.phonemize("你好，很高兴见到你。"),
    return_durations=True,
)
```

`Paradee` 支持 `precision="hybrid"`、`"fp32"` 或 `"int8"`。plain INT8
体积最小，但 0.8x 速度下时长漂移未过门，因此默认推荐 hybrid。

## Node / 嵌入端调用

模型是单个 ONNX 图，Node 用 `onnxruntime-node`（CPU EP）推理；G2P 前端
是 Python，以单个 `paradee_zh-*.whl` 发布，在 Node 里经 Pyodide 运行。
模型文件取自 v1.0.0 Release（或本地路径），vocab 用 wheel 内附的
`config.json`。推理契约跨端一致：`phonemize(text)` → 注音+声调 → 按
vocab 映射 ids → `input_ids=[0,…,0]` 连同 `speed`（float32）、`voice`
（int64，=0）喂图 → `waveform` float32 24 kHz；单段 ≤512 phoneme
tokens，句间默认 300 ms 静默。

Node 有两种载入方式：

1. **demo 式（一次性，无缓存）**：与浏览器 demo 同一路径——起 Pyodide
   （Node 用 `pyodide` npm 包，`indexURL`/`packageCacheDir` 指向本地包
   目录即可，无需 CDN），装载随应用托管的纯 Python wheel（`paradee_zh`
   + misaki/jieba/pypinyin/pypinyin_dict/cn2an 等依赖，运行时不访问
   PyPI），`phonemize("你好")` 预热一次，再用 onnxruntime-node 跑
   `paradee_int8_hybrid.onnx`。每个进程都付一遍完整初始化，适合脚本、
   CI、一次性转换。
2. **桌面词典式（快照缓存 + 常驻）**：VocabDict 桌面词典
   （`desktop-dict/`）的方式——专用 Node 子进程 worker 独占 Pyodide +
   onnxruntime-node（stdio JSON-line 协议），不阻塞 UI 线程。首次使用
   用 Pyodide 的 `loadPackage`（而非 micropip——其异步桥对象无法被快照
   携带）装载 wheel、构建前端并 `warmup()`（含英文穿插词词典预载），
   然后把 Memory Snapshot（gzip）存到
   `<userData>/cache/tts/paradee-zh/pyodide.snapshot.gz`；快照键是
   config.json + 全部 wheel 字节的 SHA-256，wheel 升版自动失效。下次
   使用 `_loadSnapshot` 直接恢复，跳过 wheel 安装与前端构建，加载显著
   提速；worker 常驻（空闲 30 分钟回收），词典反复点读不再付启动成本。
   模型文件由下载中心放到 `<userData>/models/tts/paradee-zh/`；wheel 由
   `tools/vendor-paradee-zh.mjs` 从本仓库 vendored（与 demo 同一产物，
   sha256 记录在 vendor-manifest.json，有漂移门禁）。

## 文本前端

ONNX 图接收的是 phoneme ID，不是汉字 codepoint。包内使用 misaki 的
`ZHG2P(version="1.1")`，输出注音符号加声调数字。分句会把收尾引号和重复
标点保留在所属句子中，句子之间默认插入 300 ms 静默。

misaki 的词组词典（`pypinyin_dict`）是静态快照，加载时会覆盖 pypinyin 内置的
小词典——有时把本来正确的条目改错（分散、舍得、赢得、石磨、尽可能、当天……），
也缺现代复合词（空气炸锅）。`paradee_zh/polyphone_overrides.py` 用两层表校正
前端，已对照 CPP 多音字基准（kakaobrain/g2pM test 集，10,254 句）验证：

- `POLYPHONE_OVERRIDES`：词 → 逐字读音，注册到 jieba（固定分词）和 pypinyin
 （词组词典优先于单字默认）。恢复被 `large_pinyin` 改错的条目、补缺失常用词、
 修复 jieba 保持整词但 pypinyin 内部再切分的 token（局部地区 → `dì qū` 而非
 `de qū`）。例如「空气炸锅」读 zhá 油炸义而非 zhà 炸弹义。表里还钉了基准测试
 揪出、词典全覆盖不到的词（目的为：为纪念/为保证…；倾倒倒：倒入/倒出…；
 差值测量：年龄差/身高差…）。
- `SOLO_OVERRIDES`：钉住单字回退优先级，让开放类拿到书面语默认音：为→wéi
 （描述为/人口为系词；因为/为了/为何保持 wèi）、佛→fó、切→qiē、炸→zhá、
 倒→dǎo、塞→sài、勒→lè、葛→gě、耶→yē、椎→zhuī（与当前 pypinyin 数据一致，
 属防御性钉值），外加唯一真正的重排 差→chà（N差 bad 义：很差/成绩差/身体差；
 差值义靠条目和钉值兜底：高差/落差/温差/时差/电位差，年龄差/之差/身高差，
 误差/偏差/差距/差额/差价/差值/标准差/差不多/差劲/差一点）。对立读音的词组
 条目（仿佛/切身/爆炸/倒水/活塞/差不多/脊椎/耶稣/勒紧/葛藤）优先级不变。

在 `ZHG2P()` 构造之后应用（构造会重跑 `large_pinyin.load()` 覆盖词组条目），
`paradee_zh/g2p.py` 持有这个顺序，`phonemize()` 经由它调用。要修更多词，在该表里
加条目，然后重跑 `tools/release_frontend.py` 刷新 demo wheel。

单个未切分的句子超过 512 个 phoneme tokens 会被拒绝；长文本请先按句子
或语义切分。

## 模型文件

| 文件 | 大小 | 说明 |
|---|---:|---|
| [`paradee_int8_hybrid.onnx`](https://github.com/dotdotinteractive/paradee-zh/releases/download/v1.0.0/paradee_int8_hybrid.onnx) | 9.08 MB | 推荐默认 |
| [`paradee.onnx`](https://github.com/dotdotinteractive/paradee-zh/releases/download/v1.0.0/paradee.onnx) | 34.78 MB | FP32 参考 / 高保真 |
| [`paradee_int8.onnx`](https://github.com/dotdotinteractive/paradee-zh/releases/download/v1.0.0/paradee_int8.onnx) | 8.46 MB | 最小体积；0.8x 时长门未过 |

源码与模型发布都在 [GitHub repo](https://github.com/dotdotinteractive/paradee-zh)：
模型文件挂 `v1.0.0` Release 资产（上表为直链），Hugging Face 上传计划稍后，
当前以 Release 为准。包内已附带 `paradee_zh/config.json`，其中包含 vocab
和音色配置。

## 质量

完整数据见 [`evaluation/FINAL_REPORT.md`](evaluation/FINAL_REPORT.md)：

- fresh36：student UTMOS 3.53，teacher 3.66；student CER 0.046，teacher 0.061。
- independent65：student UTMOS 3.43，teacher 3.61；student CER 0.062，teacher 0.076。
- independent65 发布 WAV：单线程 CPU 约 82.5 倍实时。
- hybrid 图通过 65 prompts × 3 速度时长门：p95 相对漂移 0.890%，最大 1.681%。

这些指标是相对 Kokoro teacher 的蒸馏指标，不能替代人工听审。

## 样音

见 [`samples/`](samples/)，包含 fresh36 中选出的 teacher/student 对照音频。

## 训练

见 [`training/README.md`](training/README.md)。主线是：从 Paradee v1.3
初始化 → Kokoro v1.1-zh 生成 teacher → CPU 重渲染 canonical audio →
微调文本侧并加入 Tatoeba 补充 → 适配 v2 decoder head → 导出并生成
hybrid INT8。

大型 teacher shards 和中间 checkpoint 未提交仓库；语料、Tatoeba
attribution、评估提示、脚本和指标已包含。

## 许可与署名

代码采用 Apache-2.0，见 `LICENSE`、`LICENSE.paradee` 和 `NOTICE`。

部分训练句子来自 Tatoeba 贡献者，许可为
[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)。逐句署名
元数据在 `data/zh_tatoeba_attribution_v3.jsonl`，摘要见 `ATTRIBUTION.md`。

Teacher 模型只用于训练和评估，不包含在 ONNX 模型中。

> <a href="https://vocabplayer.com/download"><img src="assets/vocabdict-icon.png" width="44" alt="VocabDict"></a> **[VocabDict](https://vocabplayer.com/download)** —— 查词、背单词、雅思词汇音频训练，桌面 / 移动 / 浏览器全平台离线使用；内置中文词典的发音由 paradee-zh 驱动，多音字也读得准。**[免费下载 →](https://vocabplayer.com/download)**

---

## English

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

### Polyphones: optimized to cut misreadings

Mandarin is full of one-character-multiple-pronunciations, and stock G2P
stacks give the wrong default wherever dictionary coverage runs out.
paradee-zh treats polyphone disambiguation as core frontend work, not an
afterthought: a curated two-layer override table (`polyphone_overrides.py`)
sits on top of misaki `ZHG2P` — word-level pins repair entries the static
lexicon breaks and add modern compounds (空气炸锅 reads zhá "deep-fry",
never zhà "bomb"; 局部地区 reads dì qū, not de qū), single-char pins lock
the written-language defaults for open classes (为→wéi, 切→qiē, 倒→dǎo,
塞→sài …), and the one genuine reorder puts 差→chà's bad-sense reading
ahead of the difference sense. The table is validated sentence-by-sentence
against the CPP polyphone benchmark (kakaobrain/g2pM test set, 10,254
sentences) behind a curated regression gate (`tests/polybench_gold.json`).
The same frontend ships as the `paradee_zh` wheel the Python package,
browser demo, and desktop worker all load — disambiguation is identical on
every surface. Full mechanics in "How text is converted" below.

### Browser demo

A pure browser demo is in [`demo/`](demo/) and is also published at
<https://dotdotinteractive.github.io/paradee-zh/>. Serve that folder with any
static file server and open it in a browser; it boots Pyodide, installs the
`paradee_zh` wheel (the same artifact the desktop worker loads: misaki
frontend plus the curated polyphone overrides), then uses ONNX Runtime Web to
convert typed Chinese text to audio locally — no backend.

### Quick start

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

### Python API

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

### Node / embedded

The model is a single ONNX graph; Node runs it with `onnxruntime-node`
(CPU EP). The G2P frontend is Python, shipped as one `paradee_zh-*.whl`
and executed under Pyodide in Node. Take the model file from the v1.0.0
release (or a local path); the vocab ships inside the wheel as
`config.json`. The inference contract is the same on every surface:
`phonemize(text)` → Bopomofo + tone digits → vocab lookup →
`input_ids=[0,…,0]` fed with `speed` (float32) and `voice` (int64, =0) →
`waveform` float32 at 24 kHz; ≤512 phoneme tokens per chunk, 300 ms
silence between sentences by default.

Node has two loading modes:

1. **Demo-style (one-shot, no cache)** — the same path the browser demo
   takes: boot Pyodide (in Node, the `pyodide` npm package; point
   `indexURL`/`packageCacheDir` at the local package directory — no CDN),
   load the bundled pure-Python wheels (`paradee_zh` plus the
   misaki/jieba/pypinyin/pypinyin_dict/cn2an dependencies, hosted beside
   the app, nothing fetched from PyPI at runtime), warm up once with
   `phonemize("你好")`, then run `paradee_int8_hybrid.onnx` with
   onnxruntime-node. Every process pays the full initialization — fine
   for scripts, CI, and one-shot conversion.
2. **Desktop-dictionary style (snapshot cache + resident)** — what the
   VocabDict desktop dictionary (`desktop-dict/`) does: a dedicated Node
   child worker owns Pyodide + onnxruntime-node over a stdio JSON-lines
   protocol so the UI thread never blocks. On first use it loads the
   wheels through Pyodide's `loadPackage` (not micropip — its async
   bridge objects cannot be carried by a snapshot), builds the frontend,
   runs `warmup()` (including the English-span lexicon preload), and
   saves a Memory Snapshot (gzip) to
   `<userData>/cache/tts/paradee-zh/pyodide.snapshot.gz`; the snapshot
   key is a SHA-256 over config.json and every wheel's bytes, so a wheel
   bump invalidates it automatically. The next load restores the snapshot
   directly, skipping wheel installation and frontend construction — a
   much faster start. The worker stays resident (evicted after 30 idle
   minutes) so repeated dictionary taps never re-pay startup. The model
   file is downloaded by the app's download center into
   `<userData>/models/tts/paradee-zh/`; the wheel is vendored from this
   repo by `tools/vendor-paradee-zh.mjs` (the same artifact the demo
   installs, sha256 recorded in vendor-manifest.json behind a drift-gate
   test).

### How text is converted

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

### Model artifacts

| Artifact | Size | Notes |
|---|---:|---|
| [`paradee_int8_hybrid.onnx`](https://github.com/dotdotinteractive/paradee-zh/releases/download/v1.0.0/paradee_int8_hybrid.onnx) | 9.08 MB | Recommended default |
| [`paradee.onnx`](https://github.com/dotdotinteractive/paradee-zh/releases/download/v1.0.0/paradee.onnx) | 34.78 MB | FP32 reference / high fidelity |
| [`paradee_int8.onnx`](https://github.com/dotdotinteractive/paradee-zh/releases/download/v1.0.0/paradee_int8.onnx) | 8.46 MB | Smallest; duration gate failed at `0.8x` |

Source and model releases live on the [GitHub repo](https://github.com/dotdotinteractive/paradee-zh):
the artifacts are `v1.0.0` release assets (direct links above); a Hugging
Face upload is planned — use the release until then. The vocabulary and
voice configuration used by the package is bundled in `paradee_zh/config.json`.

### Quality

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

### Samples

See [`samples/`](samples/) for teacher/student pairs from the fresh36 set.
The full listening page and evaluation details are in
[`evaluation/FINAL_REPORT.md`](evaluation/FINAL_REPORT.md).

### Training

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

### License and attribution

The code is licensed under Apache-2.0. See `LICENSE`, `LICENSE.paradee`, and
`NOTICE`.

Some training sentences came from Tatoeba contributors under
[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). Per-sentence
attribution is in `data/zh_tatoeba_attribution_v3.jsonl` and summarized in
`ATTRIBUTION.md`.

The teacher model is used only for training and evaluation; it is not bundled
in the ONNX model.

> <a href="https://vocabplayer.com/download"><img src="assets/vocabdict-icon.png" width="44" alt="VocabDict"></a> **[VocabDict](https://vocabplayer.com/download)** — look up words, drill vocabulary, and train IELTS audio offline on desktop, mobile, and browser; built-in Chinese dictionary pronunciation is powered by paradee-zh, polyphones read right too. **[Free download →](https://vocabplayer.com/download)**