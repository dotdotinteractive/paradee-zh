# paradee-zh

一个用 Paradee 方法、从
[`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)
蒸馏得到的普通话文本转语音模型。

发布模型只有一个中文音色：`zf_001`，采样率 24 kHz，默认使用
`paradee_int8_hybrid.onnx`（约 9 MB）。它保留 duration 路径和关键
synthesis-head 权重为 FP16，其余大矩阵使用 INT8。

本项目是 Paradee 的**非官方普通话衍生版**，不是上游官方语言版本。它从已发布的
Paradee v1.3 权重出发，在 Kokoro v1.1-zh teacher 数据上微调得到。

> **为 [VocabDict](https://vocabplayer.com/download) 打造** —— paradee-zh 将用于
> VocabDict 中文内建词典的发音。

## 浏览器 demo

纯浏览器 demo 在 [`demo/`](demo/)，也已发布在
<https://dotdotinteractive.github.io/paradee-zh/>。用任意静态服务器打开该目录
即可：页面启动 Pyodide，在浏览器内用真正的 misaki 中文前端（Python）注音，
再用 ONNX Runtime Web 把输入的中文直接合成为音频，不需要后端。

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

## 文本前端

ONNX 图接收的是 phoneme ID，不是汉字 codepoint。包内使用 misaki 的
`ZHG2P(version="1.1")`，输出注音符号加声调数字。分句会把收尾引号和重复
标点保留在所属句子中，句子之间默认插入 300 ms 静默。

由于 misaki 的词组词典（`pypinyin_dict`）是静态快照，少数现代复合词和多音字
由 `paradee_zh/polyphone_overrides.py` 的 override 表校正，注音前注册到 jieba
和 pypinyin（例如「空气炸锅」读 zhá 油炸义而非 zhà 炸弹义）。要修更多词，在
该表里加条目即可。

单个未切分的句子超过 512 个 phoneme tokens 会被拒绝；长文本请先按句子
或语义切分。

## 模型文件

| 文件 | 大小 | 说明 |
|---|---:|---|
| `paradee_int8_hybrid.onnx` | 9.08 MB | 推荐默认 |
| `paradee.onnx` | 34.78 MB | FP32 参考 / 高保真 |
| `paradee_int8.onnx` | 8.46 MB | 最小体积；0.8x 时长门未过 |

模型文件发布在 `v1.0.0` GitHub Release。包内已附带
`paradee_zh/config.json`，其中包含 vocab 和音色配置。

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