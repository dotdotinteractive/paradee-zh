# Mandarin Paradee zh v1 最终评估与交接报告

日期：2026-12-27  
状态：**可发布**。推荐默认部署 `paradee_int8_hybrid.onnx`；最高保真或调试时可用 `paradee.onnx`。

> 本报告保留原始训练 workspace 的路径记录。开源仓库中，模型文件发布在 GitHub
> Release `v1.0.0`，推理包使用 `paradee_zh/config.json`，语料与评估数据位于
> `data/`，训练脚本位于 `training/`。

## 1. 发布产物

权威目录：`models/paradee-zh-v1/`

| 文件 | 大小 | 用途 |
|---|---:|---|
| `paradee.onnx` | 34.78 MB / 33.17 MiB | fp32 参考/高保真图 |
| `paradee_int8_hybrid.onnx` | 9.08 MB / 8.66 MiB | **推荐发布图**：大矩阵 int8，duration 与关键 synthesis-head 张量 fp16 |
| `paradee_int8.onnx` | 8.46 MB / 8.07 MiB | 最小 int8 对照图；**不建议默认发布**，因为 0.8x 时长门未过 |
| `config.json` | 2.9 KB | zh vocab/voice/采样率配置 |
| `LICENSE.paradee` | 12 KB | Paradee Apache-2.0 许可证 |
| `ATTRIBUTION.md` | 1.4 KB | 数据与许可 attribution 摘要 |
| `zh_tatoeba_attribution_v3.jsonl` | 2.9 MB | Tatoeba 逐句 attribution/license/source metadata |
| `release_metrics.json` | 43 KB | 机器可读最终指标汇总 |
| `quant_check65_hybrid.json` / `quant_check65_plain.json` | 各约 215 KB | 65x3 量化时长审计明细 |
| `noise_input_parity.json` | 9 KB | 固定噪声 ONNX parity 审计 |
| `checksums.sha256` | - | 发布文件 SHA256 |

原始非 QES 10k 导出备份仍在 `models/paradee-zh-v1-orig10k-backup/`。实验性 staging 目录 `models/paradee-zh-v1-qes5pct/` 仍保留 duration-only/full-head 等变体，但不是权威发布目录。

## 2. 最终训练组合

| 组件 | checkpoint |
|---|---|
| 文本侧 | `checkpoints/text_s+mlp_zh_lr2e4_supp_v3/step3000.pt` |
| decoder | `checkpoints/vh2zh_v3_qes5pct10k/step10000.pt` |
| 回退 decoder 1 | `checkpoints/vh2zh_v3_ta_10k/step10000.pt` |
| 回退 decoder 2 | `checkpoints/vh2zh_v3_ta_long6k/step6000.pt` |

关键训练配置：

- teacher：`hexgrad/Kokoro-82M-v1.1-zh`，voice `zf_001`。
- 主语料：24,000 条简体中文 Wikipedia 风格句子，前 200 条仅作 heldout。
- 文本侧 v3 continuation：从 base step16000 继续 3000 steps，lr `5e-5`；加入 9,995 条过滤后的 Tatoeba 会话补充，supplement weight `0.2`。
- 最终 decoder adaptation：`head v2`、`fine-stft`、48 shards、batch 16、seg 64、`teacher-frac 0.30`、lr `2e-5`、head-lr `5e-6`、10k steps。
- QES 子集：1,200 条 question/exclamation/request 型 Tatoeba 句，相对 23,800 主训练行约 4.8%（实验名 `qes5pct`）。这是 decoder adaptation 的低比例补充，不是另一次文本侧训练。
- 主 corpus teacher waveform 为已验证混合 CPU/CUDA provenance；详见 `AGENTS.md` 和 `data/teacher/cuda_accepted_manifest.json`。

## 3. 为什么采用 QES decoder

声学距离指标均为越低越好；`sa45_35` 是主要 silence-aware 指标，`legacy_dtw` 是旧 DTW 对照。

| 集合 | GAN15 | long6k | orig10k | **qes5pct** |
|---|---:|---:|---:|---:|
| fresh36 `sa45_35` | 0.369044 | 0.365139 | 0.363769 | **0.362074** |
| fresh36 `legacy_dtw` | 0.695454 | 0.685419 | 0.683796 | **0.677278** |
| independent65 `sa45_35` | 0.367104 | 0.360447 | 0.359748 | **0.355474** |
| independent65 `legacy_dtw` | 0.713008 | 0.700512 | 0.699499 | **0.682995** |

成对 bootstrap 证据：

- fresh36，qes5pct − orig10k：`sa45 -0.001696`，95% CI `[-0.002958,-0.000574]`；`legacy -0.006518`。
- fresh36，qes5pct − seed control：`sa45 -0.001215`，95% CI `[-0.002514,-0.000052]`；`legacy -0.006125`。
- independent65，qes5pct − orig10k：`sa45 -0.004274`，95% CI `[-0.006634,-0.002174]`；`legacy -0.016504`。
- independent65，qes5pct − seed control：`sa45 -0.003595`，95% CI `[-0.005745,-0.001706]`；`legacy -0.017095`。
- 独立 seed42 复制实验方向一致：fresh36 `sa45 -0.001539` CI `[-0.002809,-0.000354]`；independent65 `sa45 -0.003791` CI `[-0.005717,-0.002016]`。

收益集中在设计目标类别，而 neutral/wiki 基本不变（independent65 `sa45`，越低越好）：

| 类别 | orig10k | seedctl | qes5pct |
|---|---:|---:|---:|
| question | 0.4169 | 0.4166 | **0.4000** |
| exclamation | 0.4375 | 0.4373 | **0.4273** |
| short | 0.4542 | 0.4542 | **0.4446** |
| wiki-independent | 0.3157 | 0.3152 | 0.3158 |

Torch UTMOS/CER：

| 集合 | teacher UTMOS | qes UTMOS | orig UTMOS | qes CER | orig CER |
|---|---:|---:|---:|---:|---:|
| fresh36 | 3.659994 | **3.529889** | 3.517498 | **0.046404** | 0.049490 |
| independent65 | 3.608340 | 3.432191 | 3.432375 | **0.061715** | 0.062035 |
| heldout48 | 3.484818 | 3.297090 | 3.295641* | 0.071452 | 0.071452* |

\* heldout48 的第三/第五列是同 recipe seed control，不是单独重评的 orig10k；CER 与 QES 完全相同。orig10k 的 fresh/independent 结论不受影响。qes 在 fresh UTMOS 略好、independent UTMOS 持平、CER 不退化；结合声学优势，正式采用 qes5pct。

## 4. 文本侧指标

step3000 文本侧不是以 acoustic checkpoint metric 直接挑选，而是兼顾 F0/duration 独立集指标与端到端声学结果后锁定。

| 指标 | heldout200 | independent182 |
|---|---:|---:|
| duration MAE frames | 0.10686 | 0.14142 |
| duration exact | 0.90859 | 0.88127 |
| p95 abs frame-ratio error | 0.03283 | 0.04124 |
| F0 L1 Hz | 3.7557 | 5.1776 |
| voiced F0 L1 Hz | 4.5770 | 6.4928 |
| N L1 | 0.11110 | 0.14547 |
| ASR feature cosine | 0.97794 | 0.97345 |

端到端时长误差受文本侧主导，各 decoder 候选几乎一致；fresh36 p95 约 2.96–3.00%，heldout48 约 3.82%，independent65 约 3.75%，均低于 5% 门禁。

## 5. ONNX 量化裁决

### 5.1 推荐图

推荐：`paradee_int8_hybrid.onnx`。

它是 staging 中的 `paradee_int8_duration_headfp16.onnx` 的发布命名副本：duration path + 关键 synthesis head 张量保留 fp16，其余大矩阵 int8。选择它的原因：

1. duration-only hybrid 虽修复时长漂移，但 fresh UTMOS 低于 fp32/head hybrid。
2. 两轮独立随机噪声 render 的平均 UTMOS：
   - fp32：`3.5106`
   - **head hybrid：`3.5104`**
   - full-head hybrid：`3.5020`
   - plain int8：`3.4945`
   - duration-only hybrid：`3.4897`
3. fresh36 CER 在所有 ONNX 变体间完全相同：`0.046404`；数字归一化后 `0.006299`。
4. head hybrid 只比 plain int8 大约 0.62 MB，但获得更稳定的质量/时长权衡。

UTMOS 对随机噪声敏感；首轮 fp32 `3.5259`、次轮 `3.4952` 就说明单轮差异不应过度解读。两轮均值下 head hybrid 与 fp32 基本重合，因此采用 head hybrid。`fullhead` 实验变体没有表现出更好的感知指标，且体积更大，未纳入权威目录。

### 5.2 duration consistency 门禁

门禁：0.8/1.0/1.2x 三档，65 prompts，每档 p95 relative drift ≤1%，worst ≤2%（很短片段允许一个 frame），并检查 split parts。

| int8 图 | mean abs drift | p95 abs drift | max abs drift | p95 ratio err | max ratio err | 结论 |
|---|---:|---:|---:|---:|---:|---|
| plain | 28.72 ms | 150 ms | 225 ms | 1.557% | 2.579% | **失败** |
| hybrid（duration+head fp16） | 10.64 ms | 50 ms | 100 ms | **0.890%** | **1.681%** | **通过** |

hybrid 分速度 p95 ratio error：

- 0.8x：0.948%
- 1.0x：0.889%
- 1.2x：0.763%

split parts 单独检查同样满足门禁。plain int8 的失败集中在 0.8x：mean 62.3 ms、p95 220 ms、max 225 ms。因此 plain 只保留为最小体积对照，不作为默认发布建议。

### 5.3 export/parity/PCM 检查

- torch/export 同噪声 smoke parity：长度完全一致，最大绝对差 `1.20e-4`。
- 固定噪声 diagnostic graph（fp32 ORT vs torch）：所有长度差为 0；mean abs diff 最大 `1.28e-5`；p999 最大 `2.46e-4`；最低 SNR `64.2 dB`。
- 单一 outlier：held1、0.8x、11.192s 处一个样本 max abs diff `0.0010069`，仅 1 个样本超过 `1e-3`；同点 torch `0.092187` vs ORT `0.091180`。这是孤立数值累积点，无长度错误、无成片错误、无系统性偏差，已记录于 `noise_input_parity.json`。
- float/PCM16 评分器 robustness：无 cache miss；重复指标完全一致；mean absolute movement 约 `3.5e-5–4.3e-5`，p95 低于 `8.51e-5`，满足 scorer/cache 稳定性门槛。

### 5.4 最终发布图 independent65 shipping WAV 验证

使用权威路径 `models/paradee-zh-v1/paradee_int8_hybrid.onnx` 对 65 条 independent prompts 实际渲染；输出全部为 PCM16 mono 24 kHz WAV。

| 指标 | 结果 | 对照/解释 |
|---|---:|---|
| render speed | **82.5x realtime** | 360.4s 音频 / 4.37s 推理，单线程 CPU |
| student UTMOS | **3.432945** | teacher 3.608340；torch qes 3.432191，ONNX-torch diff `+0.000755` |
| student CER | **0.063958** | torch qes 0.061715，回归 `+0.224` 个百分点，低于 1pp 门；teacher 0.076310 |
| nonum CER | **0.039247** | teacher 0.054116 |
| audio health | **通过** | 130 个 teacher/student WAV 全部 finite/unclipped，clip count 0，max peak 0.5407 |

这一步验证的是实际 shipping PCM16 WAV，而不是仅验证内存中的 float tensor。

## 6. 性能与边界行为

单线程 ONNX Runtime CPU（受机器负载影响）：

- fresh36 fp32：约 68.8x realtime
- fresh36 hybrid：第一轮约 79.2x，第二轮约 83.6x；量化一致性脚本中 speed1 约 85.5x
- independent65 hybrid：约 82.5x realtime
- boundary hybrid：约 71.4x realtime

boundary 10/10 通过，包括：

- 4 条 very short；
- quote dialogue split 与多句 split；
- 数字/多音字；
- ASCII mix；
- pause punctuation；
- long near-limit：507 tokens，30.65s 音频。

超过限制的行为明确：单个 unsplit sentence 若编码后超过 512 tokens，会以清晰错误拒绝，例如 514 tokens：`ValueError: sentence too long for Paradee: 514 tokens > 512`。调用方必须在送入模型前按句子/语义切分；仓库 CLI 已经用 `zh_sentence_split.sentence_parts` 做标点/引号感知切分并插入 300ms pause。

音频健康：fresh 与 boundary ONNX 输出全部 finite/unclipped；最大 peak 约 `0.53–0.55`，clip count 0，RMS 正常。

## 7. 样音与试听页

试听页：`paradee_zh_final_listening.html`

包含：

1. torch fresh36 teacher/student；
2. ONNX fp32 fresh36；
3. ONNX hybrid fresh36；
4. torch independent65；
5. ONNX hybrid independent65；
6. ONNX hybrid boundary。

页面内 486 个音频链接均已验证存在。可直接用浏览器打开：

```bash
xdg-open /home/hank/paradee-zh-train/paradee_zh_final_listening.html
```

补充目录：

- torch final：`out/fresh_qes5pct_v3/`
- independent65：`out/ind_qes5pct_v3/`
- ONNX fp32 fresh：`out/onnx_final_qes_fresh_fp32/`
- ONNX hybrid fresh：`out/onnx_final_qes_fresh_headhybrid/`
- ONNX hybrid independent65：`out/onnx_final_ind65_hybrid/`
- ONNX hybrid boundary：`out/onnx_final_qes_boundary_headhybrid/`

## 8. 推理用法

环境：

```bash
cd /home/hank/paradee-zh-train
PY=/tmp/kokoro-zh/bin/python
export PYTHONPATH=/home/hank/VoxCPM/.venv/lib/python3.12/site-packages:/tmp/kokoro-zh/lib/python3.12/site-packages
```

单句：

```bash
$PY scripts/infer_zh_onnx.py \
  models/paradee-zh-v1/paradee_int8_hybrid.onnx \
  '你好。今天天气不错。' \
  -o /tmp/paradee.wav --threads 1
```

批量：

```bash
$PY scripts/batch_infer_zh_onnx.py \
  models/paradee-zh-v1/paradee_int8_hybrid.onnx \
  --data data/zh_final_fresh_test.json \
  --out out/example_batch --threads 1
```

注意：ONNX 图本身接收的是 phoneme ids、speed、voice，不直接做完整前端。仓库脚本使用 `misaki[zh]`/Kokoro zh G2P 完成文本规范化、拼音/注音转换、数字展开和分句。若集成到产品，应复用或等价实现该前端，不能只把汉字 codepoint 喂给模型。

## 9. 已知限制与风险

1. 当前只有一个 voice：`zf_001`。
2. 训练/评估主要由合成 teacher 驱动；缺少真实人工盲听打分。UTMOS/CER/声学距离不能替代最终产品听审。
3. acoustic gain 在 fresh36 很小但统计显著，在 independent65 更明显；不要把它宣传成大幅整体音质提升。更准确的表述是：question/exclamation/short conversational prosody 的独立集表现有稳健小 improvement。
4. ONNX 输出包含随机噪声成分；同一文本重复合成不会逐样本一致。这是模型设计的一部分，不是回归。
5. plain int8 图在低速度下时长漂移超门，不应用作默认生产图。
6. 输入长度上限是单句 512 phoneme tokens；更长输入必须预先切分。
7. 英文混入不是当前 Mandarin 模型的主要目标；ASCII mix 能运行，但英语发音质量不作为发布承诺。

## 10. Attribution / license

Tatoeba supplement rows are licensed CC BY 2.0 FR. 因为最终文本侧使用了 Tatoeba 补充，并且 decoder QES 子集也来自 Tatoeba，发布时必须随包提供：

- `ATTRIBUTION.md`
- `zh_tatoeba_attribution_v3.jsonl`

Paradee license text is `LICENSE.paradee`。teacher `hexgrad/Kokoro-82M-v1.1-zh` 只用于训练/评测，不包含在发布 ONNX 中。

## 11. 复现/审计入口

核心脚本与数据：

- 导出：`scripts/export_paradee_v1_2.py`
- 量化 preservation：`tools/preserve_duration_fp16.py`
- 通用量化 transform（本次 audit 抽出）：`tools/quantize_paradee_onnx.py`
- 推理：`scripts/infer_zh_onnx.py` / `scripts/batch_infer_zh_onnx.py`
- 量化 duration audit：`tools/quant_duration_audit65.py`
- acoustic scorer：`tools/acoustic_float_eval.py` / `tools/acoustic_compare.py`
- CER：`tools/asr_cer_eval.py`
- UTMOS：`tools/utmos_eval.py`
- 音频健康：`tools/check_audio_health.py`
- 试听页：`tools/write_zh_listening_page.py`

机器可读汇总：`models/paradee-zh-v1/release_metrics.json` 与 `reports/release_metrics.json`。
