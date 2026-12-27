# paradee-zh training

This directory contains the curated training and evaluation code used to build
the Mandarin `zf_001` model. It follows the Paradee half-wise distillation
idea, but starts from released Paradee v1.3 weights instead of training the
whole model from scratch.

The inference package at the repository root is intentionally much smaller.
It only needs the exported ONNX model, misaki's Chinese frontend, NumPy, and
ONNX Runtime.

## What was trained

| Stage | Final choice |
|---|---|
| Teacher | `hexgrad/Kokoro-82M-v1.1-zh`, voice `zf_001` |
| Main corpus | 24,000 simplified Chinese sentences in `../data/zh_sents.json`; the first 200 rows are held out |
| Text side | Paradee v1.3 row-0 initialisation, then a v3 continuation using 9,995 Tatoeba supplement rows at weight `0.2` |
| Text checkpoint | `text_s+mlp_zh_lr2e4_supp_v3/step3000.pt` |
| Decoder | `head v2` adaptation, 10k steps, with a 1,200-row question/exclamation/request (QES) Tatoeba subset |
| Decoder checkpoint | `vh2zh_v3_qes5pct10k/step10000.pt` |
| Fallback decoders | `vh2zh_v3_ta_10k/step10000.pt`, `vh2zh_v3_ta_long6k/step6000.pt` |

The shipped model is a single voice. The ONNX graph accepts `input_ids`,
`speed`, and `voice`; the package always uses voice index `0`.

## Data and licences

- `../data/zh_sents.json` is a cleaned, shuffled, simplified-Chinese corpus
  derived from Chinese Wikipedia-style text. The first 200 rows are held out
  by the trainers.
- Tatoeba supplement rows are CC BY 2.0 FR. Per-sentence attribution is in
  `../data/zh_tatoeba_attribution_v3.jsonl`. The QES decoder subset and its
  source rows are in `../data/tatoeba_v3_qes5pct_selection.jsonl`.
- Evaluation prompts are in `../data/zh_final_fresh_test.json`,
  `../data/zh_independent_test.json`,
  `../data/zh_independent_test_extended.json`, and
  `../data/zh_boundary_test.json`.

Teacher waveforms are generated intermediates. They are not committed to this
repository; regenerate them with the scripts below.

## Install training dependencies

```bash
cd training
uv sync
```

The scripts assume the current working directory is `training/`. Many use
relative paths such as `data/teacher`, `data/student_cache`, and
`checkpoints`.

## 1. Initialise from released Paradee v1.3

Download `sahilmahendrakar/Paradee-8M-v1.3` first, then:

```bash
uv run python tools/make_zh_init_ckpts.py --out init
```

This creates `init/text_v13_row0.pt` and `init/dec_v13_row0.pt`.

## 2. Generate teacher intermediates

```bash
uv run python scripts/gen_teacher_zh.py 24000 zf_001 cuda
```

This writes `data/teacher/shard_*.pt` in 500-row shards. Each row contains the
phoneme IDs, duration/F0/N intermediates, text-encoder features, and a
device-rendered waveform.

## 3. Re-render canonical CPU audio

Paradee training expects the CPU decoder waveform. Run four workers in
parallel:

```bash
for worker in 0 1 2 3; do
  uv run python scripts/regen_audio_zh_parallel.py zf_001 "$worker" 4 4 &
done
wait
```

This step dominates wall-clock time on CPU. It is resumable at shard level.

## 4. Train the text side

The final text model was a continuation from the base `lr2e4` model. The
essential command shape is:

```bash
uv run python scripts/train_text.py s+mlp \
  --device cuda \
  --init-from ../init/text_v13_row0.pt \
  --steps 16000 \
  --lr 2e-4 \
  --tag _zh_lr2e4
```

Then continue with the Tatoeba supplement. The shipped v3 checkpoint used
9,995 supplement rows with `--supplement-weight 0.2`, 3,000 steps, and a
lower continuation learning rate. The exact one-off launch scripts used during
the overnight run were not retained; `evaluation/FINAL_REPORT.md` records the
selected checkpoint and metrics.

## 5. Cache student conditions and adapt the decoder

```bash
uv run python scripts/cache_student_conditions.py \
  --text checkpoints/text_s+mlp_zh_lr2e4_supp_v3/step3000.pt \
  --tag v3_step3000 --shards 48 --device cuda
```

Final decoder adaptation used the v2 head, fine STFT losses, 48 shards,
batch size 16, segment length 64, `teacher-frac 0.30`, learning rate
`2e-5`, head learning rate `5e-6`, and 10,000 steps. A 1,200-row QES subset
was added through the extra teacher/student-cache arguments in
`scripts/train_vhead.py`.

## 6. Export and quantize

```bash
uv run python scripts/export_paradee_v1_2.py \
  checkpoints/vh2zh_v3_qes5pct10k/step10000.pt \
  --text checkpoints/text_s+mlp_zh_lr2e4_supp_v3/step3000.pt \
  --out ../models/paradee-zh-v1 \
  --config ../paradee_zh/config.json \
  --voices zf_001
```

Then create the plain int8 graph and the duration-preserving hybrid:

```bash
uv run python tools/quantize_paradee_onnx.py \
  ../models/paradee-zh-v1/paradee.onnx \
  ../models/paradee-zh-v1/paradee_int8.onnx

uv run python tools/preserve_duration_fp16.py \
  ../models/paradee-zh-v1/paradee.onnx \
  ../models/paradee-zh-v1/paradee_int8.onnx \
  ../models/paradee-zh-v1/paradee_int8_hybrid.onnx \
  --extra <synthesis-head-tensor-names>
```

The shipped hybrid keeps the duration path and selected synthesis-head
initializers in FP16; the rest of the large matrices use INT8. Check the
`--extra` tensor names against the exported graph before rerunning this step.

## Evaluation

Key evaluation scripts:

- `scripts/eval_text_zh.py` and `scripts/eval_text_independent_zh.py`
- `scripts/eval_zh_full.py`
- `scripts/eval_independent_zh.py`
- `scripts/onnx_eval.py`
- `tools/eval_acoustic_float_zh.py`
- `tools/utmos_eval.py`
- `tools/asr_cer_eval.py`
- `tools/check_zh_onnx_quant.py`
- `tools/check_wav_health.py`

The final report and machine-readable metrics are in `../evaluation/`.