"""Compare Mandarin Paradee fp32/int8 ONNX duration behaviour and CPU speed.
usage: check_zh_onnx_quant.py MODEL_DIR [--data data/zh_independent_test_extended.json] [--n 24] [--out JSON]
Duration/sample-count comparisons are meaningful even though unvoiced noise is stochastic; waveform equality is not.
"""
import argparse, json, os, re, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, onnxruntime as ort
from kokoro import KPipeline
import sys; sys.path.insert(0,"scripts")
from zh_sentence_split import sentence_parts

ap = argparse.ArgumentParser(); ap.add_argument("model_dir"); ap.add_argument("--data", default="data/zh_independent_test_extended.json")
ap.add_argument("--n", type=int, default=24); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--out", default=""); ap.add_argument("--int8-name", default="paradee_int8.onnx", help="quantized ONNX filename inside MODEL_DIR")
A = ap.parse_args()
items = json.load(open(A.data, encoding="utf-8"))[:A.n]
pipe = KPipeline(lang_code="z", device="cpu", repo_id="hexgrad/Kokoro-82M-v1.1-zh"); vocab = pipe.model.vocab

def parts_for(text):
    return sentence_parts(text)

def ids_for(part):
    ps, _ = pipe.g2p(part.strip())
    return np.array([[0, *[vocab[c] for c in ps if c in vocab], 0]], dtype=np.int64), ps

def load(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = A.threads; so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

def run(sess, ids, speed):
    feed = {"input_ids": ids, "speed": np.array([speed], np.float32)}
    if any(x.name == "voice" for x in sess.get_inputs()): feed["voice"] = np.array([0], np.int64)
    t = time.perf_counter(); y = sess.run(None, feed)[0][0]; dt = time.perf_counter() - t
    return int(len(y)), dt

models = {k: load(os.path.join(A.model_dir, fn)) for k, fn in (("paradee.onnx", "paradee.onnx"), ("paradee_int8.onnx", A.int8_name)) if os.path.exists(os.path.join(A.model_dir, fn))}
rows = []
for i, item in enumerate(items):
    parts = []
    for p in parts_for(item["text"]): parts.append((p, *ids_for(p)))
    for speed in (0.8, 1.0, 1.2):
        rec = {"i": i, "cat": item.get("cat", ""), "text": item["text"], "speed": speed, "parts": len(parts)}
        for name, sess in models.items():
            samples = infer = 0
            ph = []; part_samples = []
            for part, ids, ps in parts:
                s, dt = run(sess, ids, speed); samples += s; infer += dt; ph.append(ps); part_samples.append(s)
            rec[name] = {"samples": samples, "ms": samples / 24, "infer_sec": infer, "xrt": (samples / 24000) / max(infer, 1e-9), "part_samples": part_samples}
        if len(models) == 2:
            a = rec["paradee.onnx"]["samples"]; b = rec["paradee_int8.onnx"]["samples"]
            rec["int8_minus_fp32_ms"] = (b - a) / 24
            rec["int8_abs_len_ratio_err"] = abs(b / max(a, 1) - 1)
            ap = rec["paradee.onnx"]["part_samples"]; bp = rec["paradee_int8.onnx"]["part_samples"]
            rec["part_int8_minus_fp32_ms"] = [(y - x) / 24 for x, y in zip(ap, bp)]
            rec["part_int8_abs_len_ratio_err"] = [abs(y / max(x, 1) - 1) for x, y in zip(ap, bp)]
            rec["max_part_int8_abs_len_ratio_err"] = max(rec["part_int8_abs_len_ratio_err"], default=0.0)
            rec["max_part_abs_int8_minus_fp32_ms"] = max([abs(x) for x in rec["part_int8_minus_fp32_ms"]], default=0.0)
        rec["phonemes"] = " / ".join(ph)
        rows.append(rec)
summary = {"model_dir": A.model_dir, "n": len(items), "threads": A.threads, "rows": rows}
if rows and "int8_minus_fp32_ms" in rows[0]:
    diffs = [r["int8_minus_fp32_ms"] for r in rows]; ratios = [r["int8_abs_len_ratio_err"] for r in rows]
    summary.update({
        "mean_abs_int8_minus_fp32_ms": float(np.mean(np.abs(diffs))),
        "max_abs_int8_minus_fp32_ms": float(np.max(np.abs(diffs))),
        "p95_abs_int8_minus_fp32_ms": float(np.quantile(np.abs(diffs), 0.95)),
        "mean_abs_len_ratio_err": float(np.mean(ratios)),
        "p95_abs_len_ratio_err": float(np.quantile(ratios, 0.95)),
        "max_abs_len_ratio_err": float(np.max(ratios)),
        "max_part_abs_int8_minus_fp32_ms": float(max([r["max_part_abs_int8_minus_fp32_ms"] for r in rows], default=0.0)),
        "max_part_abs_len_ratio_err": float(max([r["max_part_int8_abs_len_ratio_err"] for r in rows], default=0.0)),
        "p95_part_abs_len_ratio_err": float(np.quantile([x for r in rows for x in r["part_int8_abs_len_ratio_err"]], 0.95)) if rows else 0.0,
        "by_speed": {str(sp): {
            "n": sum(r["speed"] == sp for r in rows),
            "mean_abs_ms": float(np.mean([abs(r["int8_minus_fp32_ms"]) for r in rows if r["speed"] == sp])),
            "p95_abs_ms": float(np.quantile([abs(r["int8_minus_fp32_ms"]) for r in rows if r["speed"] == sp], 0.95)),
            "max_abs_ms": float(np.max([abs(r["int8_minus_fp32_ms"]) for r in rows if r["speed"] == sp])),
            "mean_abs_ratio_err": float(np.mean([r["int8_abs_len_ratio_err"] for r in rows if r["speed"] == sp])),
            "p95_abs_ratio_err": float(np.quantile([r["int8_abs_len_ratio_err"] for r in rows if r["speed"] == sp], 0.95)),
            "max_abs_ratio_err": float(np.max([r["int8_abs_len_ratio_err"] for r in rows if r["speed"] == sp])),
        } for sp in (0.8, 1.0, 1.2)},
        "worst": sorted(rows, key=lambda r: abs(r["int8_minus_fp32_ms"]), reverse=True)[:5],
    })
for name in models:
    xs = [r[name]["xrt"] for r in rows if r["speed"] == 1.0]
    if xs: summary[f"{name}_mean_xrt_speed1"] = float(np.mean(xs))
out = A.out or os.path.join(A.model_dir, "quant_check.json")
json.dump(summary, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "worst")}, ensure_ascii=False, indent=2))
if "worst" in summary:
    print("worst length mismatches:")
    for r in summary["worst"]: print(f"  #{r['i']} {r['cat']} speed{r['speed']}: {r['int8_minus_fp32_ms']:.1f} ms, {r['text'][:70]}")
print(out)
