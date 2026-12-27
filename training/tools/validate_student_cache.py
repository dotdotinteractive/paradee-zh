"""Validate a checkpoint-specific student-condition cache before decoder adaptation.
usage: validate_student_cache.py CACHE_DIR --text CKPT [--data-dir data/teacher] [--shards 48] [--spot 12] [--device cuda]
"""
import argparse, glob, hashlib, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import torch
sys.path.insert(0, "scripts")
from student import TextStudent, alignment

ap = argparse.ArgumentParser(); ap.add_argument("cache_dir"); ap.add_argument("--text", required=True); ap.add_argument("--data-dir", default="data/teacher")
ap.add_argument("--shards", type=int, default=48); ap.add_argument("--spot", type=int, default=12); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", default="")
A = ap.parse_args(); t0 = time.time(); errors = []; rows_checked = 0

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def err(msg): errors.append(msg); print("ERROR", msg, flush=True)

canon_man_path = os.path.join(A.data_dir, "cuda_accepted_manifest.json")
accepted_cuda = set(json.load(open(canon_man_path)).get("accepted_cuda_shards", [])) if os.path.exists(canon_man_path) else set()
man_path = os.path.join(A.cache_dir, "manifest.json")
if not os.path.exists(man_path): err("missing manifest.json"); man = {}
else: man = json.load(open(man_path))
text_sha = sha256(A.text)
if man.get("text_sha256") != text_sha: err(f"manifest text sha mismatch: {man.get('text_sha256')} != {text_sha}")
files = sorted(glob.glob(os.path.join(A.cache_dir, "shard_*.pt")))[:A.shards]
teacher_files = sorted(glob.glob(os.path.join(A.data_dir, "shard_*.pt")))[:A.shards]
if len(files) != len(teacher_files): err(f"cache shard count {len(files)} != teacher shard count {len(teacher_files)}")
spot_rows = []
for sh, csh in zip(teacher_files, files):
    if os.path.basename(sh) != os.path.basename(csh): err(f"shard name mismatch {sh} vs {csh}"); continue
    rows = torch.load(sh, map_location="cpu"); cache = torch.load(csh, map_location="cpu")
    if len(rows) != len(cache): err(f"{csh}: row count {len(cache)} != {len(rows)}"); continue
    for i, (r, c) in enumerate(zip(rows, cache)):
        rows_checked += 1
        pre = f"{os.path.basename(csh)} row {i}"
        for key in ("s_ids", "s_pred_dur", "s_pasr", "s_f0_ta", "s_n_ta", "s_dur_tok"):
            if key not in c: err(f"{pre}: missing {key}")
        if not torch.equal(c.get("s_ids", torch.tensor([])).cpu(), r["ids"].cpu()): err(f"{pre}: ids mismatch")
        if not torch.equal(c.get("s_pred_dur", torch.tensor([])).cpu(), r["pred_dur"].cpu()): err(f"{pre}: pred_dur mismatch")
        fr = int(r["pred_dur"].sum())
        if c["s_pasr"].ndim != 2 or c["s_pasr"].shape != (512, len(r["ids"])): err(f"{pre}: bad s_pasr shape {tuple(c['s_pasr'].shape)}")
        if len(c["s_f0_ta"]) != 2 * fr or len(c["s_n_ta"]) != 2 * fr: err(f"{pre}: prosody length mismatch F={fr}")
        if len(r["audio"]) != 600 * fr: err(f"{pre}: teacher audio length {len(r['audio'])} != 600F")
        if not r.get("audio_cpu") and os.path.basename(csh) not in accepted_cuda: err(f"{pre}: teacher audio has unknown provenance")
        for key in ("s_pasr", "s_f0_ta", "s_n_ta", "s_dur_tok"):
            if not torch.isfinite(c[key].float()).all(): err(f"{pre}: nonfinite {key}")
        if len(spot_rows) < A.spot and i in (0, 50, 200, 350, 499): spot_rows.append((os.path.basename(csh), i, r, c, rows))
    print(f"{csh}: {len(rows)} rows checked", flush=True)

def batch_alignment(pred_dur, fm):
    B, T = pred_dur.shape
    pos = torch.arange(fm)[None].repeat(B, 1)
    cum = pred_dur.cumsum(1)
    idx = torch.searchsorted(cum, pos, right=True).clamp(max=T - 1)
    aln = torch.nn.functional.one_hot(idx, num_classes=T).transpose(1, 2).float()
    valid = (pos < cum[:, -1:])[:, None, :].float()
    return aln * valid

def cache_group(rows, target_i, bs=64):
    """Reconstruct the exact equal-token-length batch used by cache_student_conditions.py."""
    order = sorted(range(len(rows)), key=lambda j: len(rows[j]["ids"]))
    pos = 0
    while pos < len(order):
        ln = len(rows[order[pos]]["ids"]); grp = []
        while pos < len(order) and len(rows[order[pos]]["ids"]) == ln and len(grp) < bs:
            grp.append(order[pos]); pos += 1
        if target_i in grp: return grp
    raise RuntimeError(f"row {target_i} not found in cache grouping")

spot_results = []
if A.spot and spot_rows:
    ts = TextStudent("s+mlp").eval().to(A.device); ts.load_state_dict(torch.load(A.text, map_location=A.device)["model"])
    with torch.no_grad():
        for shard, i, r, c, rows in spot_rows:
            grp = cache_group(rows, i); br = [rows[j] for j in grp]; bslot = grp.index(i)
            ids = torch.stack([x["ids"] for x in br]).to(A.device); L = torch.tensor([len(x["ids"]) for x in br], device=A.device)
            pdur = torch.stack([x["pred_dur"].long() for x in br])
            flens = torch.tensor([int(x.sum()) for x in pdur], dtype=torch.long)
            aln = batch_alignment(pdur, int(flens.max())).to(A.device)
            pd, f0, n, pasr = ts(ids, L, aln, frame_lengths=flens.to(A.device))
            fr = int(r["pred_dur"].sum())
            vals = {
                "shard": shard, "row": i, "group_size": len(grp),
                "pasr_max_abs": float((pasr[bslot].cpu().half().float() - c["s_pasr"].float()).abs().max()),
                "f0_max_abs": float((f0[bslot, :2 * fr].cpu() - c["s_f0_ta"]).abs().max()),
                "n_max_abs": float((n[bslot, :2 * fr].cpu() - c["s_n_ta"]).abs().max()),
                "dur_max_abs": float((pd[bslot].cpu() - c["s_dur_tok"]).abs().max()),
            }
            spot_results.append(vals)
            if vals["pasr_max_abs"] > 0.02 or vals["f0_max_abs"] > 0.05 or vals["n_max_abs"] > 0.01 or vals["dur_max_abs"] > 1e-4:
                err(f"spot mismatch {shard} row {i}: {vals}")

res = {"cache_dir": A.cache_dir, "text": A.text, "text_sha256": text_sha, "rows_checked": rows_checked,
       "errors": errors, "ok": not errors, "spot": spot_results, "elapsed_sec": time.time() - t0}
out = A.out or os.path.join(A.cache_dir, "validation.json")
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in res.items() if k not in ("errors", "spot")} | {"n_errors": len(errors)}, ensure_ascii=False, indent=2), flush=True)
sys.exit(0 if not errors else 2)
