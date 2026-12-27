"""Cache teacher-aligned student ASR/F0/N features for decoder adaptation/evaluation.
usage: cache_student_conditions.py --text CKPT --tag NAME [--shards 48] [--device cuda]
"""
import sys, os, glob, json, time, argparse, warnings
warnings.filterwarnings("ignore")
import torch, hashlib
sys.path.insert(0, "scripts")
from student import TextStudent

ap = argparse.ArgumentParser(); ap.add_argument("--text", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--shards", type=int, default=48); ap.add_argument("--device", default="cuda"); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--data-dir", default="data/teacher"); ap.add_argument("--outdir", default="")
A = ap.parse_args(); outdir = A.outdir or f"data/student_cache/{A.tag}"; os.makedirs(outdir, exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

manifest = {"text_ckpt": os.path.abspath(A.text), "text_sha256": sha256(A.text), "data_dir": A.data_dir, "shards": [], "format": 1}
ts = TextStudent("s+mlp").eval().to(A.device); ts.load_state_dict(torch.load(A.text, map_location=A.device)["model"])
shards = sorted(glob.glob(A.data_dir + "/shard_*.pt"))[:A.shards]
t0 = time.time(); nrows = 0

def batch_alignment(pred_dur, fm):
    B, T = pred_dur.shape
    pos = torch.arange(fm, device=pred_dur.device)[None].repeat(B, 1)
    cum = pred_dur.cumsum(1)
    idx = torch.searchsorted(cum, pos, right=True).clamp(max=T - 1)
    aln = torch.nn.functional.one_hot(idx, num_classes=T).transpose(1, 2).float()
    valid = (pos < cum[:, -1:])[:, None, :].float()
    return aln * valid

with torch.no_grad():
    for sh in shards:
        base = os.path.basename(sh); out = f"{outdir}/{base}"
        if os.path.exists(out): print(f"skip {out}", flush=True); continue
        rows = torch.load(sh, map_location="cpu"); cache = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
        pos = 0
        while pos < len(order):
            ln = len(rows[order[pos]]["ids"]); grp = []
            while pos < len(order) and len(rows[order[pos]]["ids"]) == ln and len(grp) < A.bs:
                grp.append(order[pos]); pos += 1
            br = [rows[i] for i in grp]; B = len(br)
            ids = torch.stack([r["ids"] for r in br]).to(A.device)
            L = torch.tensor([len(r["ids"]) for r in br], device=A.device)
            pdur = torch.stack([r["pred_dur"].long() for r in br])
            flens = torch.tensor([int(x.sum()) for x in pdur], dtype=torch.long)
            aln = batch_alignment(pdur, int(flens.max())).to(A.device)
            pd, f0, n, pasr = ts(ids, L, aln, frame_lengths=flens.to(A.device))
            if not (torch.isfinite(pd).all() and torch.isfinite(f0).all() and torch.isfinite(n).all() and torch.isfinite(pasr).all()):
                raise RuntimeError(f"non-finite student cache output in {base} group at {pos}")
            for b, ri in enumerate(grp):
                fr = int(flens[b])
                cache[ri] = {
                    "s_pasr": pasr[b].cpu().half(),
                    "s_f0_ta": f0[b, :2 * fr].cpu(),
                    "s_n_ta": n[b, :2 * fr].cpu(),
                    "s_dur_tok": pd[b].cpu(),
                    "s_ids": rows[ri]["ids"].cpu().clone(),
                    "s_pred_dur": rows[ri]["pred_dur"].cpu().clone(),
                }
        assert all(x is not None for x in cache)
        tmp = out + ".tmp"; torch.save(cache, tmp); os.replace(tmp, out)
        manifest["shards"].append({"file": base, "rows": len(cache)})
        nrows += len(cache); print(f"{out} {len(cache)} rows {(time.time()-t0):.1f}s", flush=True)
manifest["rows_cached"] = nrows
with open(f"{outdir}/manifest.json", "w", encoding="utf-8") as f: json.dump(manifest, f, ensure_ascii=False, indent=2)
print(json.dumps({"done": True, "rows_cached": nrows, "elapsed_sec": time.time() - t0, "outdir": outdir, "text_sha256": manifest["text_sha256"]}), flush=True)
