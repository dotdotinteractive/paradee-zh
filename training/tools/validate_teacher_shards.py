"""Validate Mandarin teacher shard shape/provenance/audio contracts.
usage: validate_teacher_shards.py DIR [--manifest DIR/cuda_accepted_manifest.json]
Rows are canonical if either audio_cpu is true or their shard is listed in the explicit accepted-CUDA manifest.
"""
import sys, glob, json, torch, argparse, os

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--manifest", default="")
A = ap.parse_args(); D = A.dir; files = sorted(glob.glob(D + "/shard_*.pt"))
mp = A.manifest or os.path.join(D, "cuda_accepted_manifest.json")
accepted_cuda = set()
if os.path.exists(mp):
    accepted_cuda = set(json.load(open(mp)).get("accepted_cuda_shards", []))
rows = bad = cpu = cuda_ok = unknown_provenance = 0
audio_sec = 0.0; examples = []; lens = []
for p in files:
    base = os.path.basename(p); rr = torch.load(p, map_location="cpu"); lens.append(len(rr))
    for j, r in enumerate(rr):
        rows += 1; is_cpu = bool(r.get("audio_cpu")); is_cuda = (not is_cpu) and base in accepted_cuda
        cpu += is_cpu; cuda_ok += is_cuda; unknown_provenance += not (is_cpu or is_cuda)
        audio_sec += len(r["audio"]) / 24000
        F = sum(int(x) for x in r["pred_dur"])
        problems = []
        if not (len(r["ids"]) == len(r["pred_dur"]) == r["t_en"].shape[-1]): problems.append("token length mismatch")
        if not (int(r["pred_dur"].min()) >= 1 and F > 0): problems.append("nonpositive duration")
        if not (len(r["F0"]) == 2 * F and len(r["N"]) == 2 * F): problems.append("prosody length mismatch")
        if not (len(r["audio"]) == 600 * F): problems.append("audio length mismatch")
        if r["audio"].dtype != torch.int16: problems.append(f"audio dtype {r['audio'].dtype}")
        if not torch.isfinite(r["F0"].float()).all(): problems.append("nonfinite F0")
        if not torch.isfinite(r["N"].float()).all(): problems.append("nonfinite N")
        if not torch.isfinite(r["t_en"].float()).all(): problems.append("nonfinite t_en")
        if not (is_cpu or is_cuda): problems.append("unknown waveform provenance")
        if problems:
            bad += 1
            if len(examples) < 10:
                examples.append({"file": p, "row": j, "problems": problems, "ids": len(r["ids"]), "pred": len(r["pred_dur"]),
                                 "t_en": list(r["t_en"].shape), "F": F, "f0": len(r["F0"]), "n": len(r["N"]), "audio": len(r["audio"])})
    del rr
res = {"dir": D, "files": len(files), "rows": rows, "cpu_rows": cpu, "accepted_cuda_rows": cuda_ok,
       "canonical_rows": cpu + cuda_ok, "unknown_provenance_rows": unknown_provenance,
       "bad_rows": bad, "audio_hours": audio_sec / 3600, "shard_lens": lens, "examples": examples,
       "manifest": mp if accepted_cuda else "", "ok": rows > 0 and bad == 0 and cpu + cuda_ok == rows}
print(json.dumps(res, ensure_ascii=False, indent=2))
raise SystemExit(0 if res["ok"] else 1)
