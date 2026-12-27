"""Evaluate the single-voice Mandarin Paradee pipeline against held-out CPU teacher audio.
Writes teacher/student WAV pairs for listening and a JSON summary with DTW log-mel distance.
usage: eval_zh_full.py --text CKPT --dec CKPT [--n 48] [--wavs 16] [--device cuda] [--out out/zh_eval]
"""
import sys, os, glob, json, time, argparse, warnings
warnings.filterwarnings("ignore")
import torch, soundfile as sf, numpy as np
sys.path.insert(0, "scripts")
from student import TextStudent, alignment
from vhead import VDecoder, HV
from common import compare

ap = argparse.ArgumentParser(); ap.add_argument("--text", required=True); ap.add_argument("--dec", required=True)
ap.add_argument("--n", type=int, default=48); ap.add_argument("--wavs", type=int, default=16); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", default="out/zh_eval")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
rows0 = torch.load(sorted(glob.glob("data/teacher/shard_*.pt"))[0]); held = rows0[:A.n]
ts = TextStudent("s+mlp").eval().to(A.device); ts.load_state_dict(torch.load(A.text, map_location=A.device)["model"])
vd = VDecoder(head=HV(A.dec), dim=160, blocks=4).eval().to(A.device); vd.load_ckpt(A.dec, A.device)
outs=[]; refs=[]; rows=[]; secs=0.0; t0=time.perf_counter()
with torch.no_grad():
    for i,r in enumerate(held):
        ids = r["ids"][None].to(A.device); L = torch.tensor([len(r["ids"])], device=A.device)
        pd, _, _, pasr = ts(ids, L)
        pred_dur = torch.round(pd[0]).clamp(min=1).long(); aln = alignment(pred_dur)[None].to(A.device)
        _, F0, N, _ = ts(ids, L, aln)
        asr = pasr @ aln
        torch.manual_seed(i)
        y = vd(asr, F0, N).squeeze().cpu()
        ref = r["audio"][:len(y)].float()/32767 if len(y) <= len(r["audio"]) else r["audio"].float()/32767
        # compare() handles unequal lengths itself; keep uncropped reference for listening.
        refs.append(r["audio"].float()/32767); outs.append(y); secs += len(y)/24000
        if i < A.wavs:
            sf.write(f"{A.out}/held_{i+1:03d}_student.wav", y.numpy(), 24000)
            sf.write(f"{A.out}/held_{i+1:03d}_teacher.wav", (r["audio"].float()/32767).numpy(), 24000)
        rows.append({"i":i, "text":r.get("text",""), "student_sec":len(y)/24000, "teacher_sec":len(r["audio"])/24000,
                     "len_ratio":(len(y)/max(len(r["audio"]),1))})
raw, dtw, ld = compare(refs, outs)
ratios = [r["len_ratio"] for r in rows]; errs = sorted(abs(x - 1.0) for x in ratios)
res = {"n":len(held), "dtw_l1":dtw, "raw_l1":raw, "duration_delta_ms":ld,
       "audio_sec":secs, "elapsed_sec":time.perf_counter()-t0, "mean_len_ratio":float(np.mean(ratios)),
       "p95_abs_duration_error":float(errs[int(0.95 * (len(errs) - 1))]) if errs else 0.0,
       "text_ckpt":A.text, "dec_ckpt":A.dec, "rows":rows}
with open(f"{A.out}/summary.json","w",encoding="utf-8") as f: json.dump(res,f,ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in res.items() if k!="rows"},ensure_ascii=False), flush=True)
