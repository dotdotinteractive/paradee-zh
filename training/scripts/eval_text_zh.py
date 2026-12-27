"""Text-student metrics on fixed Mandarin held-out rows: duration, teacher-aligned F0/N, and ASR feature error.
usage: eval_text_zh.py CKPT [--n 200] [--device cuda] [--out JSON]
"""
import sys, glob, json, argparse, warnings
warnings.filterwarnings("ignore")
import torch, numpy as np
sys.path.insert(0, "scripts")
from student import TextStudent, alignment

ap=argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--n",type=int,default=200); ap.add_argument("--device",default="cuda"); ap.add_argument("--out",default="")
A=ap.parse_args(); held=torch.load(sorted(glob.glob("data/teacher/shard_*.pt"))[0])[:A.n]
ts=TextStudent("s+mlp").eval().to(A.device); ts.load_state_dict(torch.load(A.ckpt,map_location=A.device)["model"])
rows=[]
with torch.no_grad():
 for i,r in enumerate(held):
  ids=r["ids"][None].to(A.device); L=torch.tensor([len(r["ids"])],device=A.device)
  pd,_,_,pasr=ts(ids,L); sd=torch.round(pd[0]).clamp(min=1).long()
  td=r["pred_dur"].to(A.device); tokdiff=(sd-td).abs().float()
  aln=alignment(td)[None].to(A.device); _,f0,n,_=ts(ids,L,aln)
  Fr=aln.shape[2]; tf0=r["F0"][:2*Fr].to(A.device); tn=r["N"][:2*Fr].to(A.device)
  voiced=tf0>30; f0diff=(f0[0]-tf0).abs(); ndiff=(n[0]-tn).abs()
  tasr=r["t_en"].float().to(A.device)@aln[0]; sasr=pasr[0]@aln[0]
  rows.append({"i":i,"text":r.get("text",""),"dur_mae_frames":float(tokdiff.mean()),"dur_exact":float((sd==td).float().mean()),
   "teacher_frames":int(td.sum()),"student_frames":int(sd.sum()),"frame_ratio":float(sd.sum().float()/td.sum().clamp_min(1)),
   "f0_l1_hz":float(f0diff.mean()),"f0_l1_voiced_hz":float(f0diff[voiced].mean()) if voiced.any() else 0.0,
   "voiced_f0_rmse_hz":float(((f0[0][voiced]-tf0[voiced])**2).mean().sqrt()) if voiced.any() else 0.0,
   "n_l1":float(ndiff.mean()),"asr_l1_perdim":float((sasr-tasr).abs().mean()),"asr_cos":float(torch.nn.functional.cosine_similarity(sasr.flatten(),tasr.flatten(),dim=0))})
def mean(k): return float(np.mean([r[k] for r in rows]))
res={"ckpt":A.ckpt,"n":len(rows),"dur_mae_frames":mean("dur_mae_frames"),"dur_exact":mean("dur_exact"),"mean_frame_ratio":mean("frame_ratio"),
     "p95_abs_frame_ratio_error":float(sorted(abs(r["frame_ratio"]-1) for r in rows)[int(0.95*(len(rows)-1))]),
     "f0_l1_hz":mean("f0_l1_hz"),"f0_l1_voiced_hz":mean("f0_l1_voiced_hz"),"voiced_f0_rmse_hz":mean("voiced_f0_rmse_hz"),
     "n_l1":mean("n_l1"),"asr_l1_perdim":mean("asr_l1_perdim"),"asr_cos":mean("asr_cos"),"rows":rows}
out=A.out or f"logs/text_metrics_{A.ckpt.replace('/','_')}.json"
json.dump(res,open(out,"w",encoding="utf-8"),ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in res.items() if k!="rows"},ensure_ascii=False,indent=2),flush=True)
