"""Evaluate a trained Mandarin student on independent arbitrary Chinese text, with the zh teacher as reference.
usage: eval_independent_zh.py --text CKPT --dec CKPT [--data data/zh_independent_test.json] [--device cuda] [--out out/zh_independent]
"""
import sys, os, json, argparse, warnings
warnings.filterwarnings("ignore")
import torch, soundfile as sf, numpy as np, hashlib
sys.path.insert(0, "scripts")
from kokoro import KPipeline
from student import TextStudent, alignment
from vhead import VDecoder, HV
from common import compare, cpu_source_stft

ap = argparse.ArgumentParser(); ap.add_argument("--text", required=True); ap.add_argument("--dec", required=True)
ap.add_argument("--data", default="data/zh_independent_test.json"); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", default="out/zh_independent")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
items = json.load(open(A.data, encoding="utf-8"))
pipe = KPipeline(lang_code="z", device=A.device, repo_id="hexgrad/Kokoro-82M-v1.1-zh")
m = pipe.model.eval(); cpu_source_stft(m.decoder); ref = pipe.load_voice("zf_001")
ts = TextStudent("s+mlp").eval().to(A.device); ts.load_state_dict(torch.load(A.text, map_location=A.device)["model"])
vd = VDecoder(head=HV(A.dec), dim=160, blocks=4).eval().to(A.device); vd.load_ckpt(A.dec, A.device)

def ids_for(ps): return torch.LongTensor([[0, *[m.vocab[c] for c in ps if c in m.vocab], 0]]).to(A.device)
@torch.no_grad()
def teacher_render(ids):
    T = ids.shape[1]; r = ref[T - 3].to(A.device); L = torch.full((1,), T, device=A.device)
    mask = torch.zeros(1, T, dtype=torch.bool, device=A.device)
    bert_dur = m.bert(ids, attention_mask=(~mask).int()); d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
    s = r[:, 128:]; d = m.predictor.text_encoder(d_en, s, L, mask); x, _ = m.predictor.lstm(d)
    dur = torch.sigmoid(m.predictor.duration_proj(x)).sum(-1); pred_dur = torch.round(dur).clamp(min=1).long().squeeze(0)
    aln = alignment(pred_dur)[None].to(A.device); en = d.transpose(-1, -2) @ aln
    F0, Nn = m.predictor.F0Ntrain(en, s); t_en = m.text_encoder(ids, L, mask); asr = t_en @ aln
    return m.decoder(asr, F0, Nn, r[:, :128]).squeeze().cpu()
@torch.no_grad()
def student_render(ids, seed):
    L = torch.tensor([ids.shape[1]], device=A.device)
    pd, _, _, pasr = ts(ids, L); pred_dur = torch.round(pd[0]).clamp(min=1).long(); aln = alignment(pred_dur)[None].to(A.device)
    _, F0, Nn, _ = ts(ids, L, aln); torch.manual_seed(seed)
    return vd(pasr @ aln, F0, Nn).squeeze().cpu(), int(pred_dur.sum().item())

rows=[]; refs=[]; outs=[]
with torch.no_grad():
    for i, item in enumerate(items):
        text=item["text"]; ps,_=pipe.g2p(text); unknown=sum(1 for c in ps if c not in m.vocab)
        ids=ids_for(ps)
        os.makedirs("out/zh_teacher_ref_cache", exist_ok=True)
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]
        cache = os.path.join("out/zh_teacher_ref_cache", key + ".wav")
        if os.path.exists(cache):
            ty_np, _sr = sf.read(cache, dtype="float32"); ty = torch.from_numpy(ty_np)
        else:
            ty = teacher_render(ids); sf.write(cache, ty.numpy(), 24000)
        sy,frames=student_render(ids,i)
        base=f"{i+1:03d}_{item.get('cat','item')}"
        sf.write(f"{A.out}/{base}_teacher.wav",ty.numpy(),24000); sf.write(f"{A.out}/{base}_student.wav",sy.numpy(),24000)
        refs.append(ty); outs.append(sy)
        rows.append({"i":i,"cat":item.get("cat",""),"text":text,"phonemes":ps,"unknown_phonemes":unknown,
                     "teacher_sec":len(ty)/24000,"student_sec":len(sy)/24000,"len_ratio":len(sy)/max(len(ty),1),"student_frames":frames})
raw,dtw,ld=compare(refs,outs)
by_cat={}
for cat in sorted(set(r["cat"] for r in rows)):
 idx=[i for i,r in enumerate(rows) if r["cat"]==cat]
 cr,cd,cl=compare([refs[i] for i in idx],[outs[i] for i in idx])
 by_cat[cat]={"n":len(idx),"dtw_l1":cd,"raw_l1":cr,"duration_delta_ms":cl,"mean_len_ratio":float(np.mean([rows[i]["len_ratio"] for i in idx]))}
res={"n":len(rows),"dtw_l1":dtw,"raw_l1":raw,"duration_delta_ms":ld,"mean_len_ratio":float(np.mean([r["len_ratio"] for r in rows])),
     "p95_abs_duration_error":float(sorted(abs(r["len_ratio"]-1) for r in rows)[int(0.95*(len(rows)-1))]),"by_cat":by_cat,"rows":rows,
     "text_ckpt":A.text,"dec_ckpt":A.dec}
json.dump(res,open(f"{A.out}/summary.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in res.items() if k!="rows"},ensure_ascii=False,indent=2),flush=True)
