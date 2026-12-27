"""Teacher-aligned text-student metrics on independent Mandarin text, aggregated by category.
This isolates duration/F0/noise/ASR-feature errors from decoder errors.
usage: eval_text_independent_zh.py --text CKPT [--data data/zh_independent_test.json] [--device cuda] [--out JSON]
"""
import sys, json, argparse, warnings, os
warnings.filterwarnings("ignore")
import torch, numpy as np
sys.path.insert(0, "scripts")
from kokoro import KPipeline
from student import TextStudent, alignment

ap=argparse.ArgumentParser(); ap.add_argument('--text',required=True); ap.add_argument('--data',default='data/zh_independent_test.json'); ap.add_argument('--device',default='cuda'); ap.add_argument('--out',default='')
A=ap.parse_args(); items=json.load(open(A.data,encoding='utf-8'))
pipe=KPipeline(lang_code='z',device=A.device,repo_id='hexgrad/Kokoro-82M-v1.1-zh'); m=pipe.model.eval(); ref=pipe.load_voice('zf_001')
ts=TextStudent('s+mlp').eval().to(A.device); ts.load_state_dict(torch.load(A.text,map_location=A.device)['model'])
def ids_for(ps): return torch.LongTensor([[0,*[m.vocab[c] for c in ps if c in m.vocab],0]]).to(A.device)
def voiced_taildiff(pred,tgt,frames=36):
    v=tgt>30
    if not v.any(): return {'tail_f0_l1_hz':0.0,'tail_f0_signed_hz':0.0}
    idx=torch.nonzero(v).flatten(); take=idx[-min(frames,len(idx)):]
    d=(pred[take]-tgt[take])
    return {'tail_f0_l1_hz':float(d.abs().mean()),'tail_f0_signed_hz':float(d.mean())}
rows=[]
with torch.no_grad():
    for i,item in enumerate(items):
        text=item['text']; ps,_=pipe.g2p(text); ids=ids_for(ps); T=ids.shape[1]
        r=ref[T-3].to(A.device); s=r[:,128:]; L=torch.full((1,),T,device=A.device); mask=torch.zeros(1,T,dtype=torch.bool,device=A.device)
        bert_dur=m.bert(ids,attention_mask=(~mask).int()); d_en=m.bert_encoder(bert_dur).transpose(-1,-2); d=m.predictor.text_encoder(d_en,s,L,mask)
        x,_=m.predictor.lstm(d); tdur=torch.round(torch.sigmoid(m.predictor.duration_proj(x)).sum(-1)).clamp(min=1).long().squeeze(0)
        aln=alignment(tdur)[None].to(A.device); en=d.transpose(-1,-2)@aln; tf0,tn=m.predictor.F0Ntrain(en,s)
        t_en=m.text_encoder(ids,L,mask); tasr=t_en@aln
        spd,_,_,pasr=ts(ids,L); sdur=torch.round(spd[0]).clamp(min=1).long()
        _,sf0,sn,_=ts(ids,L,aln); sasr=pasr@aln
        tokdiff=(sdur-tdur.to(A.device)).abs().float(); voiced=tf0[0]>30; f0diff=(sf0[0]-tf0[0]).abs(); ndiff=(sn[0]-tn[0]).abs()
        row={'i':i,'cat':item.get('cat',''),'text':text,'phonemes':ps,
             'dur_mae_frames':float(tokdiff.mean()),'dur_exact':float((sdur==tdur.to(A.device)).float().mean()),
             'teacher_frames':int(tdur.sum()),'student_frames':int(sdur.sum()),'frame_ratio':float(sdur.sum().float()/tdur.sum().clamp_min(1)),
             'f0_l1_hz':float(f0diff.mean()),'f0_l1_voiced_hz':float(f0diff[voiced].mean()) if voiced.any() else 0.0,
             'n_l1':float(ndiff.mean()),'asr_l1_perdim':float((sasr-tasr).abs().mean()),
             'asr_cos':float(torch.nn.functional.cosine_similarity(sasr.flatten(),tasr.flatten(),dim=0))}
        row.update(voiced_taildiff(sf0[0],tf0[0])); rows.append(row)
def agg(rr):
    out={'n':len(rr)}
    for k in ('dur_mae_frames','dur_exact','frame_ratio','f0_l1_hz','f0_l1_voiced_hz','tail_f0_l1_hz','tail_f0_signed_hz','n_l1','asr_l1_perdim','asr_cos'):
        out[k]=float(np.mean([r[k] for r in rr]))
    out['p95_abs_frame_ratio_error']=float(sorted(abs(r['frame_ratio']-1) for r in rr)[int(.95*(len(rr)-1))])
    return out
by={}
for cat in sorted(set(r['cat'] for r in rows)): by[cat]=agg([r for r in rows if r['cat']==cat])
res={'ckpt':A.text,'data':A.data,'overall':agg(rows),'by_cat':by,'rows':rows}
out=A.out or f"logs/text_independent_{os.path.basename(A.text).replace('.pt','')}.json"
json.dump(res,open(out,'w',encoding='utf-8'),ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in res.items() if k!='rows'},ensure_ascii=False,indent=2),flush=True)
