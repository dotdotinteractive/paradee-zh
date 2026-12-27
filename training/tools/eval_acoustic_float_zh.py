"""Seed-paired, float-precision independent acoustic evaluation for Mandarin student/teacher renders.

This avoids the legacy PCM16 teacher cache and fixed-noise-floor log-mel artifacts. Teacher references are
cached as IEEE-float WAVs; every candidate sees identical teacher samples. Student noise seeds are stable
per prompt/replicate and identical across candidates. Scores include the legacy compare() DTW plus a
silence-aware relative-floor DTW at three sensitivity settings.

usage: eval_acoustic_float_zh.py --text CKPT --data data/zh_final_fresh_test.json --outroot OUT name=dec.ckpt [name=dec2.ckpt ...]
"""
import argparse, hashlib, json, os, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio
from scipy.spatial.distance import cdist
from numba import njit
sys.path.insert(0,'scripts')
from kokoro import KPipeline
from student import TextStudent, alignment
from vhead import VDecoder, HV
from common import compare, cpu_source_stft

ap=argparse.ArgumentParser();ap.add_argument('--text',required=True);ap.add_argument('--data',required=True);ap.add_argument('--outroot',required=True)
ap.add_argument('--device',default='cuda');ap.add_argument('--replicates',type=int,default=2);ap.add_argument('--cache',default='out/zh_teacher_ref_cache_float');ap.add_argument('--save-waveforms',action='store_true',help='save replicate-0 FLOAT and PCM16 student/teacher WAVs and measure PCM scoring movement')
ap.add_argument('candidates',nargs='+',help='name=decoder-checkpoint')
A=ap.parse_args();items=json.load(open(A.data,encoding='utf-8'))
os.makedirs(A.outroot,exist_ok=True);os.makedirs(A.cache,exist_ok=True)

pipe=KPipeline(lang_code='z',device=A.device,repo_id='hexgrad/Kokoro-82M-v1.1-zh')
m=pipe.model.eval();cpu_source_stft(m.decoder);ref=pipe.load_voice('zf_001')
ts=TextStudent('s+mlp').eval().to(A.device);ts.load_state_dict(torch.load(A.text,map_location=A.device)['model'])
mel=torchaudio.transforms.MelSpectrogram(24000,n_fft=1024,hop_length=256,n_mels=80)

def ids_for(ps):return torch.LongTensor([[0,*[m.vocab[c] for c in ps if c in m.vocab],0]]).to(A.device)
@torch.no_grad()
def teacher_render(ids):
    T=ids.shape[1];r=ref[T-3].to(A.device);L=torch.full((1,),T,device=A.device);mask=torch.zeros(1,T,dtype=torch.bool,device=A.device)
    bert_dur=m.bert(ids,attention_mask=(~mask).int());d_en=m.bert_encoder(bert_dur).transpose(-1,-2);s=r[:,128:];d=m.predictor.text_encoder(d_en,s,L,mask);x,_=m.predictor.lstm(d)
    dur=torch.sigmoid(m.predictor.duration_proj(x)).sum(-1);pred_dur=torch.round(dur).clamp(min=1).long().squeeze(0);aln=alignment(pred_dur)[None].to(A.device);en=d.transpose(-1,-2)@aln
    F0,Nn=m.predictor.F0Ntrain(en,s);t_en=m.text_encoder(ids,L,mask);asr=t_en@aln
    return m.decoder(asr,F0,Nn,r[:,:128]).squeeze().cpu()
@torch.no_grad()
def student_render(vd,ids,seed):
    L=torch.tensor([ids.shape[1]],device=A.device);pd,_,_,pasr=ts(ids,L);pred_dur=torch.round(pd[0]).clamp(min=1).long();aln=alignment(pred_dur)[None].to(A.device)
    _,F0,Nn,_=ts(ids,L,aln);torch.manual_seed(seed)
    return vd(pasr@aln,F0,Nn).squeeze().cpu(),int(pred_dur.sum().item())
def seed_for(kind,text,rep):
    h=hashlib.sha256((kind+'\0'+text+'\0'+str(rep)).encode('utf-8')).hexdigest()
    return int(h[:8],16)
def cache_key(text,rep):return hashlib.sha256(text.encode('utf-8')).hexdigest()[:24]+f'_r{rep}.wav'
def teacher_for(text,ids,rep):
    path=os.path.join(A.cache,cache_key(text,rep))
    if os.path.exists(path):
        y,sr=sf.read(path,dtype='float32')
        if sr!=24000 or y.ndim!=1 or not np.isfinite(y).all():raise RuntimeError('bad float teacher cache '+path)
        return torch.from_numpy(y),False
    torch.manual_seed(seed_for('teacher',text,rep));y=teacher_render(ids).numpy().astype(np.float32)
    tmp=path+'.tmp.wav';sf.write(tmp,y,24000,subtype='FLOAT');os.replace(tmp,path)
    z,sr=sf.read(path,dtype='float32')
    if not np.array_equal(y,z):raise RuntimeError('float cache roundtrip mismatch '+path)
    return torch.from_numpy(z),True

@njit(cache=True)
def active_score(C,ar,ao):
    n,m=C.shape;D=np.full((n+1,m+1),np.inf);D[0,0]=0
    for i in range(1,n+1):
        for j in range(1,m+1):D[i,j]=C[i-1,j-1]+min(D[i-1,j-1],D[i-1,j],D[i,j-1])
    i,j,used,tot=n,m,0,0
    while i>0 and j>0:
        used+=ar[i-1] or ao[j-1];tot+=1
        dd,dv,dh=D[i-1,j-1],D[i,j-1],D[i,j]
        if dd<=dv and dd<=dh:i-=1;j-=1
        elif dv<=dh:i-=1
        else:j-=1
    return D[n,m]/max(used,1),used/tot

def power(x):
    x=torch.from_numpy(np.asarray(x,dtype=np.float32));x=x/x.square().mean().sqrt().clamp_min(1e-8)
    return mel(x).numpy().T

def silence_scores(ty,sy):
    ref=power(ty.numpy());out=power(sy.numpy())
    mq=np.quantile(ref.max(1),.95);eq=np.quantile(ref.sum(1),.95)
    ans={}
    for tag,fd,ed in [('sa45_35',-45,-35),('sa40_30',-40,-30),('sa50_40',-50,-40)]:
        floor=mq*10**(fd/10);thresh=eq*10**(ed/10)
        a=np.log(np.maximum(ref,floor));ar=ref.sum(1)>=thresh
        b=np.log(np.maximum(out,floor));ao=out.sum(1)>=thresh
        C=cdist(a,b,metric='cityblock')/80;C[~ar[:,None]&~ao[None,:]]=0
        sc,frac=active_score(C,ar,ao);ans[tag]=float(sc);ans[tag+'_active_frac']=float(frac)
    return ans

def evaluate_candidate(name,ckpt):
    vd=VDecoder(head=HV(ckpt),dim=160,blocks=4).eval().to(A.device);vd.load_ckpt(ckpt,A.device)
    rows=[];refs=[];outs=[]
    with torch.no_grad():
        for i,item in enumerate(items):
            text=item['text'];ps,_=pipe.g2p(text);ids=ids_for(ps);reps=[]
            for rep in range(A.replicates):
                ty,cold=teacher_for(text,ids,rep)
                sy,frames=student_render(vd,ids,seed_for('student',text,rep))
                raw,dtw,ld=compare([ty],[sy]);ss=silence_scores(ty,sy)
                rec={'rep':rep,'teacher_cache_miss':cold,'legacy_raw_l1':raw,'legacy_dtw_l1':dtw,'duration_delta_ms':ld,
                     'teacher_sec':len(ty)/24000,'student_sec':len(sy)/24000,'len_ratio':len(sy)/max(len(ty),1),'student_frames':frames,
                     'student_seed':seed_for('student',text,rep),'teacher_seed':seed_for('teacher',text,rep),**ss}
                reps.append(rec)
                if rep==0:refs.append(ty);outs.append(sy)
            agg={'i':i,'cat':item.get('cat',''),'text':text,'phonemes':ps,'replicates':reps}
            for k in reps[0]:
                if isinstance(reps[0][k],(int,float)) and k not in ('rep','student_seed','teacher_seed','student_frames'):
                    agg[k+'_mean']=float(np.mean([x[k] for x in reps]))
            rows.append(agg)
    # Aggregate replicate-averaged prompt scores.
    def meankey(k):return float(np.mean([r[k+'_mean'] for r in rows]))
    res={'name':name,'dec_ckpt':ckpt,'text_ckpt':A.text,'data':A.data,'n':len(rows),'replicates':A.replicates,'rows':rows,
         'legacy_dtw_rep0':compare(refs,outs)[1],'legacy_raw_rep0':compare(refs,outs)[0]}
    for k in ('legacy_dtw_l1','legacy_raw_l1','sa45_35','sa40_30','sa50_40','len_ratio','duration_delta_ms'):
        res[k+'_mean']=meankey(k)
    res['p95_abs_len_ratio_error']=float(np.quantile([abs(r['len_ratio_mean']-1) for r in rows],.95))
    if A.save_waveforms:
        wavdir=Path(A.outroot)/name/'wavforms';wavdir.mkdir(parents=True,exist_ok=True)
        moves=[]
        for i,(ty,sy) in enumerate(zip(refs,outs)):
            stem=f'{i+1:03d}'
            for label,x in [('teacher',ty),('student',sy)]:
                arr=x.numpy().astype(np.float32)
                fp=wavdir/f'{stem}_{label}_float.wav';pp=wavdir/f'{stem}_{label}_pcm16.wav'
                sf.write(fp,arr,24000,subtype='FLOAT');sf.write(pp,arr,24000,subtype='PCM_16')
            tf,_=sf.read(wavdir/f'{stem}_teacher_float.wav',dtype='float32');sfv,_=sf.read(wavdir/f'{stem}_student_float.wav',dtype='float32')
            tp,_=sf.read(wavdir/f'{stem}_teacher_pcm16.wav',dtype='float32');sp,_=sf.read(wavdir/f'{stem}_student_pcm16.wav',dtype='float32')
            sfmet=silence_scores(torch.from_numpy(tf),torch.from_numpy(sfv));pcmmet=silence_scores(torch.from_numpy(tp),torch.from_numpy(sp))
            moves.append({'i':i,**{k+'_abs_move':abs(sfmet[k]-pcmmet[k]) for k in ('sa45_35','sa40_30','sa50_40')}})
        res['pcm_roundtrip']={
            'mean_abs_move':{k:float(np.mean([m[k+'_abs_move'] for m in moves])) for k in ('sa45_35','sa40_30','sa50_40')},
            'p95_abs_move':{k:float(np.quantile([m[k+'_abs_move'] for m in moves],.95)) for k in ('sa45_35','sa40_30','sa50_40')},
            'max_abs_move':{k:float(max(m[k+'_abs_move'] for m in moves)) for k in ('sa45_35','sa40_30','sa50_40')},
            'rows':moves}
    by={}
    for cat in sorted(set(r['cat'] for r in rows)):
        rr=[r for r in rows if r['cat']==cat];by[cat]={'n':len(rr)}
        for k in ('legacy_dtw_l1','sa45_35','sa40_30','sa50_40','len_ratio'):
            by[cat][k]=float(np.mean([r[k+'_mean'] for r in rr]))
    res['by_cat']=by
    outdir=Path(A.outroot)/name;outdir.mkdir(parents=True,exist_ok=True)
    with open(outdir/'acoustic_float_summary.json','w',encoding='utf-8') as f:json.dump(res,f,ensure_ascii=False,indent=2)
    print(json.dumps({'name':name,'sa45_35':res['sa45_35_mean'],'sa40_30':res['sa40_30_mean'],'sa50_40':res['sa50_40_mean'],
                      'legacy_dtw':res['legacy_dtw_l1_mean'],'p95_len_err':res['p95_abs_len_ratio_error']},ensure_ascii=False),flush=True)

for spec in A.candidates:
    name,ck=spec.split('=',1);evaluate_candidate(name,ck)
