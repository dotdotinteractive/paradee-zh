"""Chinese ASR/CER evaluation for eval_zh_full output dirs.
Run with /home/hank/data/faster-whisper/.venv/bin/python.
usage: asr_cer_eval.py EVAL_DIR [EVAL_DIR...] [--device cpu|cuda] [--model large-v3]
"""
import argparse, glob, json, os, re, sys, time, unicodedata
from pathlib import Path
from faster_whisper import WhisperModel

ZH_NUM='零〇一二三四五六七八九十百千万亿两'

def norm(s, drop_numbers=False):
    s=unicodedata.normalize('NFKC',s or '').lower()
    chars=[]
    for ch in s:
        if not ch.isalnum(): continue
        if drop_numbers and (ch.isdigit() or ch in ZH_NUM): continue
        chars.append(ch)
    return ''.join(chars)

def lev(a,b):
    if len(a)<len(b): a,b=b,a
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1):
            cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]

def cer(ref,hyp,drop_numbers=False):
    r=norm(ref,drop_numbers); h=norm(hyp,drop_numbers)
    return {'cer': (lev(r,h)/len(r) if r else (0.0 if not h else 1.0)), 'ref_norm':r, 'hyp_norm':h}

BEAM=1
def transcribe(model,path):
    segs,info=model.transcribe(str(path),language='zh',beam_size=BEAM,best_of=BEAM,vad_filter=False,condition_on_previous_text=False)
    return ''.join(x.text for x in list(segs)).strip()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('dirs',nargs='+'); ap.add_argument('--device',default='cpu'); ap.add_argument('--compute',default=None); ap.add_argument('--model',default='large-v3'); ap.add_argument('--beam',type=int,default=1)
    A=ap.parse_args()
    model_ref=A.model
    if os.path.isdir(A.model): model_ref=A.model
    else:
        hits=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Systran--faster-whisper-'+A.model+'/snapshots/*'))
        if hits: model_ref=hits[0]
    compute=A.compute or ('int8' if A.device=='cpu' else 'float16')
    global BEAM; BEAM=A.beam
    print(json.dumps({'event':'load_model','model':model_ref,'device':A.device,'compute':compute}),flush=True)
    model=WhisperModel(model_ref,device=A.device,compute_type=compute)
    for d in A.dirs:
        d=Path(d); sp=d/'summary.json'
        if not sp.exists(): print(json.dumps({'dir':str(d),'error':'missing summary.json'}),flush=True); continue
        summ=json.loads(sp.read_text(encoding='utf-8'))
        rows=[]
        wavs=[]
        for wav in sorted(d.glob('held_*_student.wav')):
            stem=wav.name[:-len('_student.wav')]; wavs.append((wav,stem,int(stem.split('_')[1])-1))
        if not wavs:
            for wav in sorted(d.glob('*_student.wav')):
                stem=wav.name[:-len('_student.wav')]; mm=re.match(r'(\d+)',stem)
                if mm: wavs.append((wav,stem,int(mm.group(1))-1))
        for wav,stem,i in wavs:
            twav=d/(stem+'_teacher.wav')
            if i>=len(summ.get('rows',[])): continue
            has_teacher=twav.exists()
            ref=summ['rows'][i].get('text','')
            t0=time.time(); stxt=transcribe(model,wav); ttxt=transcribe(model,twav) if has_teacher else ''; dt=time.time()-t0
            sc=cer(ref,stxt); tc=cer(ref,ttxt) if has_teacher else {'cer':None}; scn=cer(ref,stxt,True); tcn=cer(ref,ttxt,True) if has_teacher else {'cer':None}
            rows.append({'i':i,'text':ref,'teacher_asr':ttxt,'student_asr':stxt,
                'teacher_cer':tc['cer'],'student_cer':sc['cer'],'excess_cer':(sc['cer']-tc['cer']) if has_teacher else None,
                'teacher_cer_nonum':tcn['cer'],'student_cer_nonum':scn['cer'],'excess_cer_nonum':(scn['cer']-tcn['cer']) if has_teacher else None,
                'asr_sec':dt})
        if rows:
            out={
              'n':len(rows),
              'teacher_mean_cer':(sum(r['teacher_cer'] for r in rows if r['teacher_cer'] is not None)/max(1,sum(r['teacher_cer'] is not None for r in rows))),
              'student_mean_cer':sum(r['student_cer'] for r in rows)/len(rows),
              'mean_excess_cer':(sum(r['excess_cer'] for r in rows if r['excess_cer'] is not None)/max(1,sum(r['excess_cer'] is not None for r in rows))),
              'teacher_mean_cer_nonum':(sum(r['teacher_cer_nonum'] for r in rows if r['teacher_cer_nonum'] is not None)/max(1,sum(r['teacher_cer_nonum'] is not None for r in rows))),
              'student_mean_cer_nonum':sum(r['student_cer_nonum'] for r in rows)/len(rows),
              'mean_excess_cer_nonum':(sum(r['excess_cer_nonum'] for r in rows if r['excess_cer_nonum'] is not None)/max(1,sum(r['excess_cer_nonum'] is not None for r in rows))),
              'rows':rows,
            }
            (d/'quality_asr.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps({'dir':str(d),**{k:v for k,v in out.items() if k!='rows'}},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
