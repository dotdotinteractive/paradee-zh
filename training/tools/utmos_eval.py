"""UTMOS22-strong naturalness scoring for eval_zh_full output dirs.
Run with the kokoro python plus PYTHONPATH pointing at the CUDA torch install.
usage: utmos_eval.py EVAL_DIR [EVAL_DIR...] [--device cuda|cpu]
"""
import argparse,json,warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import torch, librosa

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('dirs',nargs='+'); ap.add_argument('--device',default='cuda')
    A=ap.parse_args()
    predictor=torch.hub.load('tarepan/SpeechMOS:v1.2.0','utmos22_strong',trust_repo=True).to(A.device).eval()
    for d0 in A.dirs:
        d=Path(d0); rows=[]
        wavlist=sorted(d.glob('held_*_student.wav')) or sorted(d.glob('*_student.wav'))
        for wav in wavlist:
            stem=wav.name[:-len('_student.wav')]
            for kind in ['student','teacher']:
                p=d/(stem+'_'+kind+'.wav')
                if not p.exists(): continue
                wave,sr=librosa.load(str(p),sr=None,mono=True)
                x=torch.from_numpy(wave).float().unsqueeze(0).to(A.device)
                with torch.no_grad(): score=float(predictor(x,sr).cpu()[0])
                rows.append({'i':int(stem.split('_')[1])-1 if stem.startswith('held_') else int(stem.split('_')[0])-1,'kind':kind,'wav':p.name,'utmos':score})
        if rows:
            st=[r['utmos'] for r in rows if r['kind']=='student']; te=[r['utmos'] for r in rows if r['kind']=='teacher']
            out={'n_student':len(st),'n_teacher':len(te),
                 'student_mean_utmos':sum(st)/len(st) if st else None,
                 'teacher_mean_utmos':sum(te)/len(te) if te else None,
                 'student_minus_teacher':(sum(st)/len(st)-sum(te)/len(te)) if st and te else None,
                 'rows':rows}
            (d/'quality_utmos.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps({'dir':str(d),**{k:v for k,v in out.items() if k!='rows'}},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
