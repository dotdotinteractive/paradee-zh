"""Basic waveform health audit for generated Mandarin WAV directories.
usage: check_wav_health.py DIR [DIR...] [--pattern *_student.wav] [--out-json PATH]
"""
import argparse, json
from pathlib import Path
import numpy as np, soundfile as sf

ap=argparse.ArgumentParser(); ap.add_argument('dirs',nargs='+'); ap.add_argument('--pattern',default='*_student.wav'); ap.add_argument('--out-json',default='')
A=ap.parse_args(); allres=[]
for d0 in A.dirs:
 d=Path(d0); rows=[]; bad=[]
 for p in sorted(d.glob(A.pattern)):
  try:
   x,sr=sf.read(p)
   x=np.asarray(x); finite=bool(np.isfinite(x).all()); peak=float(np.max(np.abs(x))) if x.size else 0.0; rms=float(np.sqrt(np.mean(x*x))) if x.size else 0.0
   clip=float(np.mean(np.abs(x)>0.98)) if x.size else 0.0; sec=len(x)/sr if sr else 0.0
   nz=np.flatnonzero(np.abs(x)>0.005); lead=(nz[0]/sr if nz.size else sec); trail=((len(x)-1-nz[-1])/sr if nz.size else 0.0)
   row={'wav':p.name,'sr':sr,'sec':sec,'finite':finite,'peak':peak,'rms':rms,'clip_frac':clip,'lead_silence_sec':lead,'trail_silence_sec':trail}
   if (not finite) or sec<0.15 or peak<0.01 or peak>1.2 or clip>0.01: bad.append(row)
   rows.append(row)
  except Exception as e:
   bad.append({'wav':p.name,'error':str(e)})
 res={'dir':str(d),'n':len(rows),'bad_n':len(bad),'bad':bad,
      'mean_peak':float(np.mean([r['peak'] for r in rows])) if rows else 0,
      'mean_rms':float(np.mean([r['rms'] for r in rows])) if rows else 0,
      'mean_trail_silence_sec':float(np.mean([r['trail_silence_sec'] for r in rows])) if rows else 0,
      'rows':rows}
 out=d/'wav_health.json'; out.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
 allres.append({k:v for k,v in res.items() if k not in ('rows','bad')})
 print(json.dumps(allres[-1],ensure_ascii=False),flush=True)
if A.out_json: Path(A.out_json).write_text(json.dumps(allres,ensure_ascii=False,indent=2),encoding='utf-8')
