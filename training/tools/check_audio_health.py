"""Basic shipping-WAV health scan: finite, nonempty, clipping, peak/RMS, edge silence.
usage: check_audio_health.py DIR [DIR...]
"""
import sys,json,glob
from pathlib import Path
import numpy as np, soundfile as sf
out=[]
for d in sys.argv[1:]:
    rows=[]
    for p in sorted(glob.glob(str(Path(d)/'*.wav'))):
        x,sr=sf.read(p,dtype='float32')
        if x.ndim!=1: x=x[:,0]
        finite=bool(np.isfinite(x).all()); n=len(x); peak=float(np.abs(x).max()) if n else 0.0
        clip=bool((np.abs(x)>=0.999).any()) if n else True
        rms=float(np.sqrt(np.mean(x*x))) if n else 0.0
        # Leading/trailing near-silence in ms at -60 dBFS threshold.
        th=10**(-60/20); idx=np.flatnonzero(np.abs(x)>th) if n else np.array([])
        lead=trail=0.0
        if len(idx):
            lead=idx[0]/sr*1000; trail=(n-1-idx[-1])/sr*1000
        rows.append({'file':str(p),'samples':int(n),'sec':n/sr,'finite':finite,'empty':n==0,'peak':peak,'clipped':clip,'clip_count':int((np.abs(x)>=0.999).sum()) if n else 0,'rms':rms,'leading_silence_ms':lead,'trailing_silence_ms':trail})
    bad=[r for r in rows if (not r['finite']) or r['empty'] or r['clipped'] or r['rms']<1e-5]
    summ={'dir':d,'n':len(rows),'bad':len(bad),'ok':not bad,'max_peak':max([r['peak'] for r in rows],default=0),'max_clip_count':max([r['clip_count'] for r in rows],default=0),'min_rms':min([r['rms'] for r in rows],default=0),'max_rms':max([r['rms'] for r in rows],default=0),'rows':rows}
    print(json.dumps({k:v for k,v in summ.items() if k!='rows'},ensure_ascii=False),flush=True)
    Path(d,'audio_health.json').write_text(json.dumps(summ,ensure_ascii=False,indent=2),encoding='utf-8')
    out.append(summ)
if out and not all(x['ok'] for x in out): sys.exit(1)
