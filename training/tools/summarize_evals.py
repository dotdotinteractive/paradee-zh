"""Print a compact table of Mandarin eval directories.
usage: summarize_evals.py OUT_GLOB [OUT_GLOB...]
"""
import sys, glob, json, os
paths=[]
for pat in sys.argv[1:] or ['out/*']:
    paths.extend(sorted(glob.glob(pat)))
print('dir\tn\tdtw\traw\tdur_ms\tlen_ratio\tp95dur\tcer\texcess_cer\tutmos\tutmos_diff')
for d in paths:
    sp=os.path.join(d,'summary.json')
    if not os.path.exists(sp): continue
    try: s=json.load(open(sp))
    except Exception: continue
    q={}; u={}
    try: q=json.load(open(os.path.join(d,'quality_asr.json')))
    except Exception: pass
    try: u=json.load(open(os.path.join(d,'quality_utmos.json')))
    except Exception: pass
    def fmt(x,nd=4): return '' if x is None else f'{x:.{nd}f}' if isinstance(x,(int,float)) else str(x)
    print('\t'.join([d,str(s.get('n','')),fmt(s.get('dtw_l1')),fmt(s.get('raw_l1')),fmt(s.get('duration_delta_ms'),1),fmt(s.get('mean_len_ratio')),fmt(s.get('p95_abs_duration_error')),fmt(q.get('student_mean_cer')),fmt(q.get('mean_excess_cer')),fmt(u.get('student_mean_utmos'),3),fmt(u.get('student_minus_teacher'),3)]))
