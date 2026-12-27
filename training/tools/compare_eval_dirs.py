"""Compare eval/independent summary.json files.
usage: compare_eval_dirs.py DIR...
"""
import sys,json,os
rows=[]
for d in sys.argv[1:]:
 p=os.path.join(d,'summary.json')
 if not os.path.exists(p):continue
 x=json.load(open(p,encoding='utf-8'))
 rows.append({'dir':d,**{k:v for k,v in x.items() if k not in ('rows','texts','parts')}})
print(json.dumps(rows,ensure_ascii=False,indent=2))
