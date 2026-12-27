"""Scan phoneme coverage in generated teacher shard directories."""
import sys,glob,json,torch,collections
out={}
for d in sys.argv[1:]:
 cnt=collections.Counter(); rows=0; chars=0
 for p in sorted(glob.glob(d+'/shard_*.pt')):
  rr=torch.load(p,map_location='cpu')
  for r in rr:
   rows+=1; cnt.update(r.get('ps','')); chars+=len(r.get('ps',''))
  del rr
 out[d]={'rows':rows,'phoneme_chars':chars,'unique':len(cnt),'counts':dict(cnt)}
 print(d,'rows',rows,'unique',len(cnt),'mean_len',chars/max(rows,1))
 print(''.join(sorted(cnt)))
json.dump(out,open('logs/phoneme_coverage.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
