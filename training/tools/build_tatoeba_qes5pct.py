"""Build a narrow question/exclamation/short Tatoeba-v3 decoder-adaptation subset.

Target size is 1,200 rows: 400 per category. Mixed with the 23,800 trainable Wiki rows
(24,000 minus the 200-row shard-0000 holdout), this is 4.8% of the sampler population.
Rows are drawn only from the validated teacher_tatoeba_v3 shards and exclude exact or
punctuation-normalized matches with all current independent/fresh evaluation prompts.
"""
import glob, json, os, random, re, unicodedata
import torch

OUT='data/teacher_tatoeba_v3_qes5pct'
META='data/tatoeba_v3_qes5pct_selection.jsonl'
ATTR='data/zh_tatoeba_attribution_v3.jsonl'
SEED=20261227
PER_CAT=400

def norm_text(s):
    s=unicodedata.normalize('NFKC',s).strip()
    s=re.sub(r'\s+',' ',s)
    return s

def pnorm(s):
    return re.sub(r'[\s,.!?;:，。！？；：“”‘’（）()、…\-]','',norm_text(s))

def cat(s):
    if re.search(r'[?？]\s*$',s) or re.search(r'吗|什么|为什么|哪|谁|怎么|多少|几点',s): return 'question'
    if re.search(r'[!！]\s*$',s): return 'exclamation'
    if len(s)<=14: return 'short'
    return 'other'

excl=set(); excl_pn=set()
for fn in ('data/zh_independent_test.json','data/zh_independent_test_extended.json','data/zh_final_fresh_test.json','data/zh_tatoeba_eval_candidates.json'):
    if not os.path.exists(fn): continue
    for x in json.load(open(fn,encoding='utf-8')):
        s=x['text'] if isinstance(x,dict) else x
        excl.add(norm_text(s)); excl_pn.add(pnorm(s))

attr={}
if os.path.exists(ATTR):
    for line in open(ATTR,encoding='utf-8'):
        r=json.loads(line); attr[norm_text(r.get('normalized_text',''))]=r

buckets={k:[] for k in ('question','exclamation','short')}
seen=set()
for sh in sorted(glob.glob('data/teacher_tatoeba_v3/shard_*.pt')):
    for ri,r in enumerate(torch.load(sh,map_location='cpu')):
        s=norm_text(r['text']); k=cat(s)
        if k not in buckets or s in seen: continue
        if s in excl or pnorm(s) in excl_pn: continue
        seen.add(s); buckets[k].append((sh,ri,r,s))

rng=random.Random(SEED)
os.makedirs(OUT,exist_ok=True)
selected=[]
for k,rows in buckets.items():
    rng.shuffle(rows)
    if len(rows)<PER_CAT: raise RuntimeError(f'{k}: only {len(rows)} rows available')
    selected += [(k,sh,ri,r,s) for sh,ri,r,s in rows[:PER_CAT]]
# Round-robin the categories so every output shard is mixed, then write three 400-row shards.
bycat={k:[x for x in selected if x[0]==k] for k in buckets}
inter=[]
for i in range(PER_CAT):
    for k in ('question','exclamation','short'): inter.append(bycat[k][i])
rng.shuffle(inter)
counts={}; hours=0.0
for shard_i in range(3):
    chunk=inter[shard_i*PER_CAT:(shard_i+1)*PER_CAT]
    rows=[]
    for k,sh,ri,r,s in chunk:
        rows.append(r); counts[k]=counts.get(k,0)+1; hours += len(r['audio'])/(24000.0*3600.0)
    torch.save(rows,os.path.join(OUT,f'shard_{shard_i:04d}.pt'))
with open(META,'w',encoding='utf-8') as w:
    for j,(k,sh,ri,r,s) in enumerate(inter):
        a=attr.get(s,{})
        w.write(json.dumps({'selection_index':j,'cat':k,'source_shard':os.path.basename(sh),'source_row':ri,'text':s,
            'sentence_id':a.get('sentence_id'),'author':a.get('author'),'source_url':a.get('source_url'),
            'license':a.get('license','CC BY 2.0 FR'),'attribution':a.get('attribution','Tatoeba author '+str(a.get('author')))},ensure_ascii=False)+'\n')
manifest={'created':'2026-12-27','reason':'subset of validated CUDA teacher_tatoeba_v3 rows for narrow decoder adaptation','cpu_shards':[],
    'accepted_cuda_shards':[f'shard_{i:04d}.pt' for i in range(3)],'source_manifest':'data/teacher_tatoeba_v3/cuda_accepted_manifest.json'}
json.dump(manifest,open(os.path.join(OUT,'cuda_accepted_manifest.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2)
summary={'out':OUT,'rows':len(inter),'counts':{k:sum(1 for x in inter if x[0]==k) for k in buckets},'per_cat':PER_CAT,'seed':SEED,
         'excluded_eval_prompts':len(excl),'audio_hours':hours,'selection_meta':META,'license':'Tatoeba CC BY 2.0 FR; attribution rows in '+META}
json.dump(summary,open(os.path.join(OUT,'selection_summary.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False,indent=2))
