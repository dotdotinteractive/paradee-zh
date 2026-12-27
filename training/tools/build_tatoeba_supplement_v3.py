"""Build a larger stratified simplified-Mandarin conversational supplement from Tatoeba cmn exports.
Excludes every current independent-eval text exactly after the same normalization.
Writes candidates plus attribution metadata (CC BY 2.0 FR).
"""
import bz2, json, random, re, unicodedata
import opencc

INP='data/external/cmn_sentences.tsv.bz2'; DETAIL='data/external/cmn_sentences_detailed.tsv.bz2'
OUT='data/zh_tatoeba_candidates_v3.json'; ATTR='data/zh_tatoeba_attribution_v3.jsonl'
random.seed(20261226); cc=opencc.OpenCC('t2s')
bad=re.compile(r'[A-Za-z@/\\_<>#\[\]{}]|https?|&#')
drop_words=re.compile(r'他妈的|混蛋|操你|妈的|白痴|强奸|卖淫|六四|恐怖主义|恐怖分子')
def norm(text):
    s=unicodedata.normalize('NFKC',cc.convert(text)).strip()
    s=re.sub(r'\.{3,}','……',s); s=re.sub(r'…{2,}','……',s)
    s=re.sub(r'\s+',' ',s); s=s.replace('甚么','什么'); s=re.sub(r'\s+([,.!?;:，。！？；：])', r'\1', s)
    return s
def pnorm(s):
    return re.sub(r'[\s,.!?;:，。！？；：“”‘’（）()、…\-]','',s)
excl=set(); excl_pn=set()
for f in ('data/zh_tatoeba_eval_candidates.json','data/zh_independent_test.json','data/zh_independent_test_extended.json'):
    for x in json.load(open(f,encoding='utf-8')):
        xs=norm(x['text'] if isinstance(x,dict) else x); excl.add(xs); excl_pn.add(pnorm(xs))
rows=[]; seen=set(excl); name_counts={"汤姆":0,"玛丽":0,"约翰":0}
meta={}
for line in bz2.open(DETAIL,'rt',encoding='utf-8'):
    parts=line.rstrip('\n').split('\t')
    if len(parts)<4: continue
    sid,lang,text,user=parts[:4]; s=norm(text)
    if s not in meta: meta[s]={'sentence_id':sid,'author':user,'original_text':text,'source_url':f'https://tatoeba.org/en/sentences/show/{sid}'}
for line in bz2.open(INP,'rt',encoding='utf-8'):
    try: sid,lang,text=line.rstrip('\n').split('\t',2)
    except ValueError: continue
    s=norm(text)
    if bad.search(s) or drop_words.search(s) or re.search(r'[著妳牠]', s) or re.search(r'[（(][^）)]{1,8}[）)]', s): continue
    if not (4 <= len(s) <= 60) or len(re.findall(r'[\u4e00-\u9fff]',s))<4: continue
    if len(re.findall(r'[^\u4e00-\u9fff0-9零〇一二三四五六七八九十百千万亿两,.!?;:，。！？；：“”‘’（）()、…\- ]',s)): continue
    if s in seen or pnorm(s) in excl_pn: continue
    name_hit=False
    for nm in name_counts:
        if nm in s:
            if name_counts[nm] >= 30: name_hit=True
            else: name_counts[nm] += 1
            break
    if name_hit: continue
    seen.add(s); rows.append(s)

def cat(s):
    if re.search(r'[?？]\s*$',s) or re.search(r'吗|什么|为什么|哪|谁|怎么|多少|几点',s): return 'question'
    if re.search(r'[!！]\s*$',s): return 'exclamation'
    if re.search(r'^(请|别|不要|让|快|慢|记得|千万)',s): return 'request'
    if re.search(r'[0-9]|百分之|点[0-9零一二三四五六七八九]|[0-9]+[年月日号点分秒]',s): return 'number'
    if len(s)<=14: return 'short'
    return 'declarative'
buckets={k:[] for k in ('question','exclamation','request','number','short','declarative')}
for s in rows: buckets[cat(s)].append(s)
for x in buckets.values(): random.shuffle(x)
v2_rows=set(json.load(open('data/zh_tatoeba_candidates.json',encoding='utf-8')))
for x in buckets.values(): x.sort(key=lambda s: s not in v2_rows)
targets={'question':3000,'exclamation':1500,'request':1500,'number':800,'short':2000,'declarative':1200}
out=[]; used=set()
for k,n in targets.items():
    for s in buckets[k]:
        if s not in used:
            out.append(s); used.add(s)
        if sum(1 for x in out if cat(x)==k)>=n: break
random.shuffle(out)
json.dump(out,open(OUT,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
counts={k:sum(cat(s)==k for s in out) for k in buckets}
missing=[]; attribution=[]
for s in out:
    m=meta.get(s)
    if not m: missing.append(s); m={'sentence_id':None,'author':None,'original_text':None,'source_url':None}
    attribution.append({'normalized_text':s,**m,'license':'CC BY 2.0 FR','attribution':'Tatoeba author '+str(m['author'])})
with open(ATTR,'w',encoding='utf-8') as w:
    for r in attribution: w.write(json.dumps(r,ensure_ascii=False)+'\n')
meta_out={'input_unique':len(rows),'candidates':len(out),'counts':counts,'excluded_eval_texts':len(excl),'attribution_rows':len(attribution),'attribution_missing':len(missing),'license':'Tatoeba sentences CC BY 2.0 FR; attribution required','source':'https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences.tsv.bz2'}
json.dump(meta_out,open(OUT+'.meta.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print(json.dumps(meta_out,ensure_ascii=False))
