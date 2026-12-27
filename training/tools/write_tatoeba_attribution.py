"""Write attribution metadata for the selected Tatoeba supplement rows."""
import bz2,json,re,unicodedata,opencc
cc=opencc.OpenCC('t2s')
sel=json.load(open('data/zh_tatoeba_candidates.json',encoding='utf-8'))
def norm(text):
 s=unicodedata.normalize('NFKC',cc.convert(text)).strip(); s=re.sub(r'\.{3,}','……',s); s=re.sub(r'…{2,}','……',s); s=re.sub(r'\s+',' ',s); s=s.replace('甚么','什么'); s=re.sub(r'\s+([,.!?;:，。！？；：])',r'\1',s)
 return s
meta={}
for line in bz2.open('data/external/cmn_sentences_detailed.tsv.bz2','rt',encoding='utf-8'):
 parts=line.rstrip('\n').split('\t')
 if len(parts)<4: continue
 sid,lang,text,user=parts[:4]; s=norm(text)
 if s not in meta: meta[s]={'sentence_id':sid,'author':user,'original_text':text,'source_url':f'https://tatoeba.org/en/sentences/show/{sid}'}
missing=[]; rows=[]
for s in sel:
 m=meta.get(s)
 if not m: missing.append(s); m={'sentence_id':None,'author':None,'original_text':None,'source_url':None}
 rows.append({'normalized_text':s,**m,'license':'CC BY 2.0 FR','attribution':'Tatoeba author '+str(m['author'])})
with open('data/zh_tatoeba_attribution.jsonl','w',encoding='utf-8') as w:
 for r in rows: w.write(json.dumps(r,ensure_ascii=False)+'\n')
print(json.dumps({'rows':len(rows),'missing':len(missing),'authors':len(set(r['author'] for r in rows if r['author']))},ensure_ascii=False))
