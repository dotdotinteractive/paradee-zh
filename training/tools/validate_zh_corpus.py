"""Validate candidate Mandarin sentences through Kokoro/misaki zh g2p and keep the first N clean rows."""
import argparse, json, re, sys, warnings
warnings.filterwarnings('ignore')
from kokoro import KPipeline

ap = argparse.ArgumentParser()
ap.add_argument('inp')
ap.add_argument('out')
ap.add_argument('--n', type=int, default=24000)
ap.add_argument('--max-input', type=int, default=0)
A = ap.parse_args()
pipe = KPipeline(lang_code='z', device='cpu', repo_id='hexgrad/Kokoro-82M-v1.1-zh')
vocab = pipe.model.vocab
sents = json.load(open(A.inp, encoding='utf-8'))
if A.max_input: sents = sents[:A.max_input]

paren_re = re.compile(r'（([^）]{2,})）')
def malformed(s, ps):
    # Wikipedia's plain-text extraction often drops a foreign-script headword but leaves a duplicate gloss.
    for c in paren_re.findall(s):
        pos = s.find('（' + c + '）')
        if pos >= len(c) and s[pos-len(c):pos] == c:
            return 'dupe_paren'
    if re.search(r'是通常是指|称作为|被成为', s):
        return 'awkward_template'
    if not ps or any(c not in vocab for c in ps):
        return 'unknown_phoneme'
    if len(ps) > 400:
        return 'too_many_phonemes'
    return ''

kept=[]; rejected={}; phonemes={}
for idx,s in enumerate(sents):
    ps,_ = pipe.g2p(s)
    why = malformed(s, ps)
    if why:
        rejected[why] = rejected.get(why,0)+1
        continue
    kept.append(s); phonemes[s]=ps
    if len(kept)>=A.n: break

with open(A.out,'w',encoding='utf-8') as w: json.dump(kept,w,ensure_ascii=False,indent=1)
meta={
 'input_scanned': idx+1 if sents else 0, 'kept':len(kept), 'rejected':rejected,
 'chars_mean':sum(map(len,kept))/len(kept) if kept else 0,
 'phonemes_mean':sum(len(phonemes[s]) for s in kept)/len(kept) if kept else 0,
 'target':A.n,
}
with open(A.out+'.validate.json','w',encoding='utf-8') as w: json.dump(meta,w,ensure_ascii=False,indent=2)
print(json.dumps(meta,ensure_ascii=False))
