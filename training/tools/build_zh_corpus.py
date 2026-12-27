"""Clean, simplify, filter, deduplicate and shuffle Mandarin Wikipedia sentence candidates."""
import argparse, json, random, re, sys
import opencc

ap = argparse.ArgumentParser()
ap.add_argument('candidates')
ap.add_argument('out')
ap.add_argument('--n', type=int, default=24000)
ap.add_argument('--seed', type=int, default=20261226)
ap.add_argument('--min-chars', type=int, default=15)
ap.add_argument('--max-chars', type=int, default=60)
A = ap.parse_args()
cc = opencc.OpenCC('t2s')

# Characters accepted in final training text. Latin letters are intentionally excluded because
# misaki zh without an English fallback emits unknown tokens for them.
allowed = re.compile(r'^[\u4e00-\u9fff0-9０-９，。！？；：、“”‘’（）《》〈〉「」『』—…％%]+$')
ascii_re = re.compile(r'[A-Za-z]')
cjk_re = re.compile(r'[\u4e00-\u9fff]')
space_re = re.compile(r'\s+')
multi_punct = re.compile(r'([，。！？；：、])\1+')
punct_edges = '，、：；,;:、'

def bad_parentheses(s):
    if s.count('（') != s.count('）') or s.count('《') != s.count('》') or s.count('“') != s.count('”'):
        return True
    for c in re.findall(r'（([^）]*)）', s):
        if len(c) <= 2 or c[0] in punct_edges or c[-1] in punct_edges or c.endswith('为') or c.startswith('为'):
            return True
    return False

stats = {'raw':0, 'ascii':0, 'allowed':0, 'len':0, 'cjk_ratio':0, 'dupe':0, 'empty':0, 'kept':0}
seen = set(); out = []
for line in open(A.candidates, encoding='utf-8'):
    stats['raw'] += 1
    try: row = json.loads(line)
    except Exception: continue
    s = row['sentence']
    s = cc.convert(s)
    # Foreign-name middle dots are not represented by misaki zh; removing them preserves pronunciation order.
    s = s.replace('·', '').replace('・', '').replace('•', '')
    s = space_re.sub('', s)
    s = s.replace('（）', '').replace('()', '')
    s = multi_punct.sub(r'\1', s)
    if not s or not cjk_re.search(s):
        stats['empty'] += 1; continue
    if ascii_re.search(s):
        stats['ascii'] += 1; continue
    if bad_parentheses(s) or re.search(r'[为是][，。；]', s) or '“”' in s or '《》' in s:
        stats['allowed'] += 1; continue
    if not allowed.match(s):
        stats['allowed'] += 1; continue
    if not (A.min_chars <= len(s) <= A.max_chars):
        stats['len'] += 1; continue
    cjk = len(cjk_re.findall(s))
    if cjk / len(s) < 0.72:
        stats['cjk_ratio'] += 1; continue
    if s in seen:
        stats['dupe'] += 1; continue
    seen.add(s); out.append({'text': s, 'title': row.get('title','')})
    stats['kept'] += 1

rnd = random.Random(A.seed); rnd.shuffle(out)
sel = out[:A.n]
texts = [r['text'] for r in sel]
with open(A.out, 'w', encoding='utf-8') as w:
    json.dump(texts, w, ensure_ascii=False, indent=1)
meta = {
    'requested': A.n, 'selected': len(texts), 'stats': stats,
    'chars': {'min': min(map(len,texts)) if texts else 0, 'max': max(map(len,texts)) if texts else 0,
              'mean': sum(map(len,texts))/len(texts) if texts else 0},
    'seed': A.seed, 'min_chars': A.min_chars, 'max_chars': A.max_chars,
    'source': 'wikimedia/wikipedia 20231101.zh train-00000-of-00006, CC BY-SA 3.0'
}
with open(A.out + '.meta.json', 'w', encoding='utf-8') as w:
    json.dump(meta, w, ensure_ascii=False, indent=2)
print(json.dumps(meta, ensure_ascii=False))
