"""Stream Chinese Wikipedia parquet and extract candidate sentences (pre-OpenCC)."""
import argparse, json, re, sys
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument('parquet')
ap.add_argument('out')
ap.add_argument('--max-per-article', type=int, default=2)
ap.add_argument('--max-articles', type=int, default=0)
A = ap.parse_args()

# Split after terminal sentence punctuation. Chinese Wikipedia text uses both traditional and simplified.
term = '。！？!?'
split_re = re.compile(r'(?<=[。！？!?])')
ws_re = re.compile(r'\s+')

def pieces(text):
    for para in text.split('\n'):
        para = para.strip()
        if not para or len(para) < 15:
            continue
        for s in split_re.split(para):
            s = ws_re.sub('', s.strip())
            if len(s) < 15 or len(s) > 90:
                continue
            if not s[-1] in term:
                continue
            yield s

nart = 0; nout = 0
with open(A.out, 'w', encoding='utf-8') as w:
    pf = pq.ParquetFile(A.parquet)
    for batch in pf.iter_batches(batch_size=256, columns=['title', 'text']):
        d = batch.to_pydict()
        for title, text in zip(d['title'], d['text']):
            nart += 1
            if A.max_articles and nart > A.max_articles:
                break
            if any(x in title for x in ('消歧义', '消歧義')):
                continue
            got = 0
            for s in pieces(text or ''):
                w.write(json.dumps({'title': title, 'sentence': s}, ensure_ascii=False) + '\n')
                nout += 1; got += 1
                if got >= A.max_per_article:
                    break
        if A.max_articles and nart >= A.max_articles:
            break
print(json.dumps({'articles_scanned': nart, 'candidates': nout}, ensure_ascii=False))
