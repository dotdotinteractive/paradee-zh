"""Write a static HTML listening review page for Mandarin eval/inference directories.
usage: write_zh_listening_page.py OUT_HTML DIR [DIR...]
"""
import sys,os,json,glob,html
from pathlib import Path
out=Path(sys.argv[1]); dirs=[Path(x) for x in sys.argv[2:]]
parts=['<!doctype html><meta charset="utf-8"><title>Mandarin Paradee listening review</title>',
'<style>body{font-family:sans-serif;max-width:1100px;margin:24px auto;line-height:1.45}table{border-collapse:collapse;width:100%;margin-bottom:32px}td,th{border-bottom:1px solid #ddd;padding:6px;vertical-align:top}audio{width:260px;height:32px}.cat{color:#777;font-size:12px}.metric{color:#555;font-size:13px}</style>',
'<h1>Mandarin Paradee listening review</h1>']
for d in dirs:
    if not d.exists(): continue
    parts.append(f'<h2>{html.escape(str(d))}</h2>')
    sp=d/'summary.json'
    rows=[]; meta={}
    if sp.exists():
        summ=json.loads(sp.read_text(encoding='utf-8')); rows=summ.get('rows',[]); meta={k:v for k,v in summ.items() if k not in ('rows','texts','parts')}
        parts.append('<div class="metric">'+html.escape(json.dumps(meta,ensure_ascii=False)[:1200])+'</div>')
    wavs=sorted(glob.glob(str(d/'*.wav')))
    if rows:
        parts.append('<table><tr><th>#</th><th>category/text</th><th>teacher/reference</th><th>student/candidate</th></tr>')
        for row in rows:
            i=row.get('i',0); text=row.get('text',''); cat=row.get('cat','')
            stem_held=f'held_{i+1:03d}'; stem_plain=f'{i+1:03d}_{cat}'
            tw=st=None
            for stem in (stem_held,stem_plain):
                for suffix in ('_teacher.wav','_reference.wav'):
                    p=d/(stem+suffix)
                    if p.exists(): tw=p
                for suffix in ('_student.wav',):
                    p=d/(stem+suffix)
                    if p.exists(): st=p
            def link(p,label):
                if not p:return ''
                rel=os.path.relpath(p,out.parent)
                return f'<audio controls preload="none" src="{html.escape(rel)}"></audio><div class="cat">{html.escape(p.name)}</div>'
            parts.append(f'<tr><td>{i+1}</td><td><div class="cat">{html.escape(cat)}</div>{html.escape(text)}</td><td>{link(tw,"teacher")}</td><td>{link(st,"student")}</td></tr>')
        parts.append('</table>')
    elif wavs:
        parts.append('<table>')
        for p in wavs:
            rel=os.path.relpath(Path(p),out.parent)
            parts.append(f'<tr><td>{html.escape(os.path.basename(p))}</td><td><audio controls preload="none" src="{html.escape(rel)}"></audio></td></tr>')
        parts.append('</table>')
out.write_text('\n'.join(parts),encoding='utf-8')
print({'written':str(out),'dirs':len(dirs)})
