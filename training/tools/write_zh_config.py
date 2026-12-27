"""Write config.json metadata for a single-voice Mandarin Paradee export directory."""
import argparse, glob, json
from pathlib import Path

ap=argparse.ArgumentParser(); ap.add_argument('export_dir'); ap.add_argument('--voice',default='zf_001')
A=ap.parse_args(); out=Path(A.export_dir)
zh_config=sorted(glob.glob(str(Path.home()/'.cache/huggingface/hub/models--hexgrad--Kokoro-82M-v1.1-zh/snapshots/*/config.json')))
if not zh_config: raise SystemExit('Kokoro zh config.json not found in HF cache')
z=json.load(open(zh_config[-1],encoding='utf-8'))
config={
 'model_type':'paradee',
 'version':'1.3-zh+zf_001',
 'sample_rate':24000,
 'n_token':178,
 'voices':[A.voice],
 'vocab':z['vocab'],
 'teacher':'hexgrad/Kokoro-82M-v1.1-zh',
 'languages':{A.voice:'zh-cn'},
 'g2p':{'type':'misaki-zh','version':'1.1','note':'ids must use the hexgrad/Kokoro-82M-v1.1-zh vocab exactly as training did'},
}
(out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
print({'written':str(out/'config.json'),'vocab':len(config['vocab']),'voices':config['voices']})
