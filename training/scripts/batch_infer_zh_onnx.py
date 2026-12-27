"""Batch Mandarin ONNX inference on independent test JSON.
usage: batch_infer_zh_onnx.py MODEL [--data data/zh_independent_test.json] [--out out/onnx_independent] [--threads 4]
"""
import argparse, json, os, re, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, soundfile as sf, onnxruntime as ort
from kokoro import KPipeline
from zh_sentence_split import sentence_parts

ap=argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--data',default='data/zh_independent_test.json'); ap.add_argument('--out',default='out/onnx_independent'); ap.add_argument('--speed',type=float,default=1.0); ap.add_argument('--threads',type=int,default=4)
A=ap.parse_args(); os.makedirs(A.out,exist_ok=True)
items=json.load(open(A.data,encoding='utf-8'))
pipe=KPipeline(lang_code='z',device='cpu',repo_id='hexgrad/Kokoro-82M-v1.1-zh')
vocab=pipe.model.vocab
so=ort.SessionOptions(); so.intra_op_num_threads=A.threads; so.inter_op_num_threads=1
sess=ort.InferenceSession(A.model,so,providers=['CPUExecutionProvider'])
has_voice=any(x.name=='voice' for x in sess.get_inputs())
rows=[]; total_audio=total_time=0.0
for i,item in enumerate(items):
 text=item['text']; parts=sentence_parts(text)
 ys=[]; metas=[]
 for pi,part in enumerate(parts):
  ps,_=pipe.g2p(part.strip())
  ids=np.array([[0,*[vocab[c] for c in ps if c in vocab],0]],dtype=np.int64)
  if ids.shape[1] > 512: raise ValueError(f"sentence too long for Paradee: {ids.shape[1]} tokens > 512")
  feed={'input_ids':ids,'speed':np.array([A.speed],dtype=np.float32)}
  if has_voice: feed['voice']=np.array([0],dtype=np.int64)
  t0=time.perf_counter(); y=sess.run(None,feed)[0][0]; dt=time.perf_counter()-t0
  ys.append(y.astype(np.float32)); total_audio+=len(y)/24000; total_time+=dt
  metas.append({'text':part,'phonemes':ps,'tokens':int(ids.shape[1]),'samples':int(len(y)),'infer_sec':dt})
  if pi!=len(parts)-1: ys.append(np.zeros(7200,dtype=np.float32))
 y=np.concatenate(ys)
 name=f"{i+1:03d}_{item.get('cat','item')}_student.wav"; sf.write(os.path.join(A.out,name),y,24000)
 rows.append({'i':i,'cat':item.get('cat',''),'text':text,'wav':name,'seconds':len(y)/24000,'parts':metas})
meta={'model':A.model,'n':len(rows),'audio_sec':total_audio,'infer_sec':total_time,'xrt':total_audio/max(total_time,1e-9),'rows':rows}
json.dump(meta,open(os.path.join(A.out,'summary.json'),'w',encoding='utf-8'),ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in meta.items() if k!='rows'},ensure_ascii=False,indent=2))
