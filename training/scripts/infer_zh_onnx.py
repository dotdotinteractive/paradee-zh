"""Run a single-voice Mandarin Paradee ONNX model from Chinese text through misaki zh.
usage: infer_zh_onnx.py MODEL TEXT [-o out.wav] [--speed 1.0] [--threads 1]
"""
import argparse, re, warnings
warnings.filterwarnings('ignore')
import numpy as np, soundfile as sf, onnxruntime as ort
from kokoro import KPipeline
from zh_sentence_split import sentence_parts

ap=argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('text'); ap.add_argument('-o','--out',default='out_zh.wav'); ap.add_argument('--speed',type=float,default=1.0); ap.add_argument('--threads',type=int,default=1)
A=ap.parse_args()
pipe=KPipeline(lang_code='z',device='cpu',repo_id='hexgrad/Kokoro-82M-v1.1-zh')
vocab=pipe.model.vocab
# Split into sentence-sized chunks, then synthesize and concatenate with a small pause.
parts=sentence_parts(A.text)
if not parts: raise ValueError("empty input text")
so=ort.SessionOptions(); so.intra_op_num_threads=A.threads; so.inter_op_num_threads=1
sess=ort.InferenceSession(A.model,so,providers=['CPUExecutionProvider'])
ys=[]; meta=[]
for pi, part in enumerate(parts):
    ps,_=pipe.g2p(part.strip())
    ids=np.array([[0,*[vocab[c] for c in ps if c in vocab],0]],dtype=np.int64)
    if ids.shape[1] > 512: raise ValueError(f"sentence too long for Paradee: {ids.shape[1]} tokens > 512")
    feed={'input_ids':ids,'speed':np.array([A.speed],dtype=np.float32)}
    if any(x.name=='voice' for x in sess.get_inputs()): feed['voice']=np.array([0],dtype=np.int64)
    y=sess.run(None,feed)[0][0]
    ys.append(y.astype(np.float32)); meta.append({'text':part,'phonemes':ps,'tokens':int(ids.shape[1]),'samples':int(len(y))})
    if pi != len(parts)-1: ys.append(np.zeros(7200,dtype=np.float32))
y=np.concatenate(ys) if ys else np.zeros(0,dtype=np.float32)
sf.write(A.out,y,24000)
print({'out':A.out,'seconds':len(y)/24000,'parts':meta})
