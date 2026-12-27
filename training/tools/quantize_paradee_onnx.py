"""Apply the Paradee v1.2 export weight-compression transform to an ONNX graph.
usage: quantize_paradee_onnx.py IN.onnx OUT.onnx
Weight matrices become per-output-channel int8, other sizable float vectors fp16, and the fixed STFT/ISTFT DFT bases are regenerated at load time.
"""
import sys,os,torch,numpy as np,onnx
from onnx import numpy_helper, helper, TensorProto
inp,out=sys.argv[1:3]
g=onnx.load(inp);nq=nh=nb=0;new_nodes=[]
def basis(n,inverse):
    w=torch.hann_window(n,dtype=torch.float64);k=torch.arange(n//2+1,dtype=torch.float64)[:,None];ang=2*torch.pi*((k*torch.arange(n,dtype=torch.float64))%n)/n
    c=torch.full((n//2+1,1),2.0,dtype=torch.float64);c[0]=c[-1]=1
    return ((torch.cat([torch.cos(ang)*c,-torch.sin(ang)*c])/n*w) if inverse else (torch.cat([torch.cos(ang),-torch.sin(ang)])*w)).float()[:,None].numpy()
def basis_nodes(name,n,inverse):
    p=name+'_gen_';K=n//2+1;row=np.ones((2*K,1),np.float32)
    if inverse:row[:]=2/n;row[[0,K-1,K,2*K-1]]=1/n
    g.graph.initializer.extend([numpy_helper.from_array(np.arange(K,dtype=np.int64)[:,None],p+'k'),numpy_helper.from_array(np.arange(n,dtype=np.int64)[None],p+'n'),
        numpy_helper.from_array(np.array(n,np.int64),p+'N'),numpy_helper.from_array(np.array(2*np.pi/n,np.float32),p+'c'),
        numpy_helper.from_array(torch.hann_window(n).numpy()[None],p+'w'),numpy_helper.from_array(row,p+'row'),numpy_helper.from_array(np.array([1],np.int64),p+'ax')])
    return [helper.make_node('Mul',[p+'k',p+'n'],[p+'kn']),helper.make_node('Mod',[p+'kn',p+'N'],[p+'m']),
            helper.make_node('Cast',[p+'m'],[p+'mf'],to=TensorProto.FLOAT),helper.make_node('Mul',[p+'mf',p+'c'],[p+'a']),
            helper.make_node('Cos',[p+'a'],[p+'cos']),helper.make_node('Sin',[p+'a'],[p+'sin']),helper.make_node('Neg',[p+'sin'],[p+'nsin']),
            helper.make_node('Concat',[p+'cos',p+'nsin'],[p+'cs'],axis=0),helper.make_node('Mul',[p+'cs',p+'w'],[p+'b0']),helper.make_node('Mul',[p+'b0',p+'row'],[p+'b']),
            helper.make_node('Unsqueeze',[p+'b',p+'ax'],[name])]
for init in list(g.graph.initializer):
    w=numpy_helper.to_array(init);name=init.name
    if w.dtype!=np.float32:continue
    hit=[(n,inv) for n in (600,150) for inv in (False,True) if w.shape==(n+2,1,n) and np.abs(w-basis(n,inv)).max()<1e-4*np.abs(w).max()]
    if hit:
        g.graph.initializer.remove(init);new_nodes+=basis_nodes(name,*hit[0]);nb+=1
    elif w.ndim>=2 and w.size>=1024:
        sc=np.abs(w).reshape(w.shape[0],-1).max(1)/127;sc[sc==0]=1
        q=np.clip(np.round(w/sc.reshape((-1,)+(1,)*(w.ndim-1))),-127,127).astype(np.int8);g.graph.initializer.remove(init)
        g.graph.initializer.extend([numpy_helper.from_array(q,name+'_q'),numpy_helper.from_array(sc.astype(np.float16),name+'_s16'),numpy_helper.from_array(np.zeros(len(sc),np.int8),name+'_z')])
        new_nodes += [helper.make_node('Cast',[name+'_s16'],[name+'_s'],to=TensorProto.FLOAT),helper.make_node('DequantizeLinear',[name+'_q',name+'_s',name+'_z'],[name],axis=0)];nq+=1
    elif w.size>=64 and np.abs(w).max()<6e4:
        g.graph.initializer.remove(init);g.graph.initializer.append(numpy_helper.from_array(w.astype(np.float16),name+'_16'))
        new_nodes.append(helper.make_node('Cast',[name+'_16'],[name],to=TensorProto.FLOAT));nh+=1
for n_ in reversed(new_nodes):g.graph.node.insert(0,n_)
onnx.checker.check_model(g);onnx.save(g,out)
print({'out':out,'int8_tensors':nq,'fp16_tensors':nh,'generated_dft_bases':nb,'mb':os.path.getsize(out)/1e6})
