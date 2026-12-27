"""Make an int8 Paradee ONNX duration-robust by storing the final duration BiLSTM and duration-projection
weights in fp16 instead of int8. The tensors are found semantically from the fp32 export graph
(/lstm/LSTM feeding /duration_proj/linear_layer/MatMul), not hard-coded ONNX initializer numbers.
usage: preserve_duration_fp16.py FP32_ONNX INT8_ONNX OUT_ONNX
"""
import argparse, onnx, numpy as np
from onnx import numpy_helper, helper, TensorProto
ap=argparse.ArgumentParser();ap.add_argument("fp32");ap.add_argument("int8");ap.add_argument("out");ap.add_argument("--extra",default="",help="comma-separated additional fp32 initializer names to preserve as fp16");A=ap.parse_args()
fp_path,q_path,out_path=A.fp32,A.int8,A.out
fp=onnx.load(fp_path); q=onnx.load(q_path)
fp_init={x.name:x for x in fp.graph.initializer}
# In the export graph the duration predictor's BiLSTM is /lstm/LSTM; /duration_proj consumes its transposed output.
lstm_nodes=[n for n in fp.graph.node if n.op_type=='LSTM' and n.name.rstrip('/').endswith('/lstm') or n.op_type=='LSTM' and n.name=='/lstm/LSTM']
if len(lstm_nodes)!=1: raise SystemExit(f'expected one /lstm/LSTM node, got {[n.name for n in lstm_nodes]}')
lstm=lstm_nodes[0]
mm=[n for n in fp.graph.node if n.op_type=='MatMul' and 'duration_proj' in n.name]
if len(mm)!=1: raise SystemExit(f'expected one duration_proj MatMul, got {[n.name for n in mm]}')
weight_candidates=[x for x in mm[0].input if x in fp_init]
if len(weight_candidates)!=1: raise SystemExit(f'duration MatMul weight inputs not found: {mm[0].input}')
names=set(lstm.input[1:4])|set(weight_candidates)|{x for x in A.extra.split(",") if x}
missing=[x for x in names if x not in fp_init]
if missing: raise SystemExit(f'missing fp32 initializers: {missing}')
# Replace each DequantizeLinear chain outputting the original name with an fp16 initializer plus Cast.
remove_nodes=[]
for i,n in enumerate(q.graph.node):
    if len(n.output)==1 and n.output[0] in names and n.op_type=='DequantizeLinear': remove_nodes.append(i)
    elif len(n.output)==1 and n.output[0].endswith('_s') and n.output[0][:-2] in names and n.op_type=='Cast': remove_nodes.append(i)
if len(remove_nodes)!=2*len(names):
    raise SystemExit(f'expected int8 dequant chains for {sorted(names)}, removing {len(remove_nodes)} nodes')
for i in reversed(remove_nodes): del q.graph.node[i]
remove_init=set()
for n in names: remove_init.update([n+'_q',n+'_s16',n+'_z'])
keep=[x for x in q.graph.initializer if x.name not in remove_init and x.name not in names and x.name not in {n+'_16' for n in names}]
q.graph.ClearField('initializer'); q.graph.initializer.extend(keep)
cast_nodes=[]
for n in sorted(names):
    arr=numpy_helper.to_array(fp_init[n]).astype(np.float16)
    q.graph.initializer.append(numpy_helper.from_array(arr,n+'_16'))
    cast_nodes.append(helper.make_node('Cast',[n+'_16'],[n],to=TensorProto.FLOAT,name='/duration_fp16/'+n.replace(':','_').replace('/','_')+'/Cast'))
for n in reversed(cast_nodes): q.graph.node.insert(0,n)
onnx.checker.check_model(q); onnx.save(q,out_path)
print({'out':out_path,'fp16_duration_tensors':sorted(names),'count':len(names)})
