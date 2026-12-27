"""Restore selected fp32 initializers in an int8-quantized Paradee ONNX, for quantization-sensitivity experiments.
usage: make_hybrid_quant.py FP32_ONNX INT8_ONNX OUT_ONNX NAME [NAME...]
"""
import sys, onnx
fp_path,q_path,out_path,*names=sys.argv[1:]
names=set(names)
fp=onnx.load(fp_path); q=onnx.load(q_path)
fp_init={x.name:x for x in fp.graph.initializer}
missing=names-set(fp_init)
if missing: raise SystemExit(f'missing in fp32: {sorted(missing)}')
remove_nodes=[]
for i,n in enumerate(q.graph.node):
    if len(n.output)==1 and n.output[0] in names and n.op_type=='DequantizeLinear': remove_nodes.append(i)
    elif len(n.output)==1 and n.output[0].endswith('_s') and n.output[0][:-2] in names and n.op_type=='Cast': remove_nodes.append(i)
for i in reversed(remove_nodes): del q.graph.node[i]
remove_init=set()
for n in names:
    remove_init.update([n+'_q',n+'_s16',n+'_z'])
keep=[x for x in q.graph.initializer if x.name not in remove_init and x.name not in names]
q.graph.ClearField("initializer"); q.graph.initializer.extend(keep)
for n in sorted(names): q.graph.initializer.append(fp_init[n])
onnx.checker.check_model(q); onnx.save(q,out_path)
print({'out':out_path,'restored':len(names),'nodes_removed':len(remove_nodes)})
