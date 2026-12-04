"""Same-GGUF Qwen3a audio graph: independent eager and explicit ONNX forms.

No transformers checkpoint is used. FP16 GGUF values are represented exactly
in FP32; activation rounding in GGML CPU kernels is not emulated.
"""
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engines/llama.cpp/gguf-py'))
from gguf import GGUFReader, GGMLQuantizationType


def expected_shapes():
    shapes = {'a.position_embd.weight': (1500,1024), 'a.conv_out.weight': (1024,7680)}
    for i,channels in ((1,1),(2,480),(3,480)):
        shapes[f'a.conv2d.{i}.weight'] = (480,channels,3,3)
        shapes[f'a.conv2d.{i}.bias'] = (480,1,1)
    for i in range(24):
        prefix = f'a.blk.{i}.'
        for name,outsize,insize in [('attn_q',1024,1024),('attn_k',1024,1024),
                ('attn_v',1024,1024),('attn_out',1024,1024),
                ('ffn_up',4096,1024),('ffn_down',1024,4096)]:
            shapes[prefix+name+'.weight'] = (outsize,insize)
            shapes[prefix+name+'.bias'] = (outsize,)
        for norm in ('ln1','ln2'):
            shapes[prefix+norm+'.weight'] = (1024,)
            shapes[prefix+norm+'.bias'] = (1024,)
    for prefix,outsize,insize in [('mm.a.mlp.1',1024,1024),('mm.a.mlp.2',2048,1024)]:
        shapes[prefix+'.weight'] = (outsize,insize)
        shapes[prefix+'.bias'] = (outsize,)
    shapes.update({'a.post_ln.weight': (1024,), 'a.post_ln.bias': (1024,)})
    return shapes


def read_weights(path):
    reader = GGUFReader(path)
    required = {'general.architecture': 'clip', 'clip.audio.projector_type': 'qwen3a',
                'clip.audio.block_count': 24, 'clip.audio.embedding_length': 1024,
                'clip.audio.attention.head_count': 16, 'clip.audio.num_mel_bins': 128,
                'clip.audio.projection_dim': 2048, 'clip.audio.feed_forward_length': 4096}
    for key,value in required.items():
        if reader.fields[key].contents() != value: raise ValueError(f'Unsupported metadata: {key}')
    epsilon = float(reader.fields['clip.audio.attention.layer_norm_epsilon'].contents())
    if not np.isclose(epsilon,1e-5,rtol=1e-6): raise ValueError('Unexpected layer norm epsilon')
    tensors = {t.name:t for t in reader.tensors}
    shapes = expected_shapes()
    if set(tensors) != set(shapes): raise ValueError('Unexpected/missing GGUF tensors')
    for name,shape in shapes.items():
        t=tensors[name]
        if tuple(t.data.shape) != shape: raise ValueError(f'Unexpected shape: {name}')
        if t.tensor_type not in (GGMLQuantizationType.F16,GGMLQuantizationType.F32):
            raise ValueError(f'Unsupported quantized tensor: {name}')
        if not np.isfinite(t.data).all(): raise ValueError(f'Nonfinite weights: {name}')
    return reader,tensors,epsilon


def tensor_array(t):
    data = np.array(t.data, dtype='<f4', copy=True)
    return data.reshape(-1) if '.conv2d.' in t.name and t.name.endswith('.bias') else data


def load_eager(path):
    import torch
    import torch.nn.functional as F
    reader,tensors,epsilon=read_weights(path)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights={name:torch.from_numpy(tensor_array(t)) for name,t in tensors.items()}

        def forward(self,mel):
            w=self.weights
            def linear(x,p): return F.linear(x,w[p+'.weight'],w.get(p+'.bias'))
            def norm(x,p): return F.layer_norm(x,(1024,),w[p+'.weight'],w[p+'.bias'],epsilon)
            x=mel.reshape(1,128,-1,100).permute(0,2,1,3).reshape(-1,1,128,100)
            for i in (1,2,3):
                p=f'a.conv2d.{i}'
                x=F.gelu(F.conv2d(x,w[p+'.weight'],w[p+'.bias'],stride=2,padding=1),approximate='none')
            x=x.permute(0,3,1,2).contiguous().reshape(-1,13,7680)
            x=linear(x,'a.conv_out')+w['a.position_embd.weight'][:13].unsqueeze(0)
            x=x.reshape(-1,1024)
            for i in range(24):
                p=f'a.blk.{i}.'
                z=norm(x,p+'ln1')
                q,k,v=[linear(z,p+'attn_'+name).reshape(-1,16,64).permute(1,0,2) for name in ('q','k','v')]
                scores=torch.matmul(q,k.transpose(-2,-1))*0.125
                z=torch.matmul(torch.softmax(scores,dim=-1),v).permute(1,0,2).reshape(-1,1024)
                x=x+linear(z,p+'attn_out')
                z=linear(F.gelu(linear(norm(x,p+'ln2'),p+'ffn_up'),approximate='none'),p+'ffn_down')
                x=x+z
            x=norm(x,'a.post_ln')
            return linear(F.gelu(linear(x,'mm.a.mlp.1'),approximate='none'),'mm.a.mlp.2')

    model=Encoder().eval().requires_grad_(False)
    return model


def export_graphs(model_path,directory):
    """Stream FP32 external weights; never create a multi-GB protobuf payload.

    Both graphs share one external weight file. The static graph is the NPU
    compile candidate; the dynamic graph tests CPU window padding semantics.
    """
    import collections
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as TP
    reader,tensors,epsilon=read_weights(model_path)
    nodes=[]
    initializers=[]
    audit=[]
    weight_path=directory/'weights.f32'
    with weight_path.open('xb') as stream:
        for name,t in tensors.items():
            data=tensor_array(t)
            raw=data.tobytes()
            offset=stream.tell()
            stream.write(raw)
            proto=TP(name=name,data_type=TP.FLOAT,dims=list(data.shape),data_location=TP.EXTERNAL)
            for key,value in [('location',weight_path.name),('offset',str(offset)),('length',str(len(raw)))]:
                entry=proto.external_data.add(); entry.key=key; entry.value=value
            initializers.append(proto)
            audit.append({'name':name,'gguf_shape':list(map(int,t.shape)),
                'numpy_shape':list(t.data.shape),'onnx_shape':list(data.shape),
                'gguf_dtype':t.tensor_type.name,'onnx_dtype':'FLOAT',
                'source_bytes_sha256':hashlib.sha256(t.data.tobytes()).hexdigest(),
                'fp32_bytes_sha256':hashlib.sha256(raw).hexdigest(),
                'external_offset':offset,'external_bytes':len(raw),
                'exact_value_conversion':bool(np.array_equal(data.reshape(t.data.shape).astype(t.data.dtype),t.data))})
    def const(name,value,dtype=None):
        initializers.append(nh.from_array(np.asarray(value,dtype=dtype),name)); return name
    def op(kind,*inputs,**attrs):
        out=f'v{len(nodes)}'
        nodes.append(h.make_node(kind,list(inputs),[out],name=out,**attrs)); return out
    def reshape(x,shape): return op('Reshape',x,const(f'shape{len(nodes)}',shape,np.int64))
    def transpose(x,perm): return op('Transpose',x,perm=perm)
    def linear(x,p):
        inputs=[x,p+'.weight']
        if p+'.bias' in tensors: inputs.append(p+'.bias')
        return op('Gemm',*inputs,transB=1)
    def norm(x,p): return op('LayerNormalization',x,p+'.weight',p+'.bias',axis=-1,epsilon=epsilon)
    half=const('half',0.5,np.float32); one=const('one',1.0,np.float32)
    sqrt2=const('sqrt2',np.sqrt(2),np.float32); scale=const('attention_scale',0.125,np.float32)
    def gelu(x): return op('Mul',op('Mul',x,half),op('Add',op('Erf',op('Div',x,sqrt2)),one))
    x=reshape('mel',[1,128,-1,100])
    x=reshape(transpose(x,[0,2,1,3]),[-1,1,128,100])
    for i in (1,2,3):
        p=f'a.conv2d.{i}'
        x=gelu(op('Conv',x,p+'.weight',p+'.bias',strides=[2,2],pads=[1,1,1,1]))
    x=reshape(transpose(x,[0,3,1,2]),[-1,7680])
    x=reshape(linear(x,'a.conv_out'),[-1,13,1024])
    pos=op('Slice','a.position_embd.weight',const('pos_start',[0],np.int64),
           const('pos_end',[13],np.int64),const('pos_axis',[0],np.int64))
    x=reshape(op('Add',x,pos),[-1,1024])
    for i in range(24):
        p=f'a.blk.{i}.'
        z=norm(x,p+'ln1')
        q,k,v=[transpose(reshape(linear(z,p+'attn_'+name),[-1,16,64]),[1,0,2]) for name in ('q','k','v')]
        scores=op('Mul',op('MatMul',q,transpose(k,[0,2,1])),scale)
        z=op('MatMul',op('Softmax',scores,axis=-1),v)
        z=reshape(transpose(z,[1,0,2]),[-1,1024])
        x=op('Add',x,linear(z,p+'attn_out'))
        z=linear(gelu(linear(norm(x,p+'ln2'),p+'ffn_up')),p+'ffn_down')
        x=op('Add',x,z)
    x=linear(gelu(linear(norm(x,'a.post_ln'),'mm.a.mlp.1')),'mm.a.mlp.2')
    nodes.append(h.make_node('Identity',[x],['audio_embeddings']))
    graphs=[]
    for name,frames,tokens in [('encoder_800.onnx',800,104),('encoder_dynamic.onnx','frames','tokens')]:
        graph=h.make_graph(nodes,'same_sft_qwen3a_encoder',
            [h.make_tensor_value_info('mel',TP.FLOAT,[1,128,frames])],
            [h.make_tensor_value_info('audio_embeddings',TP.FLOAT,[tokens,2048])],initializers)
        model=h.make_model(graph,producer_name='asr-fa-thesis M2 explicit same-GGUF graph',opset_imports=[h.make_opsetid('',17)])
        model.ir_version=9
        h.set_model_props(model,{'source':'same SFT GGUF as M1','precision':'FP32 ops; exact values from GGUF F16/F32',
            'window_contract':'1..800 effective frames; pad each window to multiple100; retain all padded output tokens; no attention mask'})
        path=directory/name
        onnx.save_model(model,path)
        onnx.checker.check_model(str(path),full_check=True)
        graphs.append({'file':name,'input_shape':[1,128,frames],'output_shape':[tokens,2048],
                       'nodes':len(nodes),'operators':dict(collections.Counter(n.op_type for n in nodes)),
                       'opset':17,'ir_version':9,'checker':'passed full_check'})
    return {'weight_tensors':len(audit),'mapping':audit,'graphs':graphs,'external_weights':weight_path.name,
            'precision':'FP32 arithmetic, no emulation of GGML kernel activation rounding'}


def split_windows(mel):
    """Match mtmd-audio.cpp: 800-frame windows, zero pad each to next100.

    All 13 tokens per padded100 block are retained; no new tail mask/crop.
    Input is synthetic normalized Mel, not WAV/preprocessing coverage.
    """
    if mel.ndim!=3 or mel.shape[:2]!=(1,128) or not 1<=mel.shape[2]<=1600:
        raise ValueError('Expected synthetic Mel [1,128,1..1600]')
    windows=[]
    for offset in range(0,mel.shape[2],800):
        source=mel[:,:,offset:offset+800]
        padded=(source.shape[2]+99)//100*100
        windows.append(np.pad(source,((0,0),(0,0),(0,padded-source.shape[2]))).astype('<f4'))
    return windows
