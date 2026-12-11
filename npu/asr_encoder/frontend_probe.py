"""Fixed-shape frontend experiments derived from the saved M2 prefix."""
import copy
import json
from pathlib import Path

from project_config import ROOT
from run_encoder_real_profile import sha


def load_frontend(source, directory):
    import numpy as np
    import onnx
    from onnx import helper, TensorProto

    base = ROOT/'results/encoder-npu/run-20261204T085420Z-5469816d/frontend-no-position'
    contract = json.loads((base/'diagnostic.json').read_text())
    assert sha(base/'model.onnx') == contract['model_sha256']
    model = onnx.load(base/'model.onnx')
    source = source.removesuffix('-ctile')
    if source == 'front800':
        return model, contract
    if source == 'front800-timefold':
        from onnx import numpy_helper
        revised = copy.deepcopy(model)
        old = list(model.graph.node)
        del revised.graph.node[:]
        def constant(name,array):
            revised.graph.initializer.append(numpy_helper.from_array(np.asarray(array),name))
            return name
        def slice_width(name,value,start,stop):
            inputs=[value,constant(name+'_start',np.array([start],np.int64)),
                    constant(name+'_end',np.array([stop],np.int64)),
                    constant(name+'_axis',np.array([3],np.int64))]
            revised.graph.node.append(helper.make_node('Slice',inputs,[name],name=name))
            return name
        shape=constant('timefold_input_shape',np.array([1,1,128,800],np.int64))
        revised.graph.node.append(helper.make_node('Reshape',['mel',shape],['timefold_input'],name='timefold_input'))
        current='timefold_input'
        for layer,(channels,height,width) in enumerate([(1,128,100),(480,64,50),(480,32,25)]):
            gap=2 if width%2==0 else 1
            zero=constant(f'gap{layer}',np.zeros((1,channels,height,gap),np.float32))
            pieces=[]
            for block in range(8):
                pieces.extend([slice_width(f'pad{layer}_block{block}',current,block*width,(block+1)*width),zero])
            padded=f'padded{layer}'
            revised.graph.node.append(helper.make_node('Concat',pieces,[padded],name=padded,axis=3))
            layer_nodes=copy.deepcopy(old[3+6*layer:9+6*layer])
            assert layer_nodes[0].op_type=='Conv'
            layer_nodes[0].input[0]=padded
            revised.graph.node.extend(layer_nodes)
            current=layer_nodes[-1].output[0]
            out_width=(width+1)//2
            span=(width+gap)//2
            if span!=out_width:
                pieces=[slice_width(f'crop{layer}_block{block}',current,block*span,block*span+out_width)
                        for block in range(8)]
                cropped=f'cropped{layer}'
                revised.graph.node.append(helper.make_node('Concat',pieces,[cropped],name=cropped,axis=3))
                current=cropped
        shape=constant('timefold_cf_shape',np.array([1,7680,104],np.int64))
        revised.graph.node.extend([
            helper.make_node('Reshape',[current,shape],['timefold_cf'],name='timefold_cf'),
            helper.make_node('Transpose',['timefold_cf'],['timefold_tokens'],name='timefold_tokens',perm=[0,2,1]),
            helper.make_node('Reshape',['timefold_tokens',constant('timefold_flat_shape',np.array([104,7680],np.int64))],
                             ['v22'],name='timefold_flat'),copy.deepcopy(old[23])])
        used={name for n in revised.graph.node for name in n.input}
        kept=[p for p in revised.graph.initializer if p.name in used]
        del revised.graph.initializer[:];revised.graph.initializer.extend(kept)
        return revised,contract
    if source == 'front800-flat3':
        from onnx import numpy_helper
        revised = copy.deepcopy(model)
        old = list(revised.graph.node)
        assert old[21].op_type=='Transpose' and old[22].op_type=='Reshape'
        shapes = {'merge_cf_shape':[8,7680,13],'flatten_shape':[104,7680]}
        for name,shape in shapes.items():
            revised.graph.initializer.append(numpy_helper.from_array(np.array(shape,np.int64),name))
        replacement = [
            helper.make_node('Reshape',['v20','merge_cf_shape'],['merge_cf'],name='merge_cf'),
            helper.make_node('Transpose',['merge_cf'],['time_major'],name='time_major',perm=[0,2,1]),
            helper.make_node('Reshape',['time_major','flatten_shape'],['v22'],name='flat_tokens')]
        del revised.graph.node[:]
        revised.graph.node.extend([*old[:21],*replacement,*old[23:]])
        return revised,contract
    if source == 'front800-unrolled':
        revised = copy.deepcopy(model)
        del revised.graph.node[:]
        outputs = {name for n in model.graph.node for name in n.output}
        branches = []
        from onnx import numpy_helper
        for block in range(8):
            prefix = f'chunk{block}_'
            sliced = prefix+'mel'
            inputs = [model.graph.input[0].name]
            for label,value in [('start',block*100),('end',(block+1)*100),('axis',2)]:
                key = prefix+label
                revised.graph.initializer.append(numpy_helper.from_array(np.array([value],np.int64),key))
                inputs.append(key)
            revised.graph.node.append(helper.make_node('Slice',inputs,[sliced],name=sliced))
            for old_node in model.graph.node:
                copied = copy.deepcopy(old_node)
                for i,name in enumerate(copied.input):
                    copied.input[i] = sliced if name=='mel' else prefix+name if name in outputs else name
                for i,name in enumerate(copied.output):
                    copied.output[i] = prefix+name
                copied.name = prefix+old_node.name
                revised.graph.node.append(copied)
            branches.append(prefix+model.graph.output[0].name)
        revised.graph.node.append(helper.make_node('Concat',branches,[model.graph.output[0].name],
                                                   name='join_chunks',axis=0))
        return revised,contract
    if source not in ('front100','front100-conv1','front100-convs','front100-pos'):
        raise ValueError(source)
    revised = copy.deepcopy(model)
    revised.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 100
    revised.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 13
    output_shape = [13,1024]
    if source == 'front100-pos':
        from onnx import numpy_helper
        position_path = ROOT/'results/encoder-npu/run-20261204T084617Z-98a53bcd/position-flat/model.onnx'
        position_model = onnx.load(position_path)
        position = numpy_helper.to_array(position_model.graph.initializer[0])[:13].copy()
        revised.graph.initializer.append(numpy_helper.from_array(position,'position100'))
        revised.graph.node.append(helper.make_node('Add',['v23','position100'],['positioned'],name='positioned'))
        revised.graph.output[0].name = 'positioned'
    if source in ('front100-conv1','front100-convs'):
        stop, output_name, output_shape = ((9,'v8',[1,480,64,50]) if source.endswith('conv1')
                                          else (21,'v20',[1,480,16,13]))
        del revised.graph.node[stop:]
        del revised.graph.output[:]
        revised.graph.output.append(helper.make_tensor_value_info(output_name,TensorProto.FLOAT,output_shape))
        used = {name for node in revised.graph.node for name in node.input}
        kept = [t for t in revised.graph.initializer if t.name in used]
        del revised.graph.initializer[:]
        revised.graph.initializer.extend(kept)
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = 2,1
        reference_session = ort.InferenceSession(revised.SerializeToString(),options,providers=['CPUExecutionProvider'])
    cases = []
    for old in contract['cases']:
        for key in ('input','expected'):
            assert sha(Path(old[key])) == old[key+'_sha256']
        x = np.fromfile(old['input'], dtype='<f4').reshape(1,128,800)[:,:,:100]
        expected = (reference_session.run(None,{revised.graph.input[0].name:np.ascontiguousarray(x)})[0]
                    if source in ('front100-conv1','front100-convs') else
                    np.fromfile(old['expected'], dtype='<f4').reshape(104,1024)[:13])
        if source == 'front100-pos':
            expected = np.fromfile(ROOT/f'results/encoder-npu/run-20261204T084617Z-98a53bcd/{old["name"]}.v27.cpu.f32',
                                   dtype='<f4').reshape(104,1024)[:13]
        case = {'name':old['name']}
        for key, array in [('input',x),('expected',expected)]:
            path = directory/(old['name']+'.source-'+key+'.f32')
            np.ascontiguousarray(array,dtype='<f4').tofile(path)
            case[key],case[key+'_sha256'] = str(path),sha(path)
        cases.append(case)
    scope = {
        'front100':'Three Conv/GELU layers and conv_out on one 100-frame block',
        'front100-conv1':'First Conv/GELU on one 100-frame block',
        'front100-convs':'Three Conv/GELU layers on one 100-frame block',
        'front100-pos':'Three Conv/GELU layers, conv_out and position Add on one 100-frame block',
    }[source]
    return revised, dict(contract,cases=cases,input_shape=[1,128,100],output_shape=output_shape,scope=scope)


def tile_convolutions(model, out_tile=120, in_tile=64, share_weights=False):
    import numpy as np
    from onnx import helper as h, numpy_helper as nh

    revised = copy.deepcopy(model)
    graph = revised.graph
    parameters = {v.name:v for v in graph.initializer}
    old_nodes = list(graph.node)
    nodes = []
    removed = set()
    added = set()

    def constant(name, array):
        if name not in added:
            graph.initializer.append(nh.from_array(np.ascontiguousarray(array),name))
            added.add(name)
        return name

    cursor = 0
    while cursor < len(old_nodes):
        conv = old_nodes[cursor]
        if conv.op_type != 'Conv':
            nodes.append(conv)
            cursor += 1
            continue
        activation = old_nodes[cursor+1:cursor+6]
        assert [n.op_type for n in activation] == ['Mul','Div','Erf','Add','Mul']
        x, weight, bias = conv.input
        weights, biases = nh.to_array(parameters[weight]), nh.to_array(parameters[bias])
        attrs = {a.name:h.get_attribute_value(a) for a in conv.attribute}
        output = activation[-1].output[0]
        inputs = []
        for start in range(0,weights.shape[1],in_tile):
            stop = min(start+in_tile,weights.shape[1])
            part = x
            if start or stop != weights.shape[1]:
                part = output+f'_channels{start}'
                args = [x]
                for label, value in [('start',start),('end',stop),('axis',1)]:
                    args.append(constant(part+'_'+label,np.array([value],np.int64)))
                nodes.append(h.make_node('Slice',args,[part],name=part))
            inputs.append((part,start,stop))
        outputs = []
        for row in range(0,weights.shape[0],out_tile):
            prefix = output+f'_out{row}'
            products = []
            for part,start,stop in inputs:
                value = prefix+f'_in{start}'
                weight_name = weight+f'_n{row}_k{start}' if share_weights else value+'_w'
                args = [part,constant(weight_name,weights[row:row+out_tile,start:stop])]
                if start==0:
                    bias_name = bias+f'_n{row}' if share_weights else value+'_b'
                    args.append(constant(bias_name,biases[row:row+out_tile]))
                nodes.append(h.make_node('Conv',args,[value],name=value,**attrs))
                products.append(value)
            value = products[0]
            for i, partial in enumerate(products[1:]):
                combined = prefix+f'_sum{i}'
                nodes.append(h.make_node('Add',[value,partial],[combined],name=combined))
                value = combined
            rename = {conv.output[0]:value}
            for original in activation:
                copied = copy.deepcopy(original)
                for i,name in enumerate(copied.input):
                    copied.input[i] = rename.get(name,name)
                for i,name in enumerate(copied.output):
                    renamed = prefix+'_'+name
                    copied.output[i] = renamed
                    rename[name] = renamed
                copied.name = copied.output[0]
                nodes.append(copied)
            outputs.append(rename[output])
        nodes.append(h.make_node('Concat',outputs,[output],name=output+'_join',axis=1))
        removed.update([weight,bias])
        cursor += 6
    del graph.node[:]
    graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    kept = [p for p in graph.initializer if p.name not in removed-used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    return revised
