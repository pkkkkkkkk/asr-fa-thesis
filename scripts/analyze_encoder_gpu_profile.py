#!/usr/bin/env python3
"""Independent saved-array and segmented-wall analysis; never runs a model."""
import json
from pathlib import Path
import statistics
import re
import sys
from urllib.request import urlopen
import numpy as np
from run_encoder_reference import write,sha


def summary(values):
    return {'n':len(values),'mean_ms':statistics.mean(values),'median_ms':statistics.median(values),
            'min_ms':min(values),'max_ms':max(values),'p95_ms':float(np.percentile(values,95))}


def difference(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    delta=a.astype(np.float64)-b.astype(np.float64)
    return {'max_abs':float(np.max(np.abs(delta))),'mean_abs':float(np.mean(np.abs(delta))),
            'relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(b.astype(np.float64)),1e-30))}


def analyze(directory,output_directory=None,attribute_directory=None):
    output_directory=output_directory or directory
    policy=json.loads((directory/'policy.json').read_text())
    result={'status':'passed','scope':'synthetic independent GPU audio tower; no NPU or end-to-end claim',
            'full_calls':{},'segments':{},'transfers':{},'comparisons':[],'placement':{},
            'source_directory':str(directory),'cpu_reference_all_passed':True,'instrumentation_all_passed':True}
    natives={}
    for job in policy['jobs']:
        tag=job['mode']+'-'+str(job['frames'])
        native=json.loads((directory/tag/'native.json').read_text()); natives[tag]=native
        request=json.loads((directory/(tag+'-request.json')).read_text())
        result['full_calls'][tag]={}; result['placement'][tag]=native['placement_after']
        for case in native['cases']:
            name=case['name']; shape=case['output_shape']
            output=np.fromfile(directory/tag/(name+'.output.f32'),dtype='<f4').reshape(shape)
            cpu_path=next(x['reference'] for x in request['cases'] if x['name']==name)
            cpu=np.fromfile(cpu_path,dtype='<f4').reshape(shape)
            vs_cpu=difference(output,cpu)
            cpu_passed=all(v<=policy['vs_native_cpu'][k] for k,v in vs_cpu.items())
            result['cpu_reference_all_passed'] &= cpu_passed
            baseline=np.fromfile(directory/('plain-'+str(job['frames']))/(name+'.output.f32'),dtype='<f4').reshape(shape)
            vs_plain=difference(output,baseline)
            instrumentation_passed=all(v<=policy['instrumented_vs_plain_gpu'][k] for k,v in vs_plain.items())
            result['instrumentation_all_passed'] &= instrumentation_passed
            result['comparisons'].append({'tag':tag,'input':name,'vs_cpu':vs_cpu,'cpu_gate_passed':cpu_passed,
                'vs_plain':vs_plain,'instrumentation_gate_passed':instrumentation_passed,'output_sha256':sha(directory/tag/(name+'.output.f32'))})
            result['full_calls'][tag][name]=summary([row['wall_ms'] for row in case['runs']])
            if job['mode'] in ('coarse','detail'):
                stages={}
                for row in case['runs']:
                    previous=0
                    for event in row['checkpoints']:
                        elapsed=event['since_call_start_ms']-previous; assert elapsed>=0
                        stages.setdefault(event['name'],[]).append(elapsed); previous=event['since_call_start_ms']
                    stages.setdefault('final_readback_and_tail',[]).append(row['wall_ms']-previous)
                    assert abs(sum(event['since_call_start_ms']-(row['checkpoints'][i-1]['since_call_start_ms'] if i else 0)
                        for i,event in enumerate(row['checkpoints']))+row['wall_ms']-previous-row['wall_ms'])<1e-6
                result['segments'][tag+':'+name]={key:summary(values) for key,values in stages.items()}
            if job['mode']=='transfer':
                entries={}
                for row in case['runs']:
                    for transfer in row['transfers']:
                        e=entries.setdefault(transfer['name'],{'bytes':transfer['bytes'],'tensor':transfer['tensor'],'get':[],'set':[]})
                        e['get']+=transfer['get_ms']; e['set']+=transfer['set_ms']
                result['transfers'][tag+':'+name]={key:{'bytes':e['bytes'],'tensor':e['tensor'],
                    'get':summary(e['get']),'set':summary(e['set'])} for key,e in entries.items()}
    result['inventory_800']=natives['detail-800']['graph_node_inventory']
    result['instrumentation_overhead']={}
    for tag, cases in result['full_calls'].items():
        frame=tag.split('-')[-1]
        for name,values in cases.items():
            base=result['full_calls']['plain-'+frame][name]['mean_ms']
            result['instrumentation_overhead'][tag+':'+name]={'extra_mean_ms':values['mean_ms']-base,
                'ratio_to_plain':values['mean_ms']/base}
    # Device timestamps are intrusive: logger adds barriers and waits. Keep this
    # separate from the plain-call wall and checkpoint profiles.
    records=[]; current=None
    for line in (directory/'perf-800.log').read_text().splitlines():
        match=re.search(r'PROFILE_CALL case=(\S+) iteration=(\d+) measured=(\d+)',line)
        if match:
            current={'input':match[1],'iteration':int(match[2]),'measured':bool(int(match[3])),'ops':[]}
            records.append(current); continue
        match=re.match(r'(.+): (\d+) x ([\d.eE+-]+) us = ([\d.eE+-]+) us',line)
        if match and current is not None:
            current['ops'].append({'name':match[1],'count':int(match[2]),'total_us':float(match[4])})
    result['vulkan_timestamp_records']=[r for r in records if r['measured']]
    if attribute_directory is not None:
        request=json.loads((attribute_directory/'no-flash-request.json').read_text())
        native=json.loads((attribute_directory/'plain-no-flash-800/native.json').read_text())
        attribution=[]
        for case in native['cases']:
            shape=case['output_shape']; name=case['name']
            values=np.fromfile(attribute_directory/'plain-no-flash-800'/(name+'.output.f32'),dtype='<f4').reshape(shape)
            cpu_path=next(c['reference'] for c in request['cases'] if c['name']==name)
            cpu=np.fromfile(cpu_path,dtype='<f4').reshape(shape)
            comparison=difference(values,cpu)
            attribution.append({'input':name,'vs_cpu':comparison,
                'cpu_gate_passed':all(v<=policy['vs_native_cpu'][k] for k,v in comparison.items()),
                'call':summary([r['wall_ms'] for r in case['runs']]),'output_sha256':sha(attribute_directory/'plain-no-flash-800'/(name+'.output.f32'))})
        result['flash_attribution']={'directory':str(attribute_directory),'mode':'disabled','cases':attribution,
                                    'all_cpu_gates_passed':all(c['cpu_gate_passed'] for c in attribution)}
    result['health']={}
    for port in (8088,8765):
        with urlopen(f'http://127.0.0.1:{port}/health',timeout=5) as response: result['health'][str(port)]=json.loads(response.read())
        assert result['health'][str(port)]['status']=='ok'
    assert result['health']['8765']['fa_ready']
    result['status']=('completed_with_numeric_gate_failures' if not (result['cpu_reference_all_passed'] and result['instrumentation_all_passed']) else 'passed')
    result['numerical_acceptance']=bool(result['cpu_reference_all_passed'] and result['instrumentation_all_passed'])
    result['note']='Failed numerical gates remain failed; timing observations are not GPU correctness/quality acceptance.'
    write(output_directory/'analysis.json',result)
    print(json.dumps({'status':result['status'],'comparisons':len(result['comparisons']),
        'cpu_reference_all_passed':result['cpu_reference_all_passed'],'instrumentation_all_passed':result['instrumentation_all_passed'],
        'analysis':str(output_directory/'analysis.json')},indent=2))


if __name__=='__main__': analyze(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve() if len(sys.argv)>2 else None,
                                Path(sys.argv[3]).resolve() if len(sys.argv)>3 else None)
