"""Run inside a fresh opt_* directory on the NX, using the original project as control."""
import json
import subprocess
from pathlib import Path
from statistics import median

from pair import probe, evaluate
from multi_eval import make_pair, score_two

HERE = Path(__file__).resolve().parent
OLD = HERE.parent
SAMPLES = OLD/'videos'/'20190926_134054_1_1'
FAST = HERE/'nx_native'
F16 = HERE/'mixed_fp16.engine'
F32 = OLD/'models'/'mixed.engine'


def run(name, cmd, prefix, lines=1):
    log = HERE/(name+'.log')
    print('START', name, flush=True)
    with log.open('x') as file:
        p = subprocess.run(list(map(str,cmd)), stdout=file, stderr=subprocess.STDOUT)
    text = log.read_text(errors='replace')
    records = [s for s in text.splitlines() if s.startswith(prefix+' ')]
    if p.returncode or len(records) != lines:
        raise RuntimeError(name+' failed: '+text[-2000:])
    print(*records, sep='\n', flush=True)
    return [dict(kv.split('=',1) for kv in s.split()[1:]) for s in records]


def detect(name, binary, engine, source, single=True, tiles=False, mapped=False, stable=False, pipeline=False):
    output = HERE/(name+'.mp4')
    table = HERE/(name+'.csv')
    meta = probe(source)
    command = [binary, engine, source, '--expect', meta[0], '--save', output, '--csv', table,
               '--single' if single else '--multi']
    if tiles:
        command.append('--tiles')
    if mapped:
        command.append('--mapped')
    if stable:
        command.append('--stable')
    if pipeline:
        command.append('--tile-pipeline')
    record, = run(name, command, 'RESULT')
    if (int(record['frames']) != meta[0] or int(record['single']) != int(single)
            or int(record.get('stable',0)) != int(stable) or int(record.get('tile_pipeline',0)) != int(pipeline)
            or int(record.get('tiles',1)) != (2 if tiles else 1) or int(record.get('mapped',0)) != int(mapped)
            or probe(output) != meta or int(record['boxes']) != len(table.read_text().splitlines())-1):
        raise ValueError(name+': saved video or detection count mismatch')
    return record, table


def rate(before, after):
    a, b = map(median, (before, after))
    return dict(before=a, after=b, gain_pct=100*(b/a-1), runs=[before,after])


def single_bench(source, labels, tag):
    baseline, candidate = [], []
    references = {}
    for i in range(3):
        order = ['base','fast'] if i%2==0 else ['fast','base']
        for label in order:
            binary, engine = (OLD/'nx_native', F32) if label=='base' else (FAST,F16)
            r, table = detect(f'{tag}_{label}_{i}', binary, engine, source)
            if label in references:
                prev, csv_file = references[label]
                if table.read_bytes() != csv_file.read_bytes():
                    raise ValueError('Non-repeatable detections: '+tag+' '+label)
            else:
                references[label] = r, table
            (baseline if label=='base' else candidate).append(float(r['fps']))
    base, base_csv = references['base']
    fast, fast_csv = references['fast']
    for key in ('frames','source','input','video_fps','single'):
        if base[key]!=fast[key]:
            raise ValueError('Workload mismatch: '+key)
    result = rate(baseline,candidate)
    result.update(source=str(source),input=base['input'],frames=int(base['frames']),
                  above_207_864=result['after']>=207.864,improved_20pct=result['gain_pct']>=20)
    if labels and labels.is_file():
        result['metrics'] = {name:evaluate(labels,csv_file,int(base['frames']))
                             for name,(_,csv_file) in references.items()}
    print('SINGLE',tag,json.dumps(result),flush=True)
    return result


def codecs(source):
    records = run('jpeg',[FAST,'--codec',source,'jpeg'],'JPEG',6)
    result = {}
    for key in ('encode_fps','decode_fps'):
        runs = [[float(r[key]) for r in records if int(r['workers'])==n] for n in (1,3)]
        if any(len(v)!=3 for v in runs) or not all(r['identical']=='1' for r in records):
            raise ValueError('Incomplete JPEG validation')
        result[key] = rate(*runs)
    result['jpeg_both_10pct'] = all(result[k]['gain_pct']>=10 for k in ('encode_fps','decode_fps'))
    meta = probe(source)
    times = {'copy':[], 'wrap':[]}
    for i in range(3):
        for mode in (('copy','wrap') if i%2==0 else ('wrap','copy')):
            name = f'video_{mode}_{i}'
            out = HERE/(name+'.mp4')
            r, = run(name,[FAST,'--codec',source,mode,out,meta[0]],'VIDEO')
            if probe(out)!=meta:
                raise ValueError('Codec output mismatch: '+name)
            times[mode].append(float(r['fps']))
    result['video'] = rate(times['copy'],times['wrap'])
    print('CODECS',json.dumps(result),flush=True)
    return result


def main():
    ir = SAMPLES/'infrared_h264.mp4'
    rgb = SAMPLES/'visible_h264.mp4'
    labels = SAMPLES/'infrared.json'
    results = {'codecs':codecs(rgb)}
    for name,source in [('infrared',ir),('visible',rgb)]:
        results[name] = single_bench(source,SAMPLES/(name+'.json'),name)
    if labels.exists():
        pair = HERE/'two_inputs.mp4'
        truth = make_pair(ir,labels,pair)
        r, table = detect('two_drones',FAST,F16,pair,False)
        scores = score_two(truth,table)
        scores.update(fps=float(r['fps']),peak_tracks=int(r['peak_tracks']),multi_frames=int(r['multi_frames']))
        results['multi'] = scores
        print('MULTI',json.dumps(scores),flush=True)
    else:
        results['multi'] = {'error':'Missing infrared.json: cannot validate synthetic targets'}
    with (HERE/'benchmark.json').open('x') as out:
        json.dump(results,out,indent=2)
    if results['multi'].get('longest_both',0)<2:
        raise ValueError('No consecutive frames with two distinct matched targets')
    print('NX_BENCH_FINISHED',flush=True)


if __name__=='__main__':
    main()
