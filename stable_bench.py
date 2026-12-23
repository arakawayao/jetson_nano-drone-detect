"""Run in a fresh child of the previous long benchmark. No model or source edits."""
import csv
import json
from statistics import median

import bench
from multi_eval import pair_truth, score_two
from pair import evaluate, iou, probe

HERE = bench.HERE
PARENT = HERE.parent
SAMPLES = HERE/'videos'/'20190926_134054_1_1'
CONTROL = PARENT/'mapped_zEwXeXVa'/'nx_native'


def single_events(labels, table):
    # The 5k clip loops five times: no cross-loop ID comparisons.
    gt = json.loads(labels.read_text())
    last = None
    changes, oversize, crane_hits = [], [], 0
    with table.open() as f:
        for row in csv.DictReader(f):
            i = int(row['frame'])
            if i >= 1000:
                break
            if not gt['exist'][i]:
                continue
            target = gt['gt_rect'][i]
            box = [float(row[k]) for k in ('x','y','width','height')]
            if 750 <= i < 760 and box[2]*box[3] > 6*target[2]*target[3]:
                oversize.append(i)
            if iou(target,box) < .5:
                continue
            crane_hits += int(750 <= i < 760)
            tid = int(row['track'])
            if last is not None and last != tid:
                changes.append(i)
            last = tid
    return dict(id_changes=len(changes), changed_at=changes, oversized_at=oversize,
                window_hits=crane_hits)


def measured(name, source, stable, *, multi=False, mapped=False, pipeline=False):
    r, table = bench.detect(name, bench.FAST if stable else CONTROL, bench.F16, source,
                            single=not multi, tiles=multi, mapped=mapped, stable=stable,
                            pipeline=pipeline)
    perf = {k:float(r[k]) for k in ('fps','read_submit_ms','read_submit_p95_ms','graph_ms')}
    perf.update({k:int(r.get(k,0)) for k in ('frames','duplicates','rejected_large','restored')})
    return table, perf


def quality_ok(before, after):
    return (after['fp'] <= before['fp'] and after['fn'] <= before['fn']
            and after['id_changes'] <= before['id_changes']
            and after.get('both_matched',0) >= before.get('both_matched',0)
            and after.get('window_hits',0) >= before.get('window_hits',0)
            and not after.get('oversized_at'))


def assert_same_tracks(reference, table, name):
    if table.read_bytes()!=reference:
        raise ValueError('Changed detection/track CSV in '+name)


def main():
    report = {'workspace':str(HERE), 'single':{}}
    for tag, source, labels in [
            ('visible',SAMPLES/'visible_h264.mp4',SAMPLES/'visible.json'),
            ('infrared',SAMPLES/'infrared_h264.mp4',SAMPLES/'infrared.json'),
            ('720p',PARENT/'visible_5k.mp4',PARENT/'visible_5k.json')]:
        runs = {}
        for mode in ('control','stable'):
            table, perf = measured(mode+'_'+tag, source, mode=='stable', mapped=tag=='720p')
            scores = evaluate(labels,table,perf['frames'])
            if perf['frames'] > 1000:
                scores.pop('idf1')
            scores.update(single_events(labels,table))
            runs[mode] = dict(**scores,**perf)
        runs['pass'] = quality_ok(runs['control'],runs['stable'])
        report['single'][tag] = runs
        print('SINGLE_QUALITY',tag,json.dumps(runs),flush=True)

    source = PARENT/'two_inputs.mp4'
    if probe(source) != [300,'20',1280,512]:
        raise ValueError('Wrong paired input')
    truth = pair_truth(json.loads((SAMPLES/'infrared.json').read_text()),640)
    original, perf = measured('control_tiles',source,False,multi=True)
    if original.read_bytes() != (PARENT/'tiles.csv').read_bytes():
        raise ValueError('Baseline differs from the reviewed tiles.csv')
    base = dict(**score_two(truth,original),**perf)
    report['multi'] = {'control':base}
    # Interleave modes to reduce order bias. Same source, model, tiling and MP4 I/O.
    modes = ['serial','pipe','pipe_mapped']
    timings = {mode:[] for mode in modes}
    reference = None
    for i in range(3):
        for mode in modes[i:]+modes[:i]:
            name = 'stable_tiles' if i==0 and mode=='serial' else f'{mode}_{i}'
            table, perf = measured(name,source,True,multi=True,
                                   pipeline=mode!='serial',mapped=mode=='pipe_mapped')
            if reference is None:
                reference = table.read_bytes()
                score = score_two(truth,table)
                report['multi']['stable'] = score
                report['multi']['pass'] = (quality_ok(base,score) and score['fp']<base['fp']
                                           and score['id_changes']<base['id_changes'])
                print('MULTI_QUALITY',json.dumps(report['multi']),flush=True)
            assert_same_tracks(reference,table,name)
            timings[mode].append(perf)
    rates = {}
    for name, runs in timings.items():
        rates[name] = dict(fps=median(r['fps'] for r in runs),
                           p95_ms=median(r['read_submit_p95_ms'] for r in runs),runs=runs)
    for name, v in rates.items():
        v['vs_serial_pct'] = 100*(v['fps']/rates['serial']['fps']-1)
    report['timings'] = rates
    report['identical_tile_csv'] = True
    report['quality_pass'] = report['multi']['pass'] and all(v['pass'] for v in report['single'].values())
    best = max(modes,key=lambda m:rates[m]['fps'])
    report['fastest_verified'] = best if report['quality_pass'] else None
    (HERE/'summary.json').write_text(json.dumps(report,indent=2))
    print('TILE_SPEED',json.dumps(rates),flush=True)
    print('QUALITY_PASS',report['quality_pass'],'FASTEST_VERIFIED',report['fastest_verified'],flush=True)
    print('STABLE_BENCH_FINISHED',flush=True)


if __name__=='__main__':
    main()
