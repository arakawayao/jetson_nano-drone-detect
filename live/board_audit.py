"""Check all timed runs and recompute throughputs from counts and elapsed times."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    n = sum(r['frames'] for r in rows)
    timed = n-sum(r['warm'] for r in rows)
    elapsed = sum(r['seconds'] for r in rows)
    steady = sum(r['steady_s'] for r in rows)
    return dict(frames=n,seconds=elapsed,fps=n/elapsed,steady_frames=timed,
                steady_seconds=steady,steady_fps=timed/steady,
                graph_ms=sum(r['frames']*r['graph_ms'] for r in rows)/n,
                tracking_ms=sum(r['frames']*r['tracking_ms'] for r in rows)/n)


def audit(root,baseline):
    data = json.loads((root/'results.json').read_text())
    log = (root/'nx.log').read_text(encoding='utf8',errors='replace')
    if 'BOARD_BENCH_COMPLETE' not in log or 'media.tar: OK' not in log or 'mixed_fp16.engine: OK' not in log:
        raise ValueError('Missing completion or checksum')
    sizes = {p.parent.name.split('-')[0]:json.loads(p.read_text())['expected']
             for p in baseline.glob('uav*-meta/run.json')}
    if len(sizes)!=8 or sum(sizes.values())!=1307:
        raise ValueError('Wrong comparison samples')
    expected = {}
    for mode,group,reps in [('h264',dict(sizes,visible=1000,dual=1000),3),
                            ('jpeg',sizes,1),('jpeg200',{'uav48':200,'dual':200},3)]:
        for name,n in group.items():
            for rep in range(1,reps+1):
                expected[mode,name,rep] = n
    groups = defaultdict(list)
    hashes = {}
    for row in data:
        mode,name,rep = row['mode'],row['name'],row['rep']
        n = expected.pop((mode,name,rep))
        if row['frames']!=n or abs(n/row['seconds']-row['fps'])>1e-6 or row['warm']!=min(100,n//5):
            raise ValueError('Invalid timings or count')
        groups[mode+'-'+name].append(row)
        if name in sizes and mode!='jpeg200':
            groups[mode+'-swarm'].append(row)
        if mode=='jpeg' or mode=='jpeg200':
            sample = name if mode=='jpeg' else 'fastdual' if name=='dual' else 'fast48'
            content = (baseline/(sample+'-meta')/'tracks.jsonl').read_bytes().replace(b'\r\n',b'\n')
            hashes[f'{sample}-{rep}'] = hashlib.sha256(content).hexdigest()==row['tracks_sha256']
    if expected:
        raise ValueError('Incomplete run')
    result = {key:summarize(rows) for key,rows in groups.items()}
    result['jpeg_equal_to_stream'] = hashes
    (root/'summary.json').write_text(json.dumps(result,indent=2))
    print('Group, N, elapsed (s), FPS, steady N, steady (s), steady FPS, graph ms, tracking ms')
    for key in groups:
        print(key,*[round(x,3) for x in result[key].values()])
    print('JPEG track matches:',sum(hashes.values()),'/',len(hashes))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('baseline',type=Path)
    args = p.parse_args()
    audit(args.run,args.baseline)
