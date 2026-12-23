"""Audit the saved video, frame/timing sequence and reported metrics without an NX."""
import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

import cv2
from fusion import Fusion
from metrics import Quality, percentile
from dual_demo import TwoSubjects


def check(root, expected, cfg, truth):
    report = json.loads((root/'summary.json').read_text())
    if report['status']!='complete' or report['pairs']!=expected:
        raise ValueError(f'Incomplete run: {root}')
    with (root/'timing.csv').open() as f:
        times = list(csv.DictReader(f))
    with (root/'tracks.jsonl').open() as f:
        data = [json.loads(line) for line in f]
    if len(times)!=expected or len(data)!=expected:
        raise ValueError('Log length mismatch')
    tracker = Fusion(cfg['registration'],cfg['nominal_fps'])
    cap = cv2.VideoCapture(str(root/'preview.mp4')) if cfg.get('record',True) else None
    shape = (836 if cfg.get('swarm') else 532,1308,3)
    try:
        for j,(t,m) in enumerate(zip(times,data)):
            if cap is not None:
                ok,im = cap.read()
                if not ok or im.shape!=shape or cv2.meanStdDev(im)[1].max()<2:
                    raise ValueError(f'Bad image at {j}')
            if j!=int(t['seq']) or m['seq']!=j:
                raise ValueError('Missing or reordered frame')
            if len({b['id'] for b in m['tracks']})!=len(m['tracks']):
                raise ValueError('Repeated ID')
            if tracker.step(j,m['raw_rgb'],m['raw_ir'])!=m['tracks']:
                raise ValueError(f'Fusion replay mismatch at {j}')
            truth.step(j,m['tracks'])
        if cap is not None and cap.read()[0]:
            raise ValueError('Extra output frame')
        if cap is not None and abs(cap.get(cv2.CAP_PROP_FPS)-cfg['nominal_fps'])>.02:
            raise ValueError('Incorrect file rate')
    finally:
        if cap is not None:
            cap.release()
    if report['quality']!=truth.stats:
        raise ValueError('Mismatch between frame labels and summary')
    for k in ('host_ms','rtt_ms','node_ms','gpu_v','gpu_i'):
        values = [float(t[k]) for t in times]
        if abs(percentile(values,.95)-report['timings'][k]['p95'])>1e-6:
            raise ValueError('P95 mismatch for '+k)
    print(root.name,expected,'results: order, IDs, fusion, labels, P95 OK',flush=True)
    return report,times


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    args = p.parse_args()
    cfg = json.loads((args.run/'run.json').read_text())
    samples = Path(cfg['samples'])
    check(args.run,1000,cfg,Quality(samples))
    paired = args.run/'synthetic'/'run.json'
    if paired.exists():
        cfg = json.loads(paired.read_text())
    with closing(TwoSubjects(samples,True)) as truth:
        check(args.run/'synthetic',300,cfg,truth)
