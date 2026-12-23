"""Recompute the comparison and check all recorded frames against saved logs."""
import argparse
import json
import zipfile
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean

from bench import SCENES, RUNS
from h264 import ENCODERS
from metrics import Quality, percentile
from swarm import Swarm
from verify import check


def audit(root):
    jobs = json.loads((root/'done.json').read_text())
    codecs = any(job[2]=='h264' for job in jobs)
    encoders = any(job[2] in ENCODERS for job in jobs)
    modes = ENCODERS if encoders else ('h264','jpeg') if codecs else ('meta','jpeg')
    expected = {'uav%02d'%i for i in SCENES}|{'dual','fastdual','fast48'}
    if len(jobs)!=len(modes)*len(expected) or {(j[0],j[2]) for j in jobs}!={(s,m) for s in expected for m in modes}:
        raise ValueError('Missing benchmark groups')
    totals = defaultdict(list)
    elapsed = Counter()
    quality = defaultdict(Counter)
    stable = defaultdict(list)
    fields = ('host_ms','rtt_ms','node_ms','encode_ms','decode_ms','render_ms','preview_ms',
              'pre_send_ms','detect_ms','fusion_ms','upload_bytes','result_bytes')
    with zipfile.ZipFile(RUNS/'UAVSwarm-master.zip') as z:
        for name,n,mode,fast in jobs:
            folder = root/(name+'-'+mode)
            cfg = json.loads((folder/'run.json').read_text())
            ret = 'meta' if codecs or encoders else mode
            if cfg['revision']!=z.comment.decode() or cfg['swarm']!=n or cfg['return_mode']!=ret:
                raise ValueError('Input or mode mismatch')
            truth = Swarm(z,n) if n else Quality(Path(cfg['samples']))
            report,times = check(folder,cfg['expected'],cfg,truth)
            if encoders and (cfg['encoder']!=mode or cfg['icq']!=10 or cfg['crf']!=15):
                raise ValueError('Wrong Windows encoder configuration')
            codec = 'h264' if encoders else mode if codecs else 'jpeg'
            if (encoders or codecs) and (cfg['codec']!=codec or any(t['codec']!=codec for t in times)):
                raise ValueError('Wrong uplink codec')
            if report['discard']!=[0,0] or any(bool(int(t['return_bytes']))!=(ret=='jpeg') for t in times):
                raise ValueError('Dropped data or incorrect payload')
            if mode=='meta':
                other = root/(name+'-jpeg')
                if (other/'tracks.jsonl').read_bytes()!=(folder/'tracks.jsonl').read_bytes():
                    raise ValueError('Different detections or IDs: '+name)
            if n and not fast:
                quality[mode].update(report['quality'])
            key = ('swarm' if n and not fast else name)+'-'+mode
            elapsed[key] += report['elapsed_s']
            totals[key].extend(times)
            stable[key].extend(float(t['host_ms']) for t in times[10:])
    result = dict(quality=quality if codecs or encoders else quality['meta'])
    for key,rows in totals.items():
        item = dict(frames=len(rows),fps=len(rows)/elapsed[key])
        item['after10_host_ms'] = dict(mean=mean(stable[key]),p95=percentile(stable[key],.95))
        for field in fields:
            values = [float(t[field]) for t in rows]
            item[field] = dict(mean=mean(values),p95=percentile(values,.95))
        result[key] = item
        print(key,len(rows),'%.2f FPS'%item['fps'],*[round(item[k]['mean'],2) for k in fields])
    (root/'comparison.json').write_text(json.dumps(result,indent=2))
    print('Codec and tracking checks passed.' if codecs or encoders else 'All A/B detection and tracking logs identical.',quality)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    audit(p.parse_args().root)
