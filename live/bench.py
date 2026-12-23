"""Single-login, rotating order comparisons on the NX."""
import argparse
import datetime
import json
import traceback
import zipfile
from contextlib import closing, redirect_stdout
from types import SimpleNamespace

import cv2

from h264 import ENCODERS
from link import HERE, connect
from metrics import Metrics
from server import IDENTITY, stream
from sources import PairSource
from swarm import Swarm
from wire import SAMPLES

SCENES = (6,8,10,12,34,46,48,70)
RUNS = HERE/'runs'


def run(sock, root, archive, samples, name, number, mode, fast, again, codecs=False):
    folder = root/(name+'-'+mode)
    folder.mkdir()
    print('Starting',folder.name,flush=True)
    enc = mode in ENCODERS
    codec = 'h264' if enc else mode if codecs else 'jpeg'
    opts = SimpleNamespace(limit=200 if fast else 0 if number else 300,headless=True,
                           record=not fast,return_mode='meta' if codecs or enc else mode,width=960,
                           quality=92,codec=codec,crf=15,icq=10,
                           encoder=mode if enc else 'x264' if codec=='h264' else None)
    if number:
        source = truth = Swarm(archive,number,fast)
        reg = IDENTITY
    else:
        reg = json.loads((HERE/'sample.json').read_text())
        source = PairSource(*(str(samples/n) for n in SAMPLES[:2]),0,25,fast)
        truth = samples
    with closing(source):
        cfg = dict(vars(opts),registration=reg,nominal_fps=source.fps,unpaced=fast,
                   samples=None if number else str(samples),swarm=number,
                   revision=archive.comment.decode(),expected=min(opts.limit or source.length,
                   source.length) if number else opts.limit)
        (folder/'run.json').write_text(json.dumps(cfg,indent=2))
        metrics = Metrics(folder,False,truth)
        status = 'failed'
        try:
            status = stream(sock,source,reg,metrics,opts,again=again)
            if status!='complete' or metrics.count!=cfg['expected']:
                raise RuntimeError('Unexpected stream length')
        finally:
            with (folder/'report.log').open('w') as log, redirect_stdout(log):
                metrics.finish(source.discard,status)


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument('--codecs',action='store_true',help='Compare H.264 and JPEG uploads with metadata return')
    group.add_argument('--encoders',action='store_true',help='Compare x264-ref, sliced x264 and Intel QSV with NVDEC')
    args = p.parse_args()
    codecs = args.codecs
    cv2.setNumThreads(1)
    prefix = 'encoders-' if args.encoders else 'codecs-' if codecs else 'bench-'
    root = RUNS/(prefix+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    root.mkdir()
    print('Results:',root,flush=True)
    try:
        samples = next(d for d in [HERE/'samples',*sorted(RUNS.glob('demo-*/samples'))]
                       if all((d/name).is_file() for name in SAMPLES))
        scenes = [('uav%02d'%n,n,False) for n in SCENES]
        scenes.extend([('dual',None,False),('fast48',48,True),('fastdual',None,True)])
        modes = ENCODERS if args.encoders else ('h264','jpeg') if codecs else ('jpeg','meta')
        jobs = [(name,n,modes[(i+j)%len(modes)],fast) for i,(name,n,fast) in enumerate(scenes)
                for j in range(len(modes))]
        with zipfile.ZipFile(RUNS/'UAVSwarm-master.zip') as archive, connect(root) as sock:
            for i,job in enumerate(jobs):
                run(sock,root,archive,samples,*job,again=i+1<len(jobs),codecs=codecs)
        (root/'done.json').write_text(json.dumps(jobs))
    except BaseException:
        (root/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise


if __name__=='__main__':
    main()
