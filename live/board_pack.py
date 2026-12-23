"""Stage test media once, then run the benchmark entirely on the NX."""
import argparse
import datetime
import hashlib
import io
import json
import subprocess
import tarfile
import traceback
import zipfile
from contextlib import closing
from pathlib import Path

import cv2
from bench import RUNS, SCENES
from link import BOARD, FILES, HERE
from sources import PairSource, jpeg
from swarm import Swarm
from wire import SAMPLES


def add(tar,name,data):
    info = tarfile.TarInfo(name)
    info.mode = 0o600
    info.size = len(data)
    tar.addfile(info,io.BytesIO(data))


def prepare(root):
    cv2.setNumThreads(1)
    samples = next(d for d in [HERE/'samples',*sorted(RUNS.glob('demo-*/samples'))]
                   if all((d/name).is_file() for name in SAMPLES))
    counts = {}
    with tarfile.open(root/'media.tar','x:') as tar, zipfile.ZipFile(RUNS/'UAVSwarm-master.zip') as z:
        for n in SCENES:
            src = Swarm(z,n,True)
            name = 'uav%02d'%n
            counts[name] = src.length
            for seq,_,_,im,_ in src.frames(0):
                filename = '%06d.jpg'%(seq+1)
                add(tar,'raw/'+name+'/'+filename,z.read(src.prefix+'img1/'+filename))
                add(tar,'jpeg/'+name+'/'+filename,jpeg(im,960,92))
        with closing(PairSource(*(str(samples/n) for n in SAMPLES[:2]),0,25,True)) as src:
            for seq,_,_,a,b in src.frames(200):
                add(tar,'jpeg/visible/%06d.jpg'%(seq+1),jpeg(a,960,92))
                add(tar,'jpeg/infrared/%06d.jpg'%(seq+1),jpeg(b,800,92))
        add(tar,'counts.json',json.dumps(counts).encode())
    print(root,counts,(root/'media.tar').stat().st_size,flush=True)


def launch(root):
    # Collect results only after each locally timed clip, never per frame.
    with tarfile.open(root/'package.tar','w:') as tar:
        for name in (*FILES,'live/board_run.py','live/board_run.sh'):
            add(tar,name,(HERE.parent/name).read_bytes().replace(b'\r\n',b'\n'))
        tar.add(root/'media.tar',arcname='media.tar',recursive=False)
        with (root/'media.tar').open('rb') as f:
            digest = hashlib.file_digest(f,'sha256').hexdigest()
        add(tar,'media.sha256',(digest+'  media.tar\n').encode())
    remote = (f'set -eu; umask 077; cd {BOARD}; job=$(mktemp -d board_XXXXXXXX); cd "$job"; '
              'echo "BOARD_DIR=$PWD"; tar -xf -; bash live/board_run.sh 2>&1')
    cmd = ['ssh.exe','-T','-b','169.254.148.99','-o','ConnectTimeout=10',
           '-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o','ForwardAgent=no',
           '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','zxn@169.254.148.100',remote]
    print('SSH: Enter the NX password in this window.',flush=True)
    results = []
    with (root/'package.tar').open('rb') as src, (root/'nx.log').open('xb') as log:
        with subprocess.Popen(cmd,stdin=src,stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith(b'RESULT_JSON '):
                    results.append(json.loads(line[12:]))
                print(line.decode('utf8','replace').rstrip(),flush=True)
            if proc.wait()!=0:
                raise RuntimeError('NX benchmark failed; see nx.log')
    (root/'results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--prepared',type=Path)
    args = p.parse_args()
    root = args.prepared or RUNS/('board-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    if not args.prepared:
        root.mkdir(parents=True)
        prepare(root)
    if not args.prepare:
        try:
            launch(root)
        except BaseException:
            (root/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
            raise
