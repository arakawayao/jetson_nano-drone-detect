"""Run the existing NX-local H.264 workload, saving only summaries over SSH."""
import datetime
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

from board_audit import summarize
from link import HERE, BOARD

JOB = BOARD+'/board_r0cijWw7'
SIZES = dict(uav06=76,uav08=115,uav10=58,uav12=116,uav34=176,uav46=238,
             uav48=221,uav70=307,visible=1000,dual=1000)


def analyze(rows):
    expected = {(name,rep) for name in SIZES for rep in (1,2,3)}
    groups = defaultdict(list)
    for row in rows:
        name,rep = row['name'],row['rep']
        expected.remove((name,rep))
        n = SIZES[name]
        warm = min(100,n//5)
        if (row['mode']!='h264' or row['frames']!=n or row['warm']!=warm or
                not math.isclose(n/row['seconds'],row['fps']) or
                not math.isclose((n-warm)/row['steady_s'],row['steady_fps'])):
            raise ValueError('Invalid frame count or timing: '+name)
        groups[name].append(row)
        if name.startswith('uav'):
            groups['swarm'].append(row)
    if expected:
        raise ValueError('Missing results: '+str(expected))
    result = {}
    for group,data in groups.items():
        item = summarize(data)
        item['rounds'] = [summarize([r for r in data if r['rep']==rep]) for rep in (1,2,3)]
        item['best_full_round'] = max(r['fps'] for r in item['rounds'])
        item['best_steady_round'] = max(r['steady_fps'] for r in item['rounds'])
        valid = [r for r in data if 'best100_fps' in r]
        if valid:
            best = max(valid,key=lambda r:r['best100_fps'])
            item['best100'] = {k:best[k] for k in ('name','rep','best100_fps','best100_start')}
        if group!='swarm':
            item['repeatable_tracks'] = len({r['tracks_sha256'] for r in data})==1
        result[group] = item
    return result


def main():
    root = HERE/'runs'/('nx-fps-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    root.mkdir(parents=True)
    print(root,flush=True)
    remote = (f'cd {JOB} && test -f live/engine.so && test -f counts.json && '
              'sha256sum ../mixed_fp16.engine live/engine.so && '
              '(nvpmodel -q 2>/dev/null || true) && '
              'PYTHONPATH=live python3 -B -u - --max-fps 2>&1')
    cmd = ['ssh.exe','-T','-b','169.254.148.99','-o','ConnectTimeout=10',
           '-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o','ForwardAgent=no',
           '-o','ServerAliveInterval=15','zxn@169.254.148.100',remote]
    print('Enter the Jetson SSH password. All videos and inference stay on the NX.',flush=True)
    rows = []
    done = False
    with (HERE/'board_run.py').open('rb') as src,(root/'nx.log').open('xb') as log:
        with subprocess.Popen(cmd,stdin=src,stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith(b'RESULT_JSON '):
                    r = json.loads(line[12:])
                    rows.append(r)
                    print('%d/3 %-10s full %7.2f  steady %7.2f'%(r['rep'],r['name'],r['fps'],r['steady_fps']),flush=True)
                elif line.strip()==b'NX_LOCAL_COMPLETE':
                    done = True
            if proc.wait()!=0 or not done:
                raise RuntimeError('NX job incomplete; see nx.log')
    (root/'results.json').write_text(json.dumps(rows,indent=2))
    summary = analyze(rows)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    for key in ('swarm','visible','dual'):
        row = summary[key]
        print('%-9s all %.2f  steady %.2f  best 100 %.2f'%(key,row['fps'],row['steady_fps'],row['best100']['best100_fps']))


if __name__=='__main__':
    main()
