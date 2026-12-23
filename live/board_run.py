"""Execute from an isolated NX job directory. No sockets or host callbacks."""
import ctypes as c
import hashlib
import json
import sys
import time
from pathlib import Path

from node import TensorRT, HERE
from fusion import Fusion

clock = time.perf_counter
PAIR = Path('../videos/20190926_134054_1_1')
ID = {'ir_to_rgb':[1,0,0,0,1,0,0,0,1]}


def measure(model,mode,name,total,rep):
    dual = name=='dual'
    video = mode=='h264'
    lib = model.lib
    config = json.loads((HERE/'sample.json').read_text()) if dual else ID
    fusion = Fusion(config,20 if dual or name=='visible' else 30)
    path = PAIR/'visible_h264.mp4' if name in ('dual','visible') else Path(name+'.mp4')
    second = str(PAIR/'infrared_h264.mp4').encode() if dual else None
    first_dir = Path('jpeg')/('visible' if dual else name)
    second_dir = Path('jpeg/infrared')
    frames = []
    def read_video():
        status = lib.local_next(model.out)
        if status!=1:
            raise RuntimeError('Frame missing in '+name+' at '+str(len(frames)))
        return model.unpack()
    start = clock()
    if video and lib.local_open(str(path).encode(),second):
        raise RuntimeError('Cannot open '+name)
    try:
        ready = clock()
        for seq in range(total):
            if video:
                rgb,ir,v,i = read_video()
            else:
                f = '%06d.jpg'%(seq+1)
                a = (first_dir/f).read_bytes()
                b = (second_dir/f).read_bytes() if dual else b''
                rgb,ir,v,i = model.infer(seq,a,b)
            detected = clock()
            tracks = fusion.step(seq,rgb,ir)
            end = clock()
            frames.append((end,v+i,end-detected,tracks,rgb,ir))
        if video and lib.local_next(model.out)!=0:
            raise RuntimeError('Unexpected frame after expected EOF: '+name)
    finally:
        if video:
            lib.local_close()
    # Do all serialization and quality checks outside the timed section.
    skip = min(100,total//5)
    stable = end-frames[skip-1][0]
    h = hashlib.sha256()
    for seq,(_,_,_,tracks,rgb,ir) in enumerate(frames):
        record = dict(seq=seq,tracks=tracks,raw_rgb=rgb,raw_ir=ir)
        h.update((json.dumps(record)+'\n').encode())
    result = dict(mode=mode,name=name,rep=rep,frames=len(frames),seconds=end-start,
                  fps=total/(end-start),open_ms=(ready-start)*1000,active_fps=total/(end-ready),
                  warm=skip,steady_s=stable,steady_fps=(total-skip)/stable,
                  graph_ms=sum(row[1] for row in frames)/total,
                  tracking_ms=1000*sum(row[2] for row in frames)/total,
                  peak=max(len(row[3]) for row in frames),
                  multi=sum(len(row[3])>=2 for row in frames),
                  tracks_sha256=h.hexdigest())
    if video and total-skip>=100:
        duration,first = min((frames[k+99][0]-frames[k-1][0],k)
                             for k in range(skip,total-99))
        result.update(best100_fps=100/duration,best100_start=first)
    if rep:
        print('RESULT_JSON '+json.dumps(result),flush=True)
    return result


def site(model,counts):
    def show(label,rows,unit='FPS'):
        n = sum(r['frames'] for r in rows)
        full = n/sum(r['seconds'] for r in rows)
        steady = (n-sum(r['warm'] for r in rows))/sum(r['steady_s'] for r in rows)
        print('%-12s %6d   %8.2f   %8.2f  %s'%(label,n,full,steady,unit),flush=True)
    print('NX local H.264 / NVDEC / TensorRT / tracking, no video transfer or display')
    print('Clip          Count       Full     Steady')
    rows = []
    for name,n in counts.items():
        rows.append(measure(model,'h264',name,n,0))
        show(name,rows[-1:])
    show('All swarm',rows)
    show('RGB 1080p',[measure(model,'h264','visible',1000,0)])
    show('RGB + IR',[measure(model,'h264','dual',1000,0)],'pairs/s')


def main():
    counts = json.loads(Path('counts.json').read_text())
    model = TensorRT('../mixed_fp16.engine')
    try:
        lib = model.lib
        lib.local_open.argtypes = [c.c_char_p,c.c_char_p]
        lib.local_next.argtypes = [c.POINTER(c.c_float)]
        lib.local_close.argtypes = []
        lib.local_close.restype = None
        if sys.argv[1:]==['--site']:
            site(model,counts)
            return
        local_only = sys.argv[1:]==['--max-fps']
        if sys.argv[1:] and not local_only:
            raise ValueError('Expected --site, --max-fps or no arguments')
        results = []
        for rep in range(1,4):
            jobs = list(counts.items())+[('visible',1000),('dual',1000)]
            if rep==2:
                jobs.reverse()
            for name,n in jobs:
                results.append(measure(model,'h264',name,n,rep))
        if local_only:
            print('NX_LOCAL_COMPLETE',flush=True)
            return
        for name,n in counts.items():
            results.append(measure(model,'jpeg',name,n,1))
        for rep in range(1,4):
            for name in ('uav48','dual'):
                results.append(measure(model,'jpeg200',name,200,rep))
        Path('results.json').write_text(json.dumps(results,indent=2))
        print('BOARD_BENCH_COMPLETE')
    finally:
        model.close()


if __name__=='__main__':
    main()
