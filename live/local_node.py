"""NX file input. Inference never waits for the display, network or recorder."""
import ctypes as c
import hashlib
import json
import os
import queue
import select
import sys
import threading
from collections import deque
from pathlib import Path
from time import perf_counter as clock

from fusion import Fusion
from wire import recv, send

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
PAIR = BASE/'videos'/'20190926_134054_1_1'
SWARM = BASE/'board_r0cijWw7'
HFR = BASE/'videos'/'swarm48_120.mp4'
MEDIA = {'hfr':(120,3520,[HFR]),
         'uav48':(30,221,[SWARM/'uav48.mp4']),
         'uav10':(30,58,[SWARM/'uav10.mp4']),
         'visible':(20,1000,[PAIR/'visible_h264.mp4']),
         'dual':(20,1000,[PAIR/'visible_h264.mp4',PAIR/'infrared_h264.mp4'])}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(262144),b''):
            h.update(block)
    return h.hexdigest()


def sync(sock,name,cfg):
    fps,total,paths = MEDIA[name]
    if name=='hfr' and not HFR.exists():
        send(sock,dict(op='install'))
        reply,data,_ = recv(sock)
        if reply['op']!='install' or not data or hashlib.sha256(data).hexdigest()!=cfg.get('sha256'):
            raise ValueError('Invalid high-rate sample')
        # Publish only a complete file; do not replace any existing board video.
        tmp = HERE/'swarm48_120.mp4'
        with tmp.open('xb') as f:
            f.write(data)
        os.link(str(tmp),str(HFR))
    hashes = [digest(p) for p in paths]
    send(sock,dict(op='media',fps=fps,frames=total,sha256=hashes,
                   paths=[str(p) for p in paths],sizes=[p.stat().st_size for p in paths]))
    reply,_,_ = recv(sock)
    if reply['op']!='mirror':
        raise ValueError('Expected mirror request')
    for k,path in enumerate(paths):
        if k in reply['need']:
            with path.open('rb') as f:
                for block in iter(lambda:f.read(262144),b''):
                    sock.sendall(block)
    if recv(sock)[0]['op']!='start':
        raise ValueError('Expected start')


def measure(model,name,publish=None,cancelled=None):
    fps,total,paths = MEDIA[name]
    config = (json.loads((HERE/'sample.json').read_text()) if len(paths)==2 else
              {'ir_to_rgb':[1,0,0,0,1,0,0,0,1]})
    fusion = Fusion(config,fps)
    lib = model.lib
    lib.local_open.argtypes = [c.c_char_p,c.c_char_p]
    lib.local_next.argtypes = [c.POINTER(c.c_float)]
    lib.local_close.restype = None
    second = str(paths[1]).encode() if len(paths)==2 else None
    skip = min(100,total//5)
    window = deque(maxlen=101)
    count = multi = peak = three = 0
    graph = tracking = 0.
    stopped = False
    start = clock()
    if lib.local_open(str(paths[0]).encode(),second):
        raise RuntimeError('Cannot open local H.264: '+name)
    try:
        ready = end = clock()
        window.append(ready)
        for seq in range(total):
            if cancelled and seq%8==0 and cancelled():
                stopped = True
                break
            if lib.local_next(model.out)!=1:
                raise RuntimeError('Missing NX frame '+str(seq))
            rgb,ir,v,i = model.unpack()
            detected = clock()
            tracks = fusion.step(seq,rgb,ir)
            end = clock()
            count = seq+1
            if count==skip:
                steady_start = end
            multi += len(tracks)>=2
            three += len(tracks)==3
            peak = max(peak,len(tracks))
            graph += v+i
            fusion_ms = 1000*(end-detected)
            tracking += fusion_ms
            if publish:
                window.append(end)
                publish(dict(op='tracks',source_seq=seq,elapsed=end-ready,tracks=tracks,
                             nx_fps=(len(window)-1)/(end-window[0]),gpu_v=v,gpu_i=i,
                             gpu_ms=v+i,fusion_ms=fusion_ms))
        if not stopped and lib.local_next(model.out)!=0:
            raise RuntimeError('Incorrect NX frame count or decode error')
    finally:
        lib.local_close()
    return dict(op='end',clip=name,nx_frames=count,source_fps=fps,seconds=end-start,
                status='stopped' if stopped else 'complete',open_ms=1000*(ready-start),
                full_fps=count/(end-start),warm=skip,steady_fps=(count-skip)/(end-steady_start)
                if count>skip else None,peak=peak,multi=multi,three=three,
                graph_ms=graph/max(1,count),tracking_ms=tracking/max(1,count))


def run_board(sock,model,cfg):
    name = cfg['clip']
    sync(sock,name,cfg)
    if cfg.get('baseline'):
        for rep in range(3):
            send(sock,dict(op='baseline',rep=rep+1,result=measure(model,name)))
    # Finite files (<=3520 frames); queue only compact metadata, never image buffers.
    items = queue.SimpleQueue()
    errors = []

    def transmit():
        try:
            for item in iter(items.get,None):
                send(sock,item)
        except Exception as exc:
            errors.append(exc)

    def cancelled():
        if errors:
            raise errors[0]
        if not select.select([sock],[],[],0)[0]:
            return False
        if recv(sock)[0]['op']!='stop':
            raise ValueError('Expected stop')
        return True

    thread = threading.Thread(target=transmit,daemon=True)
    thread.start()
    try:
        result = measure(model,name,items.put,cancelled)
    finally:
        items.put(None)
        thread.join()
    if errors:
        raise errors[0]
    send(sock,result)
    return cfg.get('again',False) and result['status']=='complete'


if __name__=='__main__':
    from node import TensorRT
    model = TensorRT(BASE/'mixed_fp16.engine')
    try:
        for _ in range(3):
            print(json.dumps(measure(model,sys.argv[1] if len(sys.argv)>1 else 'hfr')),flush=True)
    finally:
        model.close()
