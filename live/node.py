"""NX client. Python stdlib only; OpenCV and TensorRT live in the C++ backend."""
import ctypes as c
import hashlib
import json
import queue
import socket
import sys
import threading
import time
from pathlib import Path

from fusion import Fusion
from wire import send, recv, SAMPLES

HERE = Path(__file__).resolve().parent
clock = time.perf_counter


class TensorRT:
    def __init__(self, engine):
        lib = self.lib = c.CDLL(str(HERE/'engine.so'))
        lib.nx_load.argtypes = [c.c_char_p]
        lib.nx_pair.argtypes = [c.c_char_p,c.c_int,c.c_char_p,c.c_int,c.POINTER(c.c_float)]
        lib.nx_preview.argtypes = [c.POINTER(c.c_float),c.c_int,c.POINTER(c.c_void_p)]
        lib.nx_close.restype = None
        self.out = (c.c_float*645)()
        if lib.nx_load(str(engine).encode()):
            raise RuntimeError('TensorRT initialization failed')

    def infer(self, seq, left, right):
        if self.lib.nx_pair(left,len(left),right,len(right),self.out):
            raise RuntimeError('Pair inference failed')
        self.decode_ms = self.out[644]
        return self.unpack()

    def unpack(self):
        def unpack(k):
            return [self.out[i:i+5] for i in range(k+2,k+2+5*int(self.out[k+1]),5)
                    if self.out[i+4] >= .18]
        return unpack(0), unpack(322), self.out[0], self.out[322]

    def open_video(self,single,fps):
        lib = self.lib
        lib.nx_stream_open.argtypes = [c.c_int,c.c_double]
        lib.nx_stream_push.argtypes = [c.c_uint64,c.c_char_p,c.c_int,c.c_char_p,c.c_int]
        lib.nx_stream_pull.argtypes = [c.c_uint64,c.c_int,c.POINTER(c.c_float)]
        lib.nx_stream_eos.restype = lib.nx_stream_close.restype = None
        if lib.nx_stream_open(1 if single else 2,fps):
            raise RuntimeError('NVDEC startup failed')

    def push_video(self,seq,left,right):
        if self.lib.nx_stream_push(seq,left,len(left),right,len(right)):
            raise RuntimeError('H.264 submission failed')

    def pull_video(self,seq,preview):
        if self.lib.nx_stream_pull(seq,preview,self.out):
            raise RuntimeError('NVDEC or inference failed at frame '+str(seq))
        self.decode_ms = self.out[644]
        return self.unpack()

    def preview(self, tracks):
        data = []
        for t in tracks:
            for k,key in enumerate(('rgb','ir')):
                if t[key]:
                    data.extend([k,t['id'],t['score'],int(t['source']=='RGB+IR'),*t[key][:4]])
        buf = c.c_void_p()
        size = self.lib.nx_preview((c.c_float*len(data))(*data),len(data)//8,c.byref(buf))
        if not 0 < size <= 4194304:
            raise RuntimeError('Preview failed')
        return c.string_at(buf,size)

    def close(self):
        self.lib.nx_close()


def samples(sock, root):
    for name in SAMPLES:
        path = root/name
        total = path.stat().st_size
        send(sock,dict(op='file',name=name,size=total))
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(262144),b''):
                h.update(chunk)
                sock.sendall(chunk)
        send(sock,dict(op='digest',sha256=h.hexdigest()))


def serve(sock, backend, token, root=None):
    sock.settimeout(60)
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    send(sock,dict(op='hello',token=token))
    cfg,_,_ = recv(sock)
    if cfg['op']=='samples' and root:
        samples(sock,root)
        cfg,_,_ = recv(sock)
    while run_stream(sock,backend,cfg):
        cfg,_,_ = recv(sock)


def run_stream(sock,backend,cfg):
    if cfg['op']=='board':
        from local_node import run_board
        return run_board(sock,backend,cfg)
    if cfg['op']!='setup':
        raise ValueError('Expected setup')
    fusion = Fusion(cfg['registration'],cfg['fps'])
    single = cfg.get('single',False)
    local = cfg.get('local',False)
    codec = cfg.get('codec','jpeg')
    if codec not in ('jpeg','h264'):
        raise ValueError('Unsupported codec')

    def result(seq,start,detections):
        rgb,ir,gpu_v,gpu_i = detections
        detected = clock()
        tracks = fusion.step(seq,rgb,ir)
        fused = clock()
        jpeg = b'' if local else backend.preview(tracks)
        end = clock()
        send(sock,dict(op='result',seq=seq,codec=codec,tracks=tracks,gpu_v=gpu_v,gpu_i=gpu_i,
                       raw_rgb=rgb,raw_ir=ir,
                       decode_ms=getattr(backend,'decode_ms',None),
                       detect_ms=1000*(detected-start),fusion_ms=1000*(fused-detected),
                       preview_ms=1000*(end-fused),node_ms=1000*(end-start)),jpeg)

    def read(seq):
        meta,left,right = recv(sock)
        if meta['op']!='end' and (meta['op']!='pair' or meta.get('seq')!=seq or not left or bool(right)==single):
            raise ValueError('Unexpected frame or number of views')
        return meta,left,right

    if codec=='jpeg':
        send(sock,dict(op='ready',decoder='jpeg'))
        seq = 0
        while True:
            meta,left,right = read(seq)
            if meta['op']=='end':
                break
            result(seq,clock(),backend.infer(seq,left,right))
            seq += 1
    else:
        # A separate feeder lets NVDEC see the next AU or EOS even during a blocking pull.
        jobs = queue.Queue(3)
        def feed():
            try:
                seq = 0
                while True:
                    item,left,right = read(seq)
                    if item['op']=='end':
                        backend.lib.nx_stream_eos()
                        jobs.put_nowait(item)
                        return
                    start = clock()
                    backend.push_video(seq,left,right)
                    jobs.put_nowait((seq,start))
                    seq += 1
            except Exception as exc:
                backend.lib.nx_stream_eos()
                jobs.put(exc,timeout=1)

        backend.open_video(single,cfg['fps'])
        worker = threading.Thread(target=feed,daemon=True)
        drained = False
        try:
            send(sock,dict(op='ready',decoder='nvv4l2decoder'))
            worker.start()
            while True:
                job = jobs.get(timeout=65)
                if isinstance(job,Exception):
                    raise job
                if isinstance(job,dict):
                    meta = job
                    drained = True
                    break
                seq,start = job
                result(seq,start,backend.pull_video(seq,not local))
        finally:
            if worker.is_alive():
                if not drained:
                    try:
                        sock.shutdown(socket.SHUT_RD)
                    except OSError:
                        pass
                worker.join()
            backend.lib.nx_stream_close()
    send(sock,dict(op='end'))
    return meta.get('again',False)


if __name__ == '__main__':
    session = json.loads((HERE/'session.json').read_text())
    backend = TensorRT(sys.argv[1])
    try:
        with socket.create_connection(('127.0.0.1',session['remote_port']),10) as channel:
            serve(channel,backend,session['token'],Path(sys.argv[2]))
    finally:
        backend.close()
