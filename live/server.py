import argparse
import datetime
import json
import queue
import socket
import threading
import time
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from fusion import Fusion
from h264 import ENCODERS, H264
from link import HERE, connect, fetch
from metrics import Metrics
from sources import PairSource, jpeg
from wire import recv, send, SAMPLES

clock = time.perf_counter
TITLE = 'NX | RGB + IR'
IDENTITY = {'ir_to_rgb':[1,0,0,0,1,0,0,0,1]}


def render(a,b,tracks):
    height = 736 if b is None else 432
    frame = np.full((height,1308,3),20,dtype=np.uint8)
    for key,im,x0,span in [('rgb',a,0,1308 if b is None else 768),('ir',b,768,540)]:
        if im is None:
            continue
        ih,iw = im.shape[:2]
        scale = min(span/iw,height/ih)
        w,h = round(iw*scale),round(ih*scale)
        x0 += (span-w)//2
        y0 = (height-h)//2
        view = frame[y0:y0+h,x0:x0+w]
        cv2.resize(im,(w,h),dst=view)
        for t in tracks:
            if not t[key]:
                continue
            x,y,bw,bh = [round(v*s) for v,s in zip(t[key],(w,h,w,h))]
            color = (129,240,60) if t['source']=='RGB+IR' else (34,195,255)
            cv2.rectangle(view,(x,y,max(2,bw),max(2,bh)),color,2)
            label = '#%d %d%%'%(t['id'],round(t['score']*100))
            pt = (max(0,min(w-95,x)),max(16,y-6))
            for ink,thickness in [((0,0,0),3),(color,1)]:
                cv2.putText(view,label,pt,0,.48,ink,thickness,cv2.LINE_AA)
    return frame


def stream(sock, source, registration, metrics, opts, again=False, observer=None):
    single = getattr(source,'single',False)
    local = opts.return_mode=='meta'
    codec = opts.codec
    widths = [opts.width] if single else [opts.width,min(800,opts.width)]
    init = clock()
    encoders = [H264(source.fps,w,opts.crf,opts.encoder,opts.icq) for w in widths] if codec=='h264' else []
    # Open oneVPL before starting capture or the NX session, not on the first timed pair.
    for encoder,(w,h) in zip(encoders,getattr(source,'sizes',())):
        if min(w,h)>0:
            encoder.prepare(w,h)
    if encoders:
        metrics.encoder_open_ms = 1000*(clock()-init)
        print('Windows encoder setup: %.1f ms'%metrics.encoder_open_ms,flush=True)
    def encode(index,image):
        if encoders:
            return encoders[index].encode(image)
        return jpeg(image,widths[index],opts.quality)

    send(sock,dict(op='setup',registration=registration,fps=source.fps,single=single,local=local,codec=codec))
    ack = recv(sock)[0]
    if ack['op']!='ready' or ack.get('decoder')!=('nvv4l2decoder' if encoders else 'jpeg'):
        raise RuntimeError('NX not ready')
    print('Upload:',codec,'Decoder:',ack['decoder'],'Encoder:',opts.encoder if encoders else 'jpeg',flush=True)
    if observer:
        observer.ready(source,metrics.folder)
    ready = threading.Semaphore(2)
    pending = queue.Queue()
    errors = []

    def transmit():
        pool = ThreadPoolExecutor(1) if local and not single else None
        try:
            for seq,taken,skew,a,b in source.frames(opts.limit):
                while not ready.acquire(timeout=.1):
                    if source.stop.is_set():
                        break
                if source.stop.is_set():
                    break
                before = clock()
                future = pool.submit(encode,1,b) if pool else None
                left = encode(0,a)
                right = b'' if single else future.result() if future else encode(1,b)
                sent = clock()
                info = taken,sent,skew,len(left)+len(right),source.discard.copy(),1000*(sent-before)
                pending.put((seq,info,(a,b) if local else None))
                send(sock,dict(op='pair',seq=seq),left,right)
            for encoder in encoders:
                encoder.finish()
            send(sock,dict(op='end',again=again and not source.stop.is_set()))
        except Exception as e:
            errors.append(e)
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        finally:
            if pool:
                pool.shutdown()

    worker = threading.Thread(target=transmit,daemon=True)
    writer = None
    worker.start()
    try:
        while True:
            try:
                meta,image,extra,wire_bytes = recv(sock,with_size=True)
            except (EOFError,OSError):
                if errors:
                    raise errors[0]
                raise
            received = clock()
            if meta['op']=='end':
                if not pending.empty() or (not metrics.count and not source.stop.is_set()):
                    raise RuntimeError('Incomplete stream')
                break
            if meta['op']!='result' or bool(image)==local or extra:
                raise ValueError('Unexpected result payload')
            seq,info,originals = pending.get_nowait()
            if meta['seq']!=seq:
                raise ValueError('Result does not match input frame')
            ready.release()
            frame = render(*originals,meta['tracks']) if local else cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR)
            if frame is None or frame.shape!=(736 if single else 432,1308,3):
                raise ValueError('Invalid preview dimensions')
            view = metrics.record(frame,meta,info,received,clock(),len(image),wire_bytes,single)
            if observer:
                observer.present(frame,metrics.last_row,meta['tracks'])
            if metrics.count==1 or metrics.count%100==0:
                cv2.imencode('.jpg',view)[1].tofile(str(metrics.folder/'preview.jpg'))
            if opts.record:
                if writer is None:
                    writer = cv2.VideoWriter(str(metrics.folder/'preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),
                                             source.fps,(view.shape[1],view.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError('Could not open MP4 writer')
                writer.write(view)
            if not opts.headless and not source.stop.is_set():
                cv2.imshow(TITLE,view)
                if cv2.waitKey(1)&255 in (27,ord('q')) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                    source.stop.set()
        return 'stopped' if source.stop.is_set() else 'complete'
    finally:
        source.stop.set()
        worker.join(2)
        if writer:
            writer.release()
        if not opts.headless:
            cv2.destroyAllWindows()


def arguments(argv=None):
    p = argparse.ArgumentParser(description='Windows RGB/IR stream server for Jetson Xavier NX')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--demo',action='store_true',help='Run NX on an unannotated synchronized pair')
    mode.add_argument('--replay',action='store_true',help='Loopback check using prior CSV, no TensorRT')
    mode.add_argument('--rgb',help='Visible video path, stream URL, or camera index')
    p.add_argument('--ir',help='IR video path, stream URL, or camera index')
    p.add_argument('--return-mode',choices=['meta','jpeg'],default='meta',help='Draw on Windows or return NX JPEG')
    p.add_argument('--registration',type=Path)
    p.add_argument('--headless',action='store_true')
    p.add_argument('--check-two',action='store_true',help='Also validate two synthetic subjects after --demo')
    p.add_argument('--record',action='store_true')
    p.add_argument('--limit',type=int,default=0,help='0 = all pairs')
    p.add_argument('--fps',type=float,default=0,help='File playback or live nominal rate')
    p.add_argument('--unpaced',action='store_true',help='File throughput benchmark only')
    p.add_argument('--width',type=int,default=960)
    p.add_argument('--codec',choices=('h264','jpeg'),help='Upload format (default h264, replay uses jpeg)')
    p.add_argument('--encoder',choices=ENCODERS,help='H.264 encoder: sliced x264 (default), original x264-ref, or Intel qsv')
    p.add_argument('--crf',type=int,default=15,help='x264 CRF, 1..51; lower is higher quality')
    p.add_argument('--icq',type=int,default=10,help='Intel QSV ICQ, 1..51; lower is higher quality')
    p.add_argument('--quality',type=int,default=92,help='JPEG upload quality')
    p.add_argument('--skew-ms',type=float,default=25)
    opts = p.parse_args(argv)
    if opts.replay and opts.codec=='h264':
        p.error('--replay is a JPEG-only CSV loopback; use --demo for NVDEC')
    opts.codec = opts.codec or ('jpeg' if opts.replay else 'h264')
    if opts.codec!='h264' and opts.encoder:
        p.error('--encoder requires --codec h264')
    if opts.codec=='h264':
        opts.encoder = opts.encoder or 'x264'
    if opts.check_two and not opts.demo:
        p.error('--check-two requires --demo')
    if bool(opts.ir)!=bool(opts.registration) or (opts.ir and not opts.rgb):
        p.error('Use --rgb alone or --rgb, --ir and --registration together')
    if not (opts.limit>=0 and 320<=opts.width<=4096 and 1<=opts.crf<=51 and 1<=opts.icq<=51 and 20<=opts.quality<=100 and
            0<opts.skew_ms<=500 and (opts.fps==0 or 1<=opts.fps<=240)):
        p.error('Invalid stream options')
    return opts


def run(opts,observer=None):
    cv2.setNumThreads(1)
    config = opts.registration or HERE/'sample.json'
    registration = IDENTITY if opts.rgb and not opts.ir else json.loads(config.read_text(encoding='utf-8-sig'))
    Fusion(registration,opts.fps or 20)
    mode = 'replay' if opts.replay else 'demo' if opts.demo else 'live'
    folder = HERE/'runs'/(mode+'-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    folder.mkdir(parents=True)
    print('Results:',folder,flush=True)
    replay,truth = None,None
    if opts.replay:
        from replay import Replay
        base = HERE.parent/'stable-results-10796-29343'
        replay = Replay(base)
        opts.rgb,opts.ir = [str(base/('stable_'+name+'.mp4')) for name in ('visible','infrared')]
    if opts.demo:
        choices = [HERE/'samples',*sorted((HERE/'runs').glob('demo-*/samples'),reverse=True)]
        truth = next((d for d in choices if all((d/name).is_file() for name in SAMPLES)),folder/'samples')
        opts.rgb,opts.ir = [str(truth/name) for name in SAMPLES[:2]]
    status = 'failed'
    metrics = None
    try:
        hooks = {}
        if observer:
            observer.opening(folder)
            hooks = dict(cancel=observer.cancel,notify=observer.stage.emit)
        with connect(folder,replay,**hooks) as sock:
            if observer:
                observer.stage.emit('source')
            if opts.demo and not truth.exists():
                fetch(sock,truth)
            with closing(PairSource(opts.rgb,opts.ir,opts.fps,opts.skew_ms,opts.unpaced)) as source:
                run = dict(mode=mode,registration=registration,nominal_fps=source.fps,unpaced=opts.unpaced,
                           codec=opts.codec,encoder=opts.encoder,crf=opts.crf,icq=opts.icq,record=opts.record,
                           samples=str(truth) if truth else None,return_mode=opts.return_mode,single=source.single,
                           live=source.live,max_skew=opts.skew_ms,width=opts.width,quality=opts.quality)
                (folder/'run.json').write_text(json.dumps(run,indent=2))
                metrics = Metrics(folder,opts.replay,truth)
                status = stream(sock,source,registration,metrics,opts,again=opts.check_two,observer=observer)
            if opts.check_two and status=='complete':
                from dual_demo import TwoSubjects,cropped_registration
                metrics.finish(source.discard,status)
                metrics = None
                status = 'failed'
                print('Starting synthetic two-subject validation',flush=True)
                sub = folder/'synthetic'
                sub.mkdir()
                paired = cropped_registration(registration)
                (sub/'run.json').write_text(json.dumps(dict(run,registration=paired,nominal_fps=20),indent=2))
                with closing(TwoSubjects(truth,opts.unpaced)) as source:
                    metrics = Metrics(sub,False,source)
                    status = stream(sock,source,paired,metrics,opts,observer=observer)
    except BaseException as e:
        status = 'failed'
        (folder/'error.txt').write_text(type(e).__name__+': '+str(e),encoding='utf8')
        raise
    finally:
        if metrics:
            metrics.finish(source.discard,status)
    print('Results:',folder,flush=True)
    return status,folder


if __name__=='__main__':
    run(arguments())
