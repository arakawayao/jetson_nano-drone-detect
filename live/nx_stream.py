"""Windows viewer for board-resident H.264. Only metadata crosses the wire during inference."""
import csv
import json
import tempfile
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2

from link import HERE,connect
from local_node import digest,MEDIA
from server import render
from wire import send,recv,readn

RUNS = HERE/'runs'
HFR = RUNS/'hfr'/'swarm48_120.mp4'
CLIPS = {'hfr':'三机 · 120 FPS 补帧','uav48':'三机 · 30 FPS 原片',
         'uav10':'密集多机 · 30 FPS','visible':'可见光 · 1080p','dual':'双光 · RGB + IR'}
NX_KEYS = ('nx_fps','preview_fps','gpu_ms','fusion_ms')


def mirror(sock,clip,baseline=False,again=False):
    local_hash = digest(HFR) if clip=='hfr' and HFR.exists() else None
    send(sock,dict(op='board',clip=clip,sha256=local_hash,baseline=baseline,again=again))
    meta,_,_ = recv(sock)
    if meta['op']=='install':
        if clip!='hfr' or not local_hash:
            raise FileNotFoundError('请先执行 prepare_hfr.py 生成高帧样片')
        send(sock,dict(op='install'),HFR.read_bytes())
        meta,_,_ = recv(sock)
        meta['installed'] = True
    fps,count,paths = MEDIA[clip]
    if (meta['op']!='media' or meta['fps']!=fps or meta['frames']!=count or
            len(meta['sha256'])!=len(paths) or len(meta['sizes'])!=len(paths)):
        raise ValueError('板端样片信息不符')
    cache = RUNS/'nx-cache'
    cache.mkdir(exist_ok=True)
    candidates = [HERE/'samples',*RUNS.glob('demo-*/samples')]
    files,need = [],[]
    for k,(path,sha,size) in enumerate(zip(paths,meta['sha256'],meta['sizes'])):
        if not 0<size<=512*1024*1024 or len(sha)!=64 or not all(c in '0123456789abcdef' for c in sha):
            raise ValueError('无效的板端文件信息')
        target = cache/(sha+'.mp4')
        sources = [target,HFR] if clip=='hfr' else [target,*(d/path.name for d in candidates)]
        match = next((p for p in sources if p.is_file() and p.stat().st_size==size and digest(p)==sha),None)
        files.append(match or target)
        if not match:
            need.append(k)
    send(sock,dict(op='mirror',need=need))
    for k in need:
        n = meta['sizes'][k]
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            tmp = Path(folder)/'video.part'
            with tmp.open('xb') as f:
                while n:
                    block = readn(sock,min(n,262144))
                    f.write(block)
                    n -= len(block)
            if digest(tmp)!=meta['sha256'][k]:
                raise ValueError('板端视频校验失败')
            tmp.replace(files[k])
    return meta,files


def consume(sock,root,observer,config,caps):
    limit = config['preview_limit']
    recorded = config['record']
    frames = shown = 0
    next_preview = 0.
    stopped = False
    first = last = None
    with ExitStack() as resources:
        def output(file):
            return resources.enter_context((root/file).open('x',encoding='utf8',newline=''))
        full = output('nx_frames.jsonl')
        timing = output('timing.csv')
        boxes = output('tracks.jsonl')
        if recorded:
            size = (1308,532 if len(caps)==2 else 836)
            writer = cv2.VideoWriter(str(root/'preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),limit,size)
            resources.callback(writer.release)
            if not writer.isOpened():
                raise RuntimeError('无法创建预览录像')
        while True:
            msg,a,b = recv(sock)
            if a or b:
                raise ValueError('NX 本地模式只允许推理元数据')
            if msg['op']=='end':
                if frames!=msg['nx_frames'] or (msg['status']=='complete' and frames!=config['frames']):
                    raise ValueError('板端处理帧数与回传数不一致')
                break
            if msg['op']!='tracks' or msg['source_seq']!=frames:
                raise ValueError('板端结果缺帧或乱序')
            if observer.cancel.is_set() and not stopped:
                send(sock,dict(op='stop'))
                stopped = True
            full.write(json.dumps(msg,separators=(',',':'))+'\n')
            frames += 1
            if stopped:
                continue
            if not all(cap.grab() for cap in caps):
                raise RuntimeError('预览视频解码提前结束')
            elapsed = msg['elapsed']
            if elapsed<next_preview and frames!=config['frames']:
                continue
            next_preview = (int(elapsed*limit)+1)/limit
            images = [cap.retrieve()[1] for cap in caps]
            if any(im is None for im in images):
                raise RuntimeError('无法读取对应预览帧')
            tracks = msg['tracks']
            frame = render(images[0],images[1] if len(caps)==2 else None,tracks)
            now = perf_counter()
            if not shown:
                first = now
            last = now
            row = dict(seq=shown,source_seq=frames-1,source_fps=config['fps'],
                       nx_fps=msg['nx_fps'],preview_fps=shown/(now-first) if shown else None,
                       gpu_v=msg['gpu_v'],gpu_i=msg['gpu_i'],gpu_ms=msg['gpu_ms'],
                       fusion_ms=msg['fusion_ms'],elapsed=elapsed)
            if not shown:
                csv_out = csv.DictWriter(timing,fieldnames=list(row))
                csv_out.writeheader()
            csv_out.writerow(row)
            boxes.write(json.dumps(dict(seq=shown,source_seq=frames-1,tracks=tracks))+'\n')
            observer.present(frame,row,tracks)
            if recorded:
                view = cv2.copyMakeBorder(frame,58,42,0,0,cv2.BORDER_CONSTANT,value=(22,27,29))
                title = 'NX LOCAL    |    H.264 / NVDEC     |     %.1f %s     |     GPU %.2f ms     |     Tracking %.2f ms'%(
                    msg['nx_fps'],'pairs/s' if len(caps)==2 else 'FPS',msg['gpu_ms'],msg['fusion_ms'])
                footer = 'Source #%d / %d    |    %d Hz%s    |    %d tracks    |    Preview %d FPS'%(
                    frames,config['frames'],config['fps'],' interpolated' if config['clip']=='hfr' else '',len(tracks),limit)
                for text,y in [(title,37),(footer,view.shape[0]-15)]:
                    cv2.putText(view,text,(23,y),cv2.FONT_HERSHEY_SIMPLEX,.68,(220,241,232),1,cv2.LINE_AA)
                writer.write(view)
            shown += 1
    return dict(msg,pairs=shown,preview_generated_fps=(shown-1)/(last-first) if shown>1 else None,
                video_bytes_during_inference=0)


def session(sock,root,observer,clip,limit,record,baseline=False,again=False):
    observer.stage.emit('sync')
    meta,paths = mirror(sock,clip,baseline,again)
    config = dict(meta,mode='board',clip=clip,single=len(paths)==1,encoder='NVDEC',
                  preview_limit=limit,record=record)
    (root/'run.json').write_text(json.dumps(config,indent=2))
    with ExitStack() as stack:
        caps = []
        for path in paths:
            cap = cv2.VideoCapture(str(path))
            stack.callback(cap.release)
            if (not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=meta['frames'] or
                    abs(cap.get(cv2.CAP_PROP_FPS)-meta['fps'])>.1):
                raise ValueError('样片帧率或帧数与板端不符：'+path.name)
            caps.append(cap)
        send(sock,dict(op='start'))
        if baseline:
            observer.stage.emit('benchmark')
            sock.settimeout(90)
            results = []
            for rep in range(1,4):
                row,_,_ = recv(sock)
                if row['op']!='baseline' or row['rep']!=rep or row['result']['nx_frames']!=meta['frames']:
                    raise ValueError('板端基准测试不完整')
                results.append(row['result'])
                (root/'baseline.json').write_text(json.dumps(results,indent=2))
            sock.settimeout(15)
        observer.opened.emit(root,meta['fps'],0)
        report = consume(sock,root,observer,config,caps)
    (root/'summary.json').write_text(json.dumps(report,indent=2))
    return report


def run_local(observer,clip,limit,record,baseline=False):
    root = RUNS/('nx-view-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    root.mkdir(parents=True)
    observer.opening(root)
    with connect(root,cancel=observer.cancel,notify=observer.stage.emit) as sock:
        observer.report = session(sock,root,observer,clip,limit,record,baseline)
    return observer.report['status'],root
