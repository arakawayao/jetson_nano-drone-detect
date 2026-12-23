"""Exercise the real uplink encoders locally; no NX, SSH, or inference involved."""
import argparse
import datetime
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fractions import Fraction
from statistics import mean

import av
import cv2

from h264 import ENCODERS, H264
from link import HERE
from metrics import percentile
from sources import PairSource
from wire import SAMPLES


def nvenc():
    c = av.CodecContext.create('h264_nvenc','w')
    c.width,c.height = 960,540
    c.time_base,c.framerate = Fraction(1,20),Fraction(20,1)
    c.pix_fmt = 'nv12'
    c.max_b_frames = 0
    c.options = {'preset':'p1','tune':'ull','zerolatency':'1'}
    c.open()
    frame = av.VideoFrame(960,540,'nv12')
    for plane,value in zip(frame.planes,[16,128]):
        plane.update(bytes([value])*plane.buffer_size)
    for i in range(4):
        frame.pts = i
        packet, = c.encode(frame)
        if packet.pts!=i or packet.dts!=i:
            raise ValueError('NVENC reordered frames')
    if c.encode(None):
        raise ValueError('NVENC buffered frames')
    return dict(immediate_packets=4)


def verify(encoders,times,packets):
    shapes = []
    for idx,encoder in enumerate(encoders):
        encoder.finish()
        shape = (encoder.ctx.width,encoder.ctx.height)
        shapes.append(shape)
        decoder = av.CodecContext.create('h264','r')
        for pair in packets:
            im, = decoder.decode(av.Packet(pair[idx]))
            if (im.width,im.height)!=shape or im.pict_type==av.video.frame.PictureType.B:
                raise ValueError('Unexpected decoded size or B frame')
        if decoder.decode(None):
            raise ValueError('Delayed decoded frames')
    warm = times[10:]
    return dict(pairs=len(times),shapes=shapes,first_ms=times[0],all_mean_ms=mean(times),
                after10_mean_ms=mean(warm),after10_p95_ms=percentile(warm,.95),
                bytes_per_pair=mean(len(a)+len(b) for a,b in packets))


def error(exc):
    cause = exc.__cause__ or exc
    return dict(error=str(exc),detail=str(getattr(cause,'log',None) or cause))


def compare(source,count):
    report,groups = {},{}
    times = {k:[] for k in ENCODERS}
    packets = {k:[] for k in ENCODERS}
    # Capture oneVPL's implementation during initialization, outside frame timing.
    av.logging.set_level(av.logging.VERBOSE)
    for name in ('nvenc',*ENCODERS):
        with av.logging.Capture(local=False) as logs:
            start = time.perf_counter()
            try:
                if name=='nvenc':
                    report[name] = nvenc()
                else:
                    group = [H264(source.fps,w,15,name,10) for w in (960,800)]
                    for e,size in zip(group,source.sizes):
                        e.prepare(*size)
                    groups[name] = group
                    report[name] = dict(open_ms=(time.perf_counter()-start)*1000)
            except Exception as exc:
                report[name] = error(exc)
        detail = [msg.strip() for _,tag,msg in logs if tag in ('h264_nvenc','h264_qsv')]
        if detail:
            report[name]['driver'] = list(dict.fromkeys(detail))[:50]
    av.logging.set_level(av.logging.ERROR)
    with ThreadPoolExecutor(1) as pool:
        for seq,_,_,a,b in source.frames(count):
            # Rotate order per pair so power-state changes affect all modes equally.
            names = list(groups)
            if not names:
                break
            offset = seq%len(names)
            for name in names[offset:]+names[:offset]:
                left,right = groups[name]
                start = time.perf_counter()
                try:
                    ir = pool.submit(right.encode,b)
                    packets[name].append((left.encode(a),ir.result()))
                    times[name].append((time.perf_counter()-start)*1000)
                except Exception as exc:
                    report[name].update(error(exc))
                    del groups[name]
    for name,group in groups.items():
        try:
            if len(times[name])!=count:
                raise ValueError('Incomplete paired input')
            report[name].update(verify(group,times[name],packets[name]))
        except Exception as exc:
            report[name].update(error(exc))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pairs',type=int,default=300)
    opts = p.parse_args()
    if opts.pairs<=10:
        p.error('Use at least 11 pairs')
    cv2.setNumThreads(1)
    samples = next((d for d in [HERE/'samples',*sorted((HERE/'runs').glob('demo-*/samples'))]
                    if all((d/n).is_file() for n in SAMPLES[:2])),None)
    if not samples:
        p.error('No paired sample files; run run.cmd --demo first')
    paths = [str(samples/n) for n in SAMPLES[:2]]
    root = HERE/'runs'/('winenc-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    root.mkdir(parents=True)
    print(root,flush=True)
    with closing(PairSource(*paths,0,25,True)) as source:
        report = compare(source,opts.pairs)
    for name,result in report.items():
        print(name,{k:v for k,v in result.items() if k!='driver'},flush=True)
    report.update(av=av.__version__,samples=paths,crf=15,icq=10,order='rotate per pair')
    (root/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    if any('error' in report[key] for key in ('x264-ref','x264')):
        raise SystemExit('Software encoder self-test failed')


if __name__=='__main__':
    main()
