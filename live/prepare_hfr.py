"""Build a 120 Hz motion-interpolated stress clip from the existing UAVSwarm-48 archive."""
import hashlib
import json
import zipfile
from fractions import Fraction

import av
import cv2
import numpy as np

from link import HERE
from swarm import Swarm

OUTPUT = HERE/'runs'/'hfr'/'swarm48_120.mp4'
W,H = 960,448


def interpolate(src):
    grid = np.indices((H,W),np.float32)[::-1].transpose(1,2,0).copy()
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    prev = None
    for seq,_,_,im,_ in src.frames(0):
        cur = cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(cur,cv2.COLOR_BGR2GRAY)
        if prev is not None:
            forward = flow.calc(old,gray,None)
            reverse = flow.calc(gray,old,None)
            for t in (.25,.5,.75):
                a = cv2.remap(prev,grid-t*forward,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                b = cv2.remap(cur,grid-(1-t)*reverse,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                yield cv2.addWeighted(a,1-t,b,t,0)
        yield cur
        prev,old = cur,gray
        if seq%50==0:
            print('Interpolating',seq,'/',src.length,flush=True)


def build():
    cv2.setNumThreads(4)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(HERE/'runs'/'UAVSwarm-master.zip') as z:
        src = Swarm(z,48,True)
        if (src.length,src.fps)!=(221,30):
            raise ValueError('Unexpected source')
        frames = [cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,97])[1] for im in interpolate(src)]
    # Avoid duplicate endpoints at both turnarounds. Reuse interpolants, not timestamps.
    sequence = (frames+frames[-2:0:-1])*2
    with av.open(str(OUTPUT),'w') as dest:
        stream = dest.add_stream('libx264',rate=120)
        stream.width,stream.height = W,H
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf':'16','preset':'veryfast','bf':'0','g':'120'}
        for seq,jpeg in enumerate(sequence):
            im = cv2.imdecode(jpeg,cv2.IMREAD_COLOR)
            frame = av.VideoFrame.from_ndarray(im,format='bgr24')
            frame.pts,frame.time_base = seq,Fraction(1,120)
            for packet in stream.encode(frame):
                dest.mux(packet)
        for packet in stream.encode():
            dest.mux(packet)
    prev = None
    repeated = count = 0
    with av.open(str(OUTPUT)) as check:
        stream = check.streams.video[0]
        if stream.codec_context.name!='h264' or stream.average_rate!=120 or stream.has_b_frames:
            raise ValueError('Unexpected stream parameters')
        for frame in check.decode(stream):
            if frame.pts*frame.time_base!=Fraction(count,120):
                raise ValueError('Nonuniform timestamps')
            y = frame.to_ndarray(format='yuv420p')[:H]
            if prev is not None and np.array_equal(y,prev):
                repeated += 1
            if count==361:
                cv2.imencode('.jpg',frame.to_ndarray(format='bgr24'))[1].tofile(OUTPUT.with_suffix('.jpg'))
            prev = y
            count += 1
    if count!=3520 or repeated:
        raise ValueError((count,repeated))
    info = dict(source='UAVSwarm-48',source_fps=30,source_frames=221,
                method='DIS bidirectional optical flow, 4x; two out-and-back cycles',native_hfr=False,
                width=W,height=H,codec='H.264 yuv420p',fps=120,frames=count,duration=count/120,
                identical_adjacent_luma=repeated,bytes=OUTPUT.stat().st_size,
                sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    OUTPUT.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)


if __name__=='__main__':
    build()
