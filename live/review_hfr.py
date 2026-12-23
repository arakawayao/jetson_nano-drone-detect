"""Validate the known ground-truth positions and render a full-rate review from NX logs."""
import json
import sys
import zipfile
from fractions import Fraction
from pathlib import Path

import av
import cv2

from nx_stream import HFR,RUNS,digest
from swarm import Swarm


def review(root):
    config = json.loads((root/'run.json').read_text())
    if config['clip']!='hfr' or [digest(HFR)]!=config['sha256']:
        raise ValueError('Source mismatch')
    rows = [json.loads(line) for line in (root/'nx_frames.jsonl').read_text().splitlines()]
    if [r['source_seq'] for r in rows]!=list(range(3520)):
        raise ValueError('Incomplete or unordered source frames')
    with zipfile.ZipFile(RUNS/'UAVSwarm-master.zip') as archive:
        truth = Swarm(archive,48,True)
        missed = []
        for i in range(truth.length):
            tracks = rows[4*i]['tracks']
            truth.step(i,tracks)
            if len(truth.match(i,tracks))!=len(truth.labels[i]):
                missed.append(4*i+1)
    stats = dict(truth.stats,source='UAVSwarm-48',iou=.5,labelled_frames=truth.length,
                 unmatched_source_frames_1_based=missed,rendered=len(rows),
                 same_id_set=all(sorted(t['id'] for t in r['tracks'])==[1,2,3] for r in rows))
    print(stats,flush=True)
    out = root/'annotated_120.mp4'
    with av.open(str(HFR)) as src,av.open(str(out),'w') as dst:
        stream = dst.add_stream('libx264',rate=120)
        stream.width,stream.height = 960,448
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf':'16','preset':'veryfast','g':'120','bf':'0'}
        for seq,im in enumerate(src.decode(video=0)):
            frame = im.to_ndarray(format='bgr24')
            row = rows[seq]
            for track in row['tracks']:
                x,y,w,h = [round(a*b) for a,b in zip(track['rgb'],(960,448,960,448))]
                ink = [(98,224,255),(226,241,80),(126,247,135)][(track['id']-1)%3]
                cv2.rectangle(frame,(x,y),(x+w,y+h),ink,2)
                text = '#%d  %d%%'%(track['id'],round(track['score']*100))
                for color,thickness in [((31,34,36),3),(ink,1)]:
                    cv2.putText(frame,text,(x,max(16,y-6)),0,.48,color,thickness,cv2.LINE_AA)
            cv2.rectangle(frame,(0,0),(959,26),(29,39,40),-1)
            info = 'NX LOCAL   |   120 Hz interpolated   |   %04d / 3520   |   NX %.1f FPS   |   GPU %.2f ms   |   %d tracks'%(
                seq+1,row['nx_fps'],row['gpu_ms'],len(row['tracks']))
            cv2.putText(frame,info,(12,18),0,.49,(221,243,240),1,cv2.LINE_AA)
            annotated = av.VideoFrame.from_ndarray(frame,format='bgr24')
            annotated.pts,annotated.time_base = seq,Fraction(1,120)
            for packet in stream.encode(annotated):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)
    with av.open(str(out)) as check:
        for seq,frame in enumerate(check.decode(video=0)):
            if frame.pts*frame.time_base!=Fraction(seq,120):
                raise ValueError('Preview timestamp mismatch')
            if seq==360:
                cv2.imencode('.jpg',frame.to_ndarray(format='bgr24'))[1].tofile(root/'annotated.jpg')
        if seq+1!=len(rows) or check.streams.video[0].average_rate!=120:
            raise ValueError('Output length/rate mismatch')
    (root/'quality.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    review(Path(sys.argv[1]))
