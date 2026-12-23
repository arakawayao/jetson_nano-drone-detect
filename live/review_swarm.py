"""Offline review only. Add per-frame error labels to the measured previews."""
import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from bench import RUNS, SCENES
from swarm import Swarm


def review(root):
    path = root/'swarm-review.mp4'
    if path.exists():
        raise FileExistsError(path)
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),30,(1308,900))
    if not writer.isOpened():
        raise RuntimeError('Cannot open MP4 writer')
    correct,miss,extra = (100,238,109),(244,203,65),(80,85,253)
    count = 0
    try:
        with zipfile.ZipFile(RUNS/'UAVSwarm-master.zip') as z:
            for number in SCENES:
                folder = root/('uav%02d-meta'%number)
                s = Swarm(z,number)
                scale = min(1308/s.width,736/s.height)
                w,h = round(s.width*scale),round(s.height*scale)
                x0,y0 = (1308-w)//2,58+(736-h)//2
                cap = cv2.VideoCapture(str(folder/'preview.mp4'))
                try:
                    with (folder/'tracks.jsonl').open() as f:
                        for seq in range(s.length):
                            ok,image = cap.read()
                            row = json.loads(next(f))
                            if not ok or row['seq']!=seq:
                                raise ValueError('Video and results out of sync')
                            tracks,truth = row['tracks'],s.labels[seq]
                            hits = s.match(seq,tracks)
                            def mark(box,color):
                                x,y,bw,bh = [round(v*r) for v,r in zip(box,(w,h,w,h))]
                                cv2.rectangle(image,(x0+x,y0+y,max(2,bw),max(2,bh)),color,2)
                            for i,t in enumerate(tracks):
                                mark(t['rgb'],correct if i in hits.values() else extra)
                            for i,(_,b) in enumerate(truth):
                                if i not in hits:
                                    mark(b,miss)
                            bar = np.full((64,1308,3),(28,25,22),np.uint8)
                            for x,text,color in [(18,'UAVSwarm-%02d   GT %d'%(number,len(truth)),(226,226,226)),
                                    (334,'Hit %d'%len(hits),correct),(478,'Miss %d'%(len(truth)-len(hits)),miss),
                                    (658,'Unmatched %d'%(len(tracks)-len(hits)),extra),
                                    (953,'IoU >= 0.50   |   Review',(208,208,208))]:
                                cv2.putText(bar,text,(x,40),0,.72,color,2,cv2.LINE_AA)
                            writer.write(np.vstack((image,bar)))
                            count += 1
                finally:
                    cap.release()
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(path))
    try:
        if sum(1 for _ in range(count) if cap.read()[0])!=count or cap.read()[0]:
            raise ValueError('Review video length mismatch')
    finally:
        cap.release()
    print('Reviewed',count,'frames')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    review(p.parse_args().root)
