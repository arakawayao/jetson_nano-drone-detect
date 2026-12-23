"""Two synthetic subjects from two fixed time offsets, with transformed labels."""
import json
import time
from collections import Counter

import cv2
import numpy as np
from fusion import assign
from metrics import iou

STARTS = (300,450)
COUNT = 300
OFFSET = .3125


def cropped_registration(original):
    cfg = dict(original)
    cfg['osd'] = {}
    for key,regions in original.get('osd',{}).items():
        boxes = cfg['osd'][key] = []
        for l,t,r,b in regions:
            left,right = max(0.,l-OFFSET),min(.5,r-OFFSET)
            if left<right:
                for shift in (0.,.5):
                    boxes.append([left+shift,t,right+shift,b])
    return cfg


class TwoSubjects:
    fps = 20
    live = False
    sizes = [(1920,1080),(640,512)]

    def __init__(self, root, unpaced):
        import threading
        self.stop = threading.Event()
        self.discard = [0,0]
        self.unpaced = unpaced
        self.caps = []
        self.labels = {}
        self.stats = Counter(tp=0,fp=0,fn=0,id_changes=0,both=0,pairs=0,swapped_views=0)
        self.last = {}
        try:
            for key,name,w,h in [('rgb','visible',1920,1080),('ir','infrared',640,512)]:
                gt = json.loads((root/(name+'.json')).read_text())
                for side,start in enumerate(STARTS):
                    cap = cv2.VideoCapture(str(root/(name+'_h264.mp4')))
                    self.caps.append(cap)
                    if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
                        raise RuntimeError('Could not seek to paired demo')
                    rects = []
                    for j in range(start,start+COUNT):
                        x,y,b,d = gt['gt_rect'][j]
                        if not gt['exist'][j] or x<w*OFFSET or x+b>w*(OFFSET+.5):
                            raise ValueError('Cropped GT in synthetic pair')
                        rects.append([x/w-OFFSET+side*.5,y/h,b/w,d/h])
                    self.labels[key,side] = rects
        except Exception:
            self.close()
            raise

    def frames(self, limit):
        start = time.perf_counter()
        for k in range(min(limit or COUNT,COUNT)):
            if self.stop.is_set():
                break
            if not self.unpaced:
                time.sleep(max(0,start+k/self.fps-time.perf_counter()))
            taken = time.perf_counter()
            crops = []
            for cap in self.caps:
                ok,im = cap.read()
                if not ok:
                    raise EOFError('Synthetic pair read failed')
                w = im.shape[1]
                x = round(w*OFFSET)
                crops.append(im[:,x:x+w//2])
            yield k,taken,0.,np.hstack(crops[:2]),np.hstack(crops[2:])

    def close(self):
        self.stop.set()
        for cap in self.caps:
            cap.release()

    def step(self,seq,tracks):
        def distance(side,t):
            ov = max(iou(t[key][:4],self.labels[key,side][seq]) if t[key] else 0 for key in ('rgb','ir'))
            return .5*(1-ov) if ov>=.5 else 2.
        costs = [[distance(s,t) for t in tracks] for s in (0,1)]
        matches = assign(costs,len(tracks))
        self.stats.update(tp=len(matches),fp=len(tracks)-len(matches),fn=2-len(matches),
                          both=int(len(matches)==2),pairs=1)
        for side,j in matches.items():
            uid = tracks[j]['id']
            self.stats['id_changes'] += int(self.last.get(side,uid)!=uid)
            self.last[side] = uid
        for t in tracks:
            if t['rgb'] and t['ir']:
                self.stats['swapped_views'] += int((t['rgb'][0]<.5)!=(t['ir'][0]<.5))
