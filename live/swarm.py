"""Read the original UAVSwarm test sequences. Labels never enter inference."""
import configparser
import csv
import io
import threading
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from fusion import assign, overlap


class Swarm:
    single = True
    live = False

    def __init__(self, archive, number, unpaced=False):
        self.archive = archive
        self.prefix = 'UAVSwarm-dataset-master/test/UAVSwarm-%02d/'%number
        cfg = configparser.ConfigParser()
        cfg.read_string(archive.read(self.prefix+'seqinfo.ini').decode('utf-8-sig'))
        info = cfg['Sequence']
        self.width,self.height = info.getint('imWidth'),info.getint('imHeight')
        self.sizes = [(self.width,self.height)]
        self.fps = info.getfloat('frameRate')
        self.length = info.getint('seqLength')
        self.unpaced = unpaced
        self.stop = threading.Event()
        self.discard = [0,0]
        self.labels = defaultdict(list)
        self.stats = Counter(tp=0,fp=0,fn=0,id_changes=0,multi_hits=0,all_hits=0)
        self.last = {}
        with archive.open(self.prefix+'gt/gt.txt') as f:
            for row in csv.reader(io.TextIOWrapper(f,encoding='utf-8-sig')):
                if not row or float(row[6])!=1:
                    continue
                seq,uid = int(row[0])-1,int(row[1])
                box = [float(x)/s for x,s in zip(row[2:6],(self.width,self.height)*2)]
                self.labels[seq].append((uid,box))

    def frames(self,limit):
        start = time.perf_counter()
        for seq in range(min(self.length,limit or self.length)):
            if self.stop.is_set():
                break
            if not self.unpaced:
                time.sleep(max(0,start+seq/self.fps-time.perf_counter()))
            taken = time.perf_counter()
            data = self.archive.read(self.prefix+'img1/%06d.jpg'%(seq+1))
            im = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if im is None or im.shape[:2]!=(self.height,self.width):
                raise ValueError('UAVSwarm source dimensions mismatch')
            yield seq,taken,0,im,None

    def match(self,seq,tracks):
        truth = self.labels[seq]
        # Prioritize match count, then maximize IoU among maximum-cardinality matches.
        def cost(a,b):
            v = overlap(a,b)
            return (1-v)/(len(truth)+1) if v>=.5 else 2.
        return assign([[cost(b,t['rgb']) for t in tracks] for _,b in truth],len(tracks))

    def step(self,seq,tracks):
        truth = self.labels[seq]
        pairs = self.match(seq,tracks)
        hits = len(pairs)
        self.stats.update(tp=hits,fp=len(tracks)-hits,fn=len(truth)-hits,
                          multi_hits=int(hits>=2),all_hits=int(hits==len(truth) and hits>=2))
        for i,j in pairs.items():
            uid,tid = truth[i][0],tracks[j]['id']
            self.stats['id_changes'] += int(self.last.get(uid,tid)!=tid)
            self.last[uid] = tid

    def close(self):
        self.stop.set()
