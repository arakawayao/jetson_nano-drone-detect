import csv
import json
import math
import time
from collections import Counter, deque

import cv2


def percentile(data, q):
    return sorted(data)[math.ceil(q*len(data))-1]


def iou(b, gt):
    x,y,w,h = b
    l,t,u,v = gt
    area = max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
    return area/max(1e-9,w*h+u*v-area)


class Quality:
    # Only for the single-drone annotated demo. No projected-only boxes counted.
    def __init__(self, folder):
        self.labels = {key:json.loads((folder/(name+'.json')).read_text(encoding='utf8'))
                       for key,name in [('rgb','visible'),('ir','infrared')]}
        self.stats = {key:Counter(tp=0,fp=0,fn=0,id_changes=0) for key in ['rgb','ir','any']}
        self.last = {}

    def step(self, seq, tracks):
        hits = {}
        n = Counter()
        exists = {}
        for key,w,h in [('rgb',1920,1080),('ir',640,512)]:
            labels = self.labels[key]
            exists[key] = bool(labels['exist'][seq])
            for t in tracks:
                if t[key] is None:
                    continue
                n[key] += 1
                if exists[key]:
                    b = [a*s for a,s in zip(t[key],(w,h,w,h))]
                    ov = iou(b,labels['gt_rect'][seq])
                    if ov>=.5 and ov>hits.get(key,(0,0))[0]:
                        hits[key] = ov,t['id']
        exists['any'] = any(exists.values())
        n['any'] = len(tracks)
        if hits:
            hits['any'] = max(hits.values())
        for k,st in self.stats.items():
            st['tp'] += k in hits
            st['fn'] += int(exists[k] and k not in hits)
            st['fp'] += n[k]-int(k in hits)
            if k in hits:
                uid = hits[k][1]
                st['id_changes'] += int(self.last.get(k,uid)!=uid)
                self.last[k] = uid


class Metrics:
    def __init__(self, folder, replay, truth):
        self.folder = folder
        self.replay = replay
        self.truth = Quality(truth) if truth and not hasattr(truth,'step') else truth
        self.frames = (folder/'timing.csv').open('x',newline='')
        self.boxes = (folder/'tracks.jsonl').open('x')
        self.csv = None
        self.window = deque(maxlen=60)
        self.count = 0
        self.started = None
        self.events = Counter()
        self.times = {}
        self.last = None

    def record(self, frame, meta, info, arrival, decoded, down, wire_bytes, single):
        seq = meta['seq']
        if seq!=self.count:
            raise ValueError('Missing or reordered result')
        taken,sent,skew,up,discard,encode_ms = info
        if not self.count:
            self.started = taken
        self.count += 1
        self.last = decoded
        self.window.append(decoded)
        fps = (len(self.window)-1)/max(1e-8,decoded-self.window[0])
        row = dict(seq=seq,codec=meta['codec'],pairs_fps=fps,skew_ms=skew,upload_bytes=up,return_bytes=down,
                   result_bytes=wire_bytes,encode_ms=encode_ms,render_ms=1000*(decoded-arrival),
                   pre_send_ms=1000*(sent-taken),rtt_ms=1000*(arrival-sent),
                   host_ms=1000*(decoded-taken),discard_rgb=discard[0],discard_ir=discard[1])
        for k in ('gpu_v','gpu_i','detect_ms','fusion_ms','preview_ms','node_ms','decode_ms'):
            row[k] = meta[k]
        for k in ('rtt_ms','host_ms','node_ms','skew_ms','gpu_v','gpu_i','fusion_ms',
                  'pre_send_ms','encode_ms','render_ms','preview_ms','detect_ms','decode_ms','result_bytes','upload_bytes'):
            if row[k] is not None:
                self.times.setdefault(k,deque(maxlen=100000)).append(row[k])
        if self.csv is None:
            self.csv = csv.DictWriter(self.frames,fieldnames=list(row))
            self.csv.writeheader()
        self.csv.writerow(row)
        self.last_row = row
        tracks = meta['tracks']
        self.boxes.write(json.dumps({k:meta[k] for k in ('seq','tracks','raw_rgb','raw_ir')})+'\n')
        if self.truth:
            self.truth.step(seq,tracks)
        self.events.update(t['source'] for t in tracks)
        self.events['empty_pairs'] += not tracks
        self.events['multi_pairs'] += len(tracks)>1
        if self.count%100==0:
            self.frames.flush()
            self.boxes.flush()
            print('Pairs %d  %.2f FPS  RTT %.1f ms  host %.1f ms' %
                  (self.count,fps,row['rtt_ms'],row['host_ms']),flush=True)
        view = cv2.copyMakeBorder(frame,58,42,0,0,cv2.BORDER_CONSTANT,value=(28,25,22))
        def text(s,x,y,color=(216,222,226),size=.57):
            cv2.putText(view,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
        primary = (138,235,114)
        accent = (70,197,255)
        text('CSV REPLAY' if self.replay else 'XAVIER NX',18,36,accent if self.replay else primary,.72)
        text(('%.1f' % fps if len(self.window)>1 else '--')+(' FPS' if single else ' pairs/s'),198,36,primary,.70)
        text('RTT  %.1f ms'%row['rtt_ms'],412,36)
        text('Host  %.1f ms'%row['host_ms'],595,36)
        gpu = 'GPU  n/a' if self.replay else 'GPU  %.1f + %.1f ms'%(meta['gpu_v'],meta['gpu_i'])
        if single:
            gpu = 'GPU  %.1f ms'%meta['gpu_v']
        text(gpu,792,36)
        text('Frame  %06d'%seq,1102,36)
        if single:
            text('RGB    Tracks  %d'%len(tracks),18,822,accent)
            text('ID  '+(', '.join(str(t['id']) for t in tracks[:12]) or '--'),245,822)
            text('Return  %.1f KiB'%(wire_bytes/1024),884,822)
            text('Drop  %d'%discard[0],1120,822)
            return view
        text('RGB',18,518)
        text('IR',780,518)
        text('RGB+IR  %d'%sum(t['source']=='RGB+IR' for t in tracks),105,518,primary)
        text('One view  %d'%sum(t['source']!='RGB+IR' for t in tracks),260,518,accent)
        text('ID  '+(', '.join(str(t['id']) for t in tracks[:7]) or '--'),414,518)
        text('Skew  %.1f ms'%skew,875,518)
        text('Drop  %d / %d'%tuple(discard),1080,518)
        return view

    def finish(self, discard, status):
        self.frames.close()
        self.boxes.close()
        result = dict(mode='CSV loopback' if self.replay else 'NX TensorRT',status=status,
                      pairs=self.count,discard=discard,events=self.events)
        if hasattr(self,'encoder_open_ms'):
            result['encoder_open_ms'] = self.encoder_open_ms
        if self.count:
            result.update(elapsed_s=self.last-self.started,pairs_fps=self.count/(self.last-self.started))
            result['timings'] = {k:dict(count=len(v),mean=sum(v)/len(v),p50=percentile(v,.5),
                                      p95=percentile(v,.95),p99=percentile(v,.99)) for k,v in self.times.items()}
        if self.truth:
            result['quality'] = self.truth.stats
        (self.folder/'summary.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
