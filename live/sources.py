import queue
import threading
import time
from pathlib import Path

import cv2

clock = time.perf_counter


class PairSource:
    def __init__(self, left, right, fps, skew_ms, unpaced=False):
        self.single = right is None
        names = (left,) if self.single else (left,right)
        self.live = all('://' in p or p.isdecimal() for p in names)
        if not self.live and not all(Path(p).is_file() for p in names):
            raise ValueError('Supply existing files or live inputs')
        self.caps = []
        self.stop = threading.Event()
        self.skew_ms = skew_ms
        self.unpaced = unpaced
        self.discard = [0,0]
        self.buffers = [queue.Queue(2),queue.Queue(2)]
        self.workers = []
        try:
            for name in names:
                cap = cv2.VideoCapture(int(name) if name.isdecimal() else name)
                if not cap.isOpened():
                    raise RuntimeError('Video input did not open')
                self.caps.append(cap)
            rates = [c.get(cv2.CAP_PROP_FPS) for c in self.caps]
            self.sizes = [(int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                          for c in self.caps]
            if not self.single and not self.live and (abs(rates[0]-rates[1]) > .01 or
                   self.caps[0].get(cv2.CAP_PROP_FRAME_COUNT) != self.caps[1].get(cv2.CAP_PROP_FRAME_COUNT)):
                raise ValueError('File rates and frame counts must match')
            self.fps = fps or rates[0]
            if not 1 <= self.fps <= 240:
                raise ValueError('Specify --fps for this stream')
        except Exception:
            self.close()
            raise

    def _read(self, k):
        cap,q = self.caps[k],self.buffers[k]
        try:
            while not self.stop.is_set():
                ok, image = cap.read()
                item = (clock(),image if ok else None)
                if q.full():
                    try:
                        q.get_nowait()
                        self.discard[k] += 1
                    except queue.Empty:
                        pass
                q.put_nowait(item)
                if not ok:
                    return
        finally:
            cap.release()

    def frames(self, limit):
        if self.live:
            for k in range(len(self.caps)):
                worker = threading.Thread(target=self._read,args=(k,),daemon=True)
                self.workers.append(worker)
                worker.start()
        start = clock()
        seq = 0
        while not self.stop.is_set() and (not limit or seq < limit):
            if self.live:
                pair = [None,None]
                deadline = clock()+8
                while True:
                    for k in range(len(self.caps)):
                        if pair[k] is None:
                            try:
                                pair[k] = self.buffers[k].get(timeout=max(0,deadline-clock()))
                            except queue.Empty:
                                raise TimeoutError('No synchronized input. Check streams and --skew-ms')
                            if pair[k][1] is None:
                                raise EOFError('Camera stream ended')
                    skew = 0 if self.single else 1000*(pair[0][0]-pair[1][0])
                    if abs(skew) <= self.skew_ms:
                        break
                    if clock() > deadline:
                        raise TimeoutError('Capture timestamps differ too much')
                    k = int(skew>0)
                    pair[k] = None
                    self.discard[k] += 1
                taken = min(x[0] for x in pair if x is not None)
                a,b = pair[0][1],None if self.single else pair[1][1]
            else:
                if not self.unpaced:
                    time.sleep(max(0,start+seq/self.fps-clock()))
                taken = clock()
                ok,a = self.caps[0].read()
                good,b = (ok,None) if self.single else self.caps[1].read()
                if ok != good:
                    raise EOFError('One file ended earlier than its partner')
                if not ok:
                    if seq < int(self.caps[0].get(cv2.CAP_PROP_FRAME_COUNT)):
                        raise EOFError('Unexpected file decoding failure')
                    break
                skew = 0 if self.single else self.caps[0].get(cv2.CAP_PROP_POS_MSEC)-self.caps[1].get(cv2.CAP_PROP_POS_MSEC)
                if abs(skew)>self.skew_ms:
                    raise ValueError('File timestamps out of sync')
            yield seq,taken,abs(skew),a,b
            seq += 1

    def close(self):
        self.stop.set()
        if not self.workers:
            for cap in self.caps:
                cap.release()
        for worker in self.workers:
            worker.join(1)


def jpeg(image, width, quality):
    h,w = image.shape[:2]
    if w > width:
        image = cv2.resize(image,(width,max(2,round(h*width/w))))
    ok,data = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,quality])
    if not ok:
        raise RuntimeError('Could not encode input')
    return data.tobytes()
