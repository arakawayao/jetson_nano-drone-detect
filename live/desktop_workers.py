"""Desktop tasks. Qt never owns an encoder, camera or SSH connection."""
import csv
import json
import threading
import time
from collections import deque
from datetime import datetime

import cv2
from PyQt6.QtCore import QThread, pyqtSignal, pyqtSlot

from link import HERE
from nx_stream import CLIPS, NX_KEYS, run_local
from server import arguments, run

RUNS = HERE/'runs'
TREND_KEYS = ('pairs_fps','host_ms','rtt_ms','encode_ms')
CODECS = {'x264':'并行 x264','x264-ref':'原版 x264','qsv':'Intel QSV','jpeg':'JPEG'}


def recordings():
    clips = []
    for pattern in ('*/preview.mp4','*/*/preview.mp4'):
        for video in RUNS.glob(pattern):
            root = video.parent
            try:
                cfg = json.loads((root/'run.json').read_text())
                result = json.loads((root/'summary.json').read_text())
                if result['status'] not in ('complete','stopped') or not result['pairs']:
                    continue
                if not all((root/name).is_file() for name in ('timing.csv','tracks.jsonl')):
                    continue
                when = video.stat().st_mtime
                codec = cfg.get('encoder') or ('x264-ref' if cfg.get('codec')=='h264' else 'jpeg')
                scene = ('NX '+CLIPS[cfg['clip']] if cfg.get('mode')=='board' else
                         '多机 %02d'%cfg['swarm'] if cfg.get('swarm') else
                         '离线验证' if cfg.get('mode')=='replay' else
                         '合成双目标' if root.name=='synthetic' else '单路' if cfg.get('single') else '双光')
                name = '%s   %s'%(datetime.fromtimestamp(when).strftime('%m/%d %H:%M:%S'),scene)
                if cfg.get('mode')!='board':
                    name += '   '+CODECS.get(codec,codec)
                clips.append((when,root,name))
            except (OSError,ValueError,TypeError,KeyError):
                continue
    return sorted(clips,key=lambda entry:(entry[1].name!='trace-only',entry[0]),reverse=True)


class Job(QThread):
    failed = pyqtSignal(str)
    stage = pyqtSignal(str)
    opened = pyqtSignal(object,float,int)

    def __init__(self):
        super().__init__()
        self.cancel = threading.Event()
        self.latest = deque(maxlen=1)
        self.outcome = None

    def present(self,frame,row,tracks):
        # Do not queue large video frames on the GUI event loop.
        self.latest.append((frame,row,tracks))

    def run(self):
        try:
            self.execute()
        except Exception as exc:
            if not self.cancel.is_set():
                self.failed.emit(str(exc) or type(exc).__name__)


class Index(QThread):
    def run(self):
        self.clips = recordings()


class Inference(Job):
    def __init__(self,argv,board=None):
        super().__init__()
        self.argv = argv
        self.board = board
        self.report = None
        self.source_stop = None
        self.folder = None

    def opening(self,folder):
        self.folder = folder
        self.stage.emit('local' if '--replay' in self.argv else 'ssh')

    def ready(self,source,folder):
        self.source_stop = source.stop
        if self.cancel.is_set():
            source.stop.set()
        self.opened.emit(folder,source.fps,0)

    @pyqtSlot()
    def stop(self):
        self.cancel.set()
        if self.source_stop is not None:
            self.source_stop.set()

    def execute(self):
        try:
            if self.board:
                self.outcome,self.folder = run_local(self,**self.board)
            else:
                self.outcome,self.folder = run(arguments(self.argv),self)
        except InterruptedError:
            if not self.cancel.is_set():
                raise
            self.outcome = 'stopped'
        except SystemExit as exc:
            raise ValueError('输入源或编码参数无效') from exc


class Playback(Job):
    """Read preview + matching metrics on a worker; no connection to the NX."""
    def __init__(self,folder,poster=False):
        super().__init__()
        self.folder = folder
        self.poster = poster
        self.wake = threading.Condition()
        self.seek = None
        self.playing = False
        self.trends = []

    @pyqtSlot(int,bool)
    def control(self,index,playing):
        with self.wake:
            if index>=0:
                self.seek = index
            self.playing = playing
            self.wake.notify_all()

    @pyqtSlot()
    def stop(self):
        self.cancel.set()
        with self.wake:
            self.wake.notify_all()

    def execute(self):
        root = self.folder
        self.report = json.loads((root/'summary.json').read_text())
        count = int(self.report['pairs'])
        cap = cv2.VideoCapture(str(root/'preview.mp4'))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not 1<=fps<=240 or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=count:
                raise ValueError('录像与统计帧数不符，或视频无法解码')
            with (root/'timing.csv').open('rb') as times, (root/'tracks.jsonl').open('rb') as boxes:
                keys = next(csv.reader([times.readline().decode('utf-8-sig')]))
                trends = NX_KEYS if 'nx_fps' in keys else TREND_KEYS
                offsets = []
                for _ in range(count):
                    if self.cancel.is_set():
                        return
                    offsets.append((times.tell(),boxes.tell()))
                    line = times.readline()
                    if not line or not boxes.readline():
                        raise ValueError('录像日志不完整')
                    fields = dict(zip(keys,next(csv.reader([line.decode()]))))
                    self.trends.append(tuple(float(fields[k] or 0) for k in trends))
                self.opened.emit(root,fps,count)
                pos = count-1 if self.poster else 0
                cursor = 0
                while not self.cancel.is_set():
                    started = time.monotonic()
                    if pos!=cursor and not cap.set(cv2.CAP_PROP_POS_FRAMES,pos):
                        raise ValueError('视频定位失败')
                    ok,view = cap.read()
                    if not ok or view.shape[:2] not in ((532,1308),(836,1308)):
                        raise ValueError('录像格式不兼容或视频损坏')
                    times.seek(offsets[pos][0])
                    boxes.seek(offsets[pos][1])
                    fields = next(csv.reader([times.readline().decode()]))
                    row = {k:v if k=='codec' else float(v) if v else None for k,v in zip(keys,fields)}
                    record = json.loads(boxes.readline())
                    if pos!=row['seq'] or pos!=record['seq']:
                        raise ValueError('录像和检测结果帧号不一致')
                    # Original recordings include English metric bars. Use the native Qt readout.
                    self.present(view[58:-42],row,record['tracks'])
                    cursor = pos+1
                    with self.wake:
                        if cursor==count and self.seek is None:
                            self.playing = False
                        while not self.cancel.is_set() and self.seek is None:
                            delay = 1/fps-(time.monotonic()-started) if self.playing else None
                            if delay is not None and delay<=0:
                                break
                            self.wake.wait(delay)
                        if self.seek is not None:
                            pos = min(count-1,self.seek)
                            self.seek = None
                        else:
                            pos = cursor%count
        finally:
            cap.release()
