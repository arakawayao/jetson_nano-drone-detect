"""Run three board-only passes followed by a live Qt pass, using one SSH login."""
import csv
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from desktop import Monitor,application
from desktop_workers import Inference,Playback,RUNS


def test_window(win,root,trace=None):
    def wait(ok,timeout=30):
        deadline = time.monotonic()+timeout
        while not ok():
            if win.problem or time.monotonic()>deadline:
                raise RuntimeError(win.message.toolTip() or win.message.text() or 'Timeout')
            QTest.qWait(10)

    def capture(name):
        image = win.grab().scaledToWidth(win.width(),Qt.TransformationMode.SmoothTransformation)
        if not image.save(str(root/(name+'.png'))):
            raise RuntimeError('Capture failed')

    wait(lambda:win.indexer is None)
    win.source.setCurrentIndex(win.source.findData('nx'))
    win.choose_source()
    win.baseline = not trace
    win.start.click()
    wait(lambda:isinstance(win.job,Inference) and win.job.folder is not None)
    folder = win.job.folder
    (root/'folder.txt').write_text(str(folder),encoding='utf8')
    wait(lambda:win.link.text() in ('已认证','已连接'),260)
    win.showNormal()
    win.raise_()
    win.activateWindow()
    wait(lambda:win.windowHandle().isExposed())
    wait(lambda:win.seq>=100,240)
    capture('inference')
    wait(lambda:win.seq>=200 or not isinstance(win.job,Inference))
    view = win.viewer
    seen = view.painted
    draw_rate = (seen-1)/(view.paints[-1]-view.first_paint) if seen>1 else None
    wait(lambda:isinstance(win.job,Playback) and win.total and win.seq==win.total-1,80)
    capture('playback')
    report = json.loads((folder/'summary.json').read_text())
    runs = json.loads(((trace or folder)/'baseline.json').read_text())
    assert report['nx_frames']==3520 and report['status']=='complete' and report['pairs']==win.total
    assert len(runs)==3 and all(r['nx_frames']==3520 for r in runs)
    with (folder/'nx_frames.jsonl').open() as f:
        full = [json.loads(line) for line in f]
    assert [r['source_seq'] for r in full]==list(range(3520))
    with (folder/'timing.csv').open() as timing,(folder/'tracks.jsonl').open() as boxes:
        preview = list(csv.DictReader(timing))
        rows = [json.loads(line) for line in boxes]
    assert len(rows)==len(preview)==win.total and rows[-1]['source_seq']==3519
    for k,(a,b) in enumerate(zip(preview,rows)):
        assert int(a['seq'])==b['seq']==k and int(a['source_seq'])==b['source_seq']
        assert b['tracks']==full[b['source_seq']]['tracks']
    win.seek(10)
    wait(lambda:win.seq==10)
    win.play.click()
    wait(lambda:win.seq>=16)
    win.play.click()
    return dict(result=report,qt_sample_drawn=seen,qt_sample_fps=draw_rate,trace_only=bool(trace),
                unique_ids=sorted({t['id'] for r in full for t in r['tracks']}),
                board_full=10560/sum(r['seconds'] for r in runs),
                board_steady=10260/sum(3420/r['steady_fps'] for r in runs))


def trace_viewer(win,root,trace):
    """Replay recorded NX metadata at its measured cadence; no inference or SSH."""
    from nx_stream import consume,HFR,digest
    import cv2
    config = json.loads((trace/'run.json').read_text())
    if config['sha256']!=[digest(HFR)]:
        raise ValueError('Wrong video')
    def replay(observer,**options):
        folder = root/'trace-only'
        folder.mkdir()
        observer.folder = folder
        observer.opened.emit(folder,120.,0)
        cap = cv2.VideoCapture(str(HFR))
        end = json.loads((trace/'summary.json').read_text())
        try:
            with (trace/'nx_frames.jsonl').open() as records:
                start = time.perf_counter()
                def read(sock):
                    line = records.readline()
                    if not line:
                        return end,b'',b''
                    frame = json.loads(line)
                    time.sleep(max(0,start+frame['elapsed']-time.perf_counter()))
                    return frame,b'',b''
                with patch('nx_stream.recv',read):
                    observer.report = consume(None,folder,observer,config,[cap])
        finally:
            cap.release()
        observer.report['trace_only'] = True
        (folder/'summary.json').write_text(json.dumps(observer.report,indent=2))
        (folder/'run.json').write_text(json.dumps(dict(config,mode='replay',encoder='NX trace')))
        return 'complete',folder
    with patch('desktop_workers.run_local',replay):
        return test_window(win,root,trace)


if __name__=='__main__':
    root = RUNS/('check-board-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    root.mkdir(parents=True)
    print(root,flush=True)
    app = application()
    win = Monitor()
    try:
        if len(sys.argv)==3 and sys.argv[1]=='--trace':
            win.setWindowTitle('NX 历史数据重放 · 窗口绘制测试')
            data = trace_viewer(win,root,Path(sys.argv[2]))
        else:
            data = test_window(win,root)
        (root/'done.json').write_text(json.dumps(data,indent=2))
        print(data,flush=True)
    except BaseException:
        (root/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
    finally:
        win.close()
        while win.job or win.indexer:
            QTest.qWait(30)
