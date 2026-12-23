"""Exercise the desktop on local clips, or an opt-in real NX recording."""
import argparse
import datetime
import json
import time
import traceback

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from desktop import Monitor, application
from desktop_workers import Inference, Playback, RUNS
from metrics import Quality
from verify import check


def verify_window(win,root,nx):
    def wait(condition,timeout=10):
        deadline = time.monotonic()+timeout
        while not condition():
            if win.problem or time.monotonic()>deadline:
                raise RuntimeError(win.message.toolTip() or win.message.text() or 'Window test timed out')
            QTest.qWait(20)

    def capture(name):
        image = win.grab().scaledToWidth(win.width(),Qt.TransformationMode.SmoothTransformation)
        if not image.save(str(root/(name+'.png'))):
            raise RuntimeError('Could not save screenshot')

    wait(lambda:win.indexer is None)
    if win.history.count():
        wait(lambda:win.seq>=0)
        capture('history')
        win.play.click()
        wait(lambda:2<=win.seq<win.total-1)
        win.play.click()
        win.seek(1)
        wait(lambda:win.seq==1)
        for i in range(win.history.count()):
            if win.history.itemData(i).endswith('uav10-x264'):
                win.history.setCurrentIndex(i)
                win.pick()
                wait(lambda:win.folder.name=='uav10-x264' and win.seq==0)
                assert win.tracks.rowCount()>=2
                capture('multi')
                break
    if not nx:
        win.source.setCurrentIndex(win.source.findData('replay'))
        win.choose_source()
    count = 300 if nx else 40
    win.options.numbers['limit'].setValue(count)
    win.rec.setChecked(True)
    win.start.click()
    wait(lambda:isinstance(win.job,Inference) and win.seq>=count//2,280)
    capture('inference')
    folder = win.folder
    wait(lambda:isinstance(win.job,Playback) and win.folder==folder and win.total==count and win.seq==count-1,45)
    capture('result')
    cfg = json.loads((folder/'run.json').read_text())
    report = json.loads((folder/'summary.json').read_text())
    assert report['status']=='complete' and report['pairs']==count and report['discard']==[0,0]
    if nx:
        assert cfg['encoder']=='x264' and cfg['mode']=='demo'
        assert 'NVDEC ready:' in (folder/'nx.log').read_text(errors='replace')
        from pathlib import Path
        check(folder,count,cfg,Quality(Path(cfg['samples'])))
    else:
        assert cfg['mode']=='replay'
        win.options.numbers['limit'].setValue(0)
        win.rec.setChecked(False)
        win.start.click()
        wait(lambda:isinstance(win.job,Inference) and win.seq>=4)
        halted = win.folder
        win.start.click()
        wait(lambda:win.job is None and win.indexer is None)
        assert json.loads((halted/'summary.json').read_text())['status']=='stopped'
    return dict(folder=str(folder),nx=nx,summary=report)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--nx',action='store_true')
    nx = parser.parse_args().nx
    root = RUNS/(('gui-nx-' if nx else 'gui-check-')+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    root.mkdir(parents=True)
    print(root,flush=True)
    app = application()
    win = Monitor()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.show()
    try:
        result = verify_window(win,root,nx)
        (root/'done.json').write_text(json.dumps(result,indent=2))
        print('Desktop checks passed.',flush=True)
    except BaseException:
        (root/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
    finally:
        win.close()
        while win.job or win.indexer:
            QTest.qWait(50)
