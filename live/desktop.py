"""Native Windows monitor for the existing Jetson stream server."""
import sys
from collections import deque
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QDesktopServices, QColor, QShortcut, QKeySequence
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QFrame, QHBoxLayout, QVBoxLayout,
    QComboBox, QCheckBox, QHeaderView, QTableWidget, QTableWidgetItem, QAbstractItemView)

from desktop_widgets import (TEAL, LIGHT, ALIGN, Metric, Options, Timeline, Viewer, button,
                             glyph, icon, label)
from desktop_workers import CODECS, RUNS, TREND_KEYS, Index, Inference, Playback
from link import HERE
from nx_stream import CLIPS,NX_KEYS


def band(key,padding=(20,10,20,10),spacing=10):
    box = QFrame()
    box.setObjectName(key)
    row = QHBoxLayout(box)
    row.setContentsMargins(*padding)
    row.setSpacing(spacing)
    return box,row


def divider():
    line = QFrame()
    line.setObjectName('divider')
    line.setFixedWidth(1)
    return line


def stamp(sec):
    return '%02d:%02d'%divmod(int(sec),60)


class Monitor(QMainWindow):
    stopJob = pyqtSignal()
    seekVideo = pyqtSignal(int,bool)

    def __init__(self):
        super().__init__()
        self.setWindowTitle('双光监测台  ·  Jetson Xavier NX')
        self.setWindowIcon(icon('scan-eye',TEAL))
        self.job = self.indexer = self.pending = None
        self.folder = RUNS
        self.closing = self.playing = self.focused = False
        self.total,self.fps,self.seq = 0,20,-1
        self.data = deque(maxlen=60)
        self.options = Options(self)
        base = QWidget()
        self.setCentralWidget(base)
        root = QVBoxLayout(base)
        root.setContentsMargins(0,0,0,0)
        root.setSpacing(0)
        self.header,row = band('header',(22,12,22,12),12)
        root.addWidget(self.header)
        mark = glyph('scan-eye','#ffffff',25)
        mark.setObjectName('brand')
        row.addWidget(mark)
        row.addWidget(label('双光监测台','title'))
        row.addSpacing(6)
        row.addWidget(divider())
        row.addWidget(label('Jetson Xavier NX','device'))
        row.addStretch()
        self.link = label('未连接','muted')
        row.addWidget(glyph('network'))
        row.addWidget(label('169.254.148.100','ip'))
        row.addWidget(self.link)
        row.addSpacing(4)
        folder = button('folder-open','打开当前结果目录')
        folder.clicked.connect(self.open_folder)
        row.addWidget(folder)
        self.start = button('play','启动推理','  启动推理','#ffffff','primary')
        self.start.clicked.connect(self.launch)
        row.addWidget(self.start)

        self.toolbar,row = band('toolbar',(22,10,22,10),12)
        root.addWidget(self.toolbar)
        row.addWidget(label('输入源','caption'))
        self.source = QComboBox()
        for title,mode,key in [('双光样片','demo','layers'),('NX 本地推理','nx','cpu'),('单路输入','single','camera'),
                               ('双光输入','dual','video'),('离线验证','replay','monitor')]:
            self.source.addItem(icon(key),title,mode)
        self.source.activated.connect(self.choose_source)
        row.addWidget(self.source)
        row.addSpacing(8)
        self.input_label = label('上行编码','caption')
        row.addWidget(self.input_label)
        self.codec = QComboBox()
        for key,text in CODECS.items():
            self.codec.addItem(text if key=='jpeg' else 'H.264  ·  '+text,key)
        row.addWidget(self.codec)
        self.settings = button('sliders-horizontal','设置输入路径、配准和编码参数','  参数设置')
        self.settings.clicked.connect(self.configure)
        row.addWidget(self.settings)
        self.clip = QComboBox()
        for key,title in CLIPS.items():
            self.clip.addItem(title,key)
        self.preview_rate = QComboBox()
        for rate in (15,30,60):
            self.preview_rate.addItem('预览 %d FPS'%rate,rate)
        self.preview_rate.setCurrentIndex(1)
        self.preview_rate.setToolTip('仅限制抽样预览与录像；NX 逐帧不限速推理')
        for item in (self.clip,self.preview_rate):
            row.addWidget(item)
            item.hide()
        row.addStretch()
        self.rec = QCheckBox('录制结果')
        self.rec.setChecked(True)
        row.addWidget(self.rec)

        self.bar,row = band('bar',(20,5,20,5),10)
        root.addWidget(self.bar)
        self.state = label('待机','mode')
        row.addWidget(self.state)
        self.history = QComboBox()
        self.history.setObjectName('archive')
        self.history.setToolTip('选择已保存的标注录像')
        self.history.setMaxVisibleItems(14)
        self.history.activated.connect(self.pick)
        row.addWidget(self.history)
        self.message = label('','light')
        row.addWidget(self.message,1)
        self.channels = label('','light')
        row.addWidget(self.channels)
        row.addSpacing(4)
        self.expand = button('maximize','放大画面',color=LIGHT,style='player')
        self.expand.clicked.connect(self.zoom)
        row.addWidget(self.expand)
        self.viewer = Viewer()
        self.viewer.expand.connect(self.zoom)
        root.addWidget(self.viewer,1)
        self.transport,row = band('bar',(16,6,22,6),10)
        root.addWidget(self.transport)
        self.play = button('play','播放 / 暂停',color=LIGHT,style='player')
        self.play.clicked.connect(self.toggle)
        row.addWidget(self.play)
        self.clock = label('00:00','time')
        row.addWidget(self.clock)
        self.slider = Timeline(Qt.Orientation.Horizontal)
        self.slider.jump.connect(self.seek)
        row.addWidget(self.slider,1)
        self.length = label('00:00','time')
        row.addWidget(self.length)
        self.number = label('','time')
        row.addWidget(self.number)

        self.stats,row = band('stats',(22,15,22,14),20)
        root.addWidget(self.stats)
        perf = QVBoxLayout()
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(glyph('activity',TEAL))
        head.addWidget(label('性能监测','section'))
        head.addStretch()
        self.scope = label('','muted')
        head.addWidget(self.scope)
        perf.addLayout(head)
        perf.addSpacing(5)
        charts = QHBoxLayout()
        charts.setSpacing(24)
        self.meters = []
        for text,color,hint in [('处理帧率',TEAL,'最近 60 个结果的滑动速率，双光按帧对统计'),
                ('端到端延迟','#4774cb','从 Windows 取帧开始至标注完成，不含显示与写盘'),
                ('往返延迟','#9972c1','发送至收到结果，包含 NX 处理时间'),
                ('编码耗时','#c1802d','Windows 缩放、格式转换与视频编码耗时')]:
            item = Metric(text,color,hint)
            self.meters.append(item)
            charts.addWidget(item,1)
        perf.addLayout(charts)
        row.addLayout(perf,7)
        row.addWidget(divider())
        detection = QVBoxLayout()
        hd = QHBoxLayout()
        hd.setSpacing(8)
        hd.addWidget(glyph('target',TEAL))
        hd.addWidget(label('当前目标','section'))
        self.count = label('0','accent')
        hd.addWidget(self.count)
        hd.addStretch()
        self.fused = label('','muted')
        hd.addWidget(self.fused)
        detection.addLayout(hd)
        self.tracks = QTableWidget(0,3)
        self.tracks.setHorizontalHeaderLabels(['跟踪 ID','观测来源','置信度'])
        self.tracks.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tracks.horizontalHeader().setDefaultAlignment(ALIGN.AlignCenter)
        self.tracks.verticalHeader().hide()
        self.tracks.verticalHeader().setDefaultSectionSize(27)
        self.tracks.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tracks.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tracks.setShowGrid(False)
        self.tracks.setFixedHeight(106)
        detection.addWidget(self.tracks)
        row.addLayout(detection,3)

        self.foot,row = band('footer',(22,7,22,7),10)
        root.addWidget(self.foot)
        row.addWidget(glyph('cpu',size=15))
        self.gpu = label('GPU  --','muted')
        row.addWidget(self.gpu)
        row.addStretch()
        self.detail = label('','muted')
        row.addWidget(self.detail)
        self.frame_timer = QTimer(self)
        self.frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.frame_timer.timeout.connect(self.drain)
        self.frame_timer.start(16)
        QShortcut(QKeySequence('Esc'),self,activated=lambda:self.zoom() if self.focused else None)
        QShortcut(QKeySequence('F11'),self,activated=self.zoom)
        QShortcut(QKeySequence('Space'),self,activated=self.toggle)
        self.resize(1352,856)
        self.baseline = False
        self.reset_display()
        self.index()

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))

    def zoom(self):
        self.focused = not self.focused
        for w in (self.toolbar,self.header,self.stats,self.foot):
            w.setVisible(not self.focused)
        self.expand.setIcon(icon('minimize' if self.focused else 'maximize',LIGHT))
        self.expand.setToolTip('还原窗口' if self.focused else '放大画面')
        if self.focused:
            self.was_maximized = self.isMaximized()
            self.showFullScreen()
        elif self.was_maximized:
            self.showMaximized()
        else:
            self.showNormal()

    def choose_source(self):
        if self.source.currentData() in ('single','dual') and not self.configure():
            self.source.setCurrentIndex(0)
        local = self.source.currentData()=='replay'
        board = self.source.currentData()=='nx'
        self.input_label.setText('板端视频' if board else '上行编码')
        self.settings.setVisible(not board)
        self.codec.setVisible(not board)
        self.clip.setVisible(board)
        self.preview_rate.setVisible(board)
        self.codec.setEnabled(not local)
        if local:
            self.codec.setCurrentIndex(self.codec.findData('jpeg'))
        elif self.codec.currentData()=='jpeg':
            self.codec.setCurrentIndex(0)

    def configure(self):
        return self.options.configure(self.source.currentData(),self.codec.currentData())

    def index(self):
        if self.indexer is not None:
            return
        self.indexer = Index()
        self.indexer.finished.connect(self.indexed)
        self.indexer.start()

    def indexed(self):
        task,self.indexer = self.indexer,None
        task.deleteLater()
        if self.closing:
            self.close()
            return
        selection = self.folder
        self.history.clear()
        for _,root,title in task.clips:
            self.history.addItem(title,str(root))
        if not task.clips or self.job is not None:
            return
        idx = self.history.findData(str(selection))
        if idx<0 and self.source.currentData()=='nx':
            idx = next((i for i,(_,p,_) in enumerate(task.clips) if p.name.startswith('nx-view-')),0)
        elif idx<0:
            idx = next((i for i,(_,p,_) in enumerate(task.clips[:3]) if p.name=='dual-x264'),0)
        self.history.setCurrentIndex(idx)
        self.history.setVisible(True)
        if self.folder==RUNS or self.folder==task.clips[idx][1]:
            self.pick(poster=True)

    def pick(self,unused=0,poster=False):
        if self.history.currentData():
            self.start_job(Playback(Path(self.history.currentData()),poster))

    def launch(self):
        if isinstance(self.job,Inference):
            self.start.setEnabled(False)
            self.message.setText('正在结束任务并保存结果…')
            self.stopJob.emit()
            return
        if self.source.currentData()=='nx':
            params = dict(clip=self.clip.currentData(),limit=self.preview_rate.currentData(),
                          record=self.rec.isChecked(),baseline=self.baseline)
            self.start_job(Inference([],params))
            return
        args = self.options.arguments(self.source.currentData(),self.codec.currentData(),self.rec.isChecked())
        self.start_job(Inference(args))

    def start_job(self,task):
        if self.job is not None:
            self.pending = task
            self.stopJob.emit()
            return
        self.job = task
        live = isinstance(task,Inference)
        self.reset_display(live and task.board)
        self.toolbar.setEnabled(not live)
        self.history.setVisible(not live)
        self.start.setText('  停止推理' if live else '  启动推理')
        self.start.setIcon(icon('square' if live else 'play','#ffffff'))
        self.start.setToolTip('停止推理' if live else '启动推理')
        self.start.setProperty('active',live)
        self.start.style().polish(self.start)
        self.state.setText('准备中' if live else '录像回放')
        self.scope.setText('实时数据' if live else '历史数据')
        self.stopJob.connect(task.stop)
        if not live:
            self.seekVideo.connect(task.control)
        task.opened.connect(self.ready)
        task.stage.connect(self.stage)
        task.failed.connect(self.error)
        task.finished.connect(self.ended)
        task.start()

    def set_metrics(self,board=False,history=False):
        metrics = [('NX 处理帧率','最近 100 帧的板端吞吐，包含解码、检测和跟踪'),
                   ('预览生成帧率','录制时 Windows 生成预览帧的累计速率') if history else
                   ('窗口绘制帧率','最近一秒 Qt 绘制的新视频帧，不含重复重绘'),
                   ('GPU 耗时','当前源帧的 CUDA 事件计时，双光为两次推理之和'),
                   ('融合与跟踪','当前帧的观测融合和轨迹更新时间')]
        for k,meter in enumerate(self.meters):
            caption,tip = metrics[k] if board else meter.original
            meter.caption.setText(caption)
            meter.setToolTip(tip)
            meter.units.setText('FPS' if k==0 or (board and k==1) else 'ms')

    def reset_display(self,board=False):
        self.set_playing(False)
        self.transport.hide()
        self.viewer.display(None)
        self.data.clear()
        self.tracks.setRowCount(0)
        self.count.setText('0')
        for metric in self.meters:
            metric.show_value(None,[])
        self.set_metrics(board)
        for text in (self.fused,self.gpu,self.detail,self.channels,self.message):
            text.clear()
        self.seq,self.total = -1,0
        self.problem = False
        self.message.setToolTip('')

    def stage(self,key):
        self.message.setText({'ssh':'等待 SSH 登录，请在启动终端输入密码',
            'build':'已认证，正在构建 NX 服务并预热模型…','source':'正在打开输入源和编码器…',
            'sync':'正在核对板端视频与预览缓存…','benchmark':'正在执行三轮纯板端测速…',
            'local':'正在读取本地验证数据…'}[key])
        if key=='build':
            self.link.setText('已认证')

    @pyqtSlot(object,float,int)
    def ready(self,folder,fps,count):
        self.folder,self.fps,self.total = folder,fps,count
        self.message.clear()
        if count:
            if 'nx_frames' in self.job.report:
                self.set_metrics(True,True)
                self.message.setText(self.summary(self.job.report))
            self.transport.show()
            self.slider.setRange(0,count-1)
            self.length.setText(stamp(count/fps))
        else:
            local = self.source.currentData()=='replay'
            self.link.setText('本地' if local else '已连接')
            if self.job.board:
                self.state.setText('NX 本地推理')
                self.scope.setText('不限速  ·  NVDEC')
                self.message.setText(self.clip.currentText()+('     ·     正在录制' if self.rec.isChecked() else ''))
                return
            self.state.setText('离线验证' if local else '实时推理')
            self.message.setText(self.codec.currentText()+('     ·     正在录制' if self.rec.isChecked() else ''))
            if local:
                self.scope.setText('本机回环')

    def set_playing(self,playing):
        self.playing = playing
        self.play.setIcon(icon('pause' if playing else 'play',LIGHT))

    def toggle(self):
        if isinstance(self.job,Playback) and self.total:
            self.set_playing(not self.playing)
            self.seekVideo.emit(0 if self.seq==self.total-1 and self.playing else -1,self.playing)

    def seek(self,pos):
        self.seekVideo.emit(pos,self.playing)

    def drain(self):
        if not self.job or not self.job.latest or (isinstance(self.job,Playback) and not self.total):
            return
        frame,row,tracks = self.job.latest.pop()
        self.viewer.display(frame)
        self.seq = int(row['seq'])
        board = 'nx_fps' in row
        keys = NX_KEYS if board else TREND_KEYS
        if board and not self.total:
            row = dict(row,preview_fps=self.viewer.painted_fps())
        single = frame.shape[0]==736
        source_no = int(row.get('source_seq',self.seq))+1
        self.channels.setText(('可见光  RGB' if single else '可见光  RGB    /    红外  IR')+'      %06d'%source_no)
        if self.total:
            if not self.slider.isSliderDown():
                self.slider.setValue(self.seq)
            self.clock.setText(stamp((self.seq+1)/self.fps))
            self.number.setText('    %d / %d'%(self.seq+1,self.total))
            if self.seq==self.total-1:
                self.set_playing(False)
            series = self.job.trends[max(0,self.seq-59):self.seq+1]
        else:
            self.data.append(tuple(row[k] for k in keys))
            series = self.data
        self.meters[0].units.setText('FPS' if single else '对/秒')
        for i,key in enumerate(keys):
            self.meters[i].show_value(row[key] if i or self.seq else None,[r[i] for r in series if r[i] is not None])
        self.tracks.setRowCount(len(tracks))
        self.count.setText(str(len(tracks)))
        self.fused.setText('' if single else '双光融合  %d'%sum(t['source']=='RGB+IR' for t in tracks))
        for i,t in enumerate(sorted(tracks,key=lambda track:track['id'])):
            source = {'RGB+IR':'双光融合','RGB':'可见光','IR':'红外'}[t['source']]
            for j,text in enumerate(('#%02d'%t['id'],source,'%.1f%%'%(t['score']*100))):
                cell = self.tracks.item(i,j)
                if cell is None:
                    cell = QTableWidgetItem()
                    cell.setTextAlignment(ALIGN.AlignCenter)
                    self.tracks.setItem(i,j,cell)
                cell.setText(text)
                if j==1:
                    cell.setForeground(QColor(TEAL if t['source']=='RGB+IR' else '#aa6715'))
        gpu = '--' if row['gpu_v'] is None else '%.1f ms'%row['gpu_v']
        if not single and row['gpu_i'] is not None:
            gpu += '   /   %.1f ms'%row['gpu_i']
        self.gpu.setText('GPU    '+gpu)
        if board:
            self.detail.setText('源视频  %d FPS      ·      源帧  %d      ·      预览帧  %d      ·      仅回传结果'%(
                row['source_fps'],source_no,self.seq+1))
            return
        self.detail.setText('上传  %.1f KiB      ·      同步差  %.1f ms      ·      丢帧  %d / %d'%(
            row['upload_bytes']/1024,row['skew_ms'],row['discard_rgb'],row['discard_ir']))

    @staticmethod
    def summary(report):
        unit = '对/秒' if report['clip']=='dual' else 'FPS'
        return 'NX  %d %s   ·   全段 %.1f %s'%(report['nx_frames'],
            '对' if report['clip']=='dual' else '帧',report['full_fps'],unit)

    def error(self,text):
        self.problem = True
        self.state.setText('任务失败')
        self.message.setToolTip(text)
        self.message.setText(self.message.fontMetrics().elidedText(text,Qt.TextElideMode.ElideRight,self.width()-460))

    def ended(self):
        self.drain()
        old,self.job = self.job,None
        self.stopJob.disconnect(old.stop)
        if isinstance(old,Playback):
            self.seekVideo.disconnect(old.control)
        old.deleteLater()
        if self.closing:
            self.close()
            return
        if self.pending is not None:
            task,self.pending = self.pending,None
            self.start_job(task)
            return
        self.toolbar.setEnabled(True)
        self.link.setText('未连接')
        self.start.setEnabled(True)
        self.start.setText('  启动推理')
        self.start.setToolTip('启动推理')
        self.start.setIcon(icon('play','#ffffff'))
        self.start.setProperty('active',False)
        self.start.style().polish(self.start)
        self.transport.hide()
        self.history.setVisible(self.history.count()>0)
        if not self.problem:
            self.state.setText('已完成' if old.outcome=='complete' else '已停止')
            self.message.setText(self.summary(old.report) if isinstance(old,Inference) and old.report
                                 else '已处理 %d 帧'%(self.seq+1))
        if isinstance(old,Inference) and old.folder:
            self.folder = old.folder
            self.index()

    def closeEvent(self,event):
        self.closing = True
        self.pending = None
        if self.job is not None or self.indexer is not None:
            event.ignore()
            self.stopJob.emit()
            self.message.setText('正在关闭…')
        else:
            event.accept()


def application():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    css = (HERE/'desktop.qss').read_text(encoding='utf8')
    app.setStyleSheet(css.replace('@icons',(HERE/'ui_icons'/'icons').as_posix()))
    return app


if __name__=='__main__':
    app = application()
    win = Monitor()
    if '--nx-local' in sys.argv:
        win.source.setCurrentIndex(win.source.findData('nx'))
        win.choose_source()
    screen = app.primaryScreen().availableGeometry()
    if screen.width()<1380 or screen.height()<925:
        win.showMaximized()
    else:
        win.show()
    sys.exit(app.exec())
