"""Presentation widgets for the Windows monitoring console."""
from collections import deque
from functools import lru_cache
from time import perf_counter
from pathlib import Path

from PyQt6.QtCore import Qt, QSize, QRectF, QPointF, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QIcon, QPainterPath, QPolygonF
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QLineEdit, QSpinBox, QFileDialog, QDialogButtonBox, QCheckBox,
    QMessageBox, QSizePolicy, QSlider)

from link import HERE

TEAL = '#007e71'
INK = '#425061'
LIGHT = '#e7eeee'
ALIGN = Qt.AlignmentFlag


@lru_cache(None)
def icon(key,color=INK):
    path = HERE/'ui_icons'/'icons'/(key+'.svg')
    svg = QSvgRenderer(path.read_bytes().replace(b'currentColor',color.encode()))
    pm = QPixmap(64,64)
    pm.fill(Qt.GlobalColor.transparent)
    with QPainter(pm) as painter:
        svg.render(painter)
    return QIcon(pm)


def glyph(key,color=INK,size=18):
    label = QLabel()
    label.setPixmap(icon(key,color).pixmap(QSize(size,size),2.0))
    return label


def label(text,style=''):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(style)
    return w


def button(key,tip,text='',color=INK,style='tool'):
    b = QPushButton(icon(key,color),text)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setObjectName(style)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setIconSize(QSize(18,18))
    b.setAutoDefault(False)
    return b


class Timeline(QSlider):
    jump = pyqtSignal(int)

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            self.setSliderDown(True)
            self.mouseMoveEvent(event)

    def mouseMoveEvent(self,event):
        if self.isSliderDown():
            self.setValue(round(self.maximum()*(event.position().x()-6)/max(1,self.width()-12)))

    def mouseReleaseEvent(self,event):
        if self.isSliderDown():
            self.setSliderDown(False)
            self.jump.emit(self.value())

    def keyPressEvent(self,event):
        super().keyPressEvent(event)
        self.jump.emit(self.value())

    def wheelEvent(self,event):
        event.ignore()


class Viewer(QWidget):
    expand = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.paints = deque(maxlen=120)
        self.pending_frame = False
        self.painted = 0
        self.first_paint = None
        self.setMinimumHeight(210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)

    def display(self,bgr):
        self.pending_frame = bgr is not None
        if bgr is None:
            self.paints.clear()
            self.painted = 0
            self.first_paint = None
        self.buffer = bgr
        self.image = QImage() if bgr is None else QImage(bgr.data,bgr.shape[1],bgr.shape[0],
                                                      bgr.strides[0],QImage.Format.Format_BGR888)
        self.update()

    def painted_fps(self):
        now = perf_counter()
        while self.paints and now-self.paints[0]>1:
            self.paints.popleft()
        if self.painted and (not self.paints or now-self.paints[-1]>.5):
            return 0.
        if len(self.paints)>=3:
            return (len(self.paints)-1)/(self.paints[-1]-self.paints[0])

    def mouseDoubleClickEvent(self,event):
        self.expand.emit()

    def paintEvent(self,event):
        with QPainter(self) as p:
            p.fillRect(self.rect(),QColor('#101516'))
            if self.image.isNull():
                p.setPen(QColor('#b0bcbe'))
                p.drawText(self.rect(),ALIGN.AlignCenter,'暂无画面')
                return
            size = self.image.size().scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio)
            area = QRectF((self.width()-size.width())/2,(self.height()-size.height())/2,
                          size.width(),size.height())
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(area,self.image)
            if self.image.height()==432:
                p.fillRect(QRectF(area.x()+area.width()*768/1308-1,area.y(),2,area.height()),QColor('#151c20'))
        if self.pending_frame:
            self.pending_frame = False
            self.paints.append(perf_counter())
            self.painted += 1
            if self.first_paint is None:
                self.first_paint = self.paints[-1]


class Trend(QWidget):
    def __init__(self,color):
        super().__init__()
        self.color = QColor(color)
        self.points = []
        self.setFixedHeight(32)

    def paintEvent(self,event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            w,h = self.width()-3,self.height()-3
            p.setPen(QPen(QColor('#e2e8e7'),1,Qt.PenStyle.DashLine))
            p.drawLine(1,h,w,h)
            if len(self.points)<2:
                return
            lo,hi = min(self.points),max(self.points)
            span = max(hi-lo,1.0)
            mid = (lo+hi)/2
            line = QPolygonF([QPointF(1+w*i/(len(self.points)-1),h*.5-(v-mid)/span*(h-5))
                              for i,v in enumerate(self.points)])
            fill = QPainterPath()
            fill.moveTo(1,h)
            for pt in line:
                fill.lineTo(pt)
            fill.lineTo(w+1,h)
            shade = QColor(self.color)
            shade.setAlpha(25)
            p.fillPath(fill,shade)
            p.setPen(QPen(self.color,1.7))
            p.drawPolyline(line)


class Metric(QWidget):
    def __init__(self,name,color,tip):
        super().__init__()
        self.setToolTip(tip)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(3)
        self.caption = label(name,'caption')
        self.original = (name,tip)
        layout.addWidget(self.caption)
        values = QHBoxLayout()
        self.value = label('--','value')
        self.units = label('ms','unit')
        values.addWidget(self.value)
        values.addWidget(self.units,0,ALIGN.AlignBottom)
        values.addStretch()
        layout.addLayout(values)
        self.plot = Trend(color)
        layout.addWidget(self.plot)

    def show_value(self,value,history):
        self.value.setText('--' if value is None else '%.1f'%value)
        self.plot.points = history
        self.plot.update()


class Options(QDialog):
    def __init__(self,parent):
        super().__init__(parent)
        self.setWindowTitle('输入源与推理参数')
        self.setMinimumWidth(490)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24,22,24,22)
        layout.setSpacing(16)
        self.paths = QWidget()
        fields = QFormLayout(self.paths)
        fields.setContentsMargins(0,0,0,0)
        fields.setSpacing(10)
        self.inputs = []
        for i,title in enumerate(('可见光','红外','配准文件')):
            edit = QLineEdit()
            edit.setPlaceholderText('文件路径、流地址或相机编号' if i<2 else 'JSON')
            self.inputs.append(edit)
            row = QHBoxLayout()
            row.addWidget(edit)
            browse = button('folder-open','选择'+title)
            browse.clicked.connect(lambda _,k=i:self.choose(k))
            row.addWidget(browse)
            fields.addRow(title,row)
        layout.addWidget(self.paths)
        form = QFormLayout()
        form.setSpacing(10)
        self.numbers = {}
        for key,title,lo,hi,default,unit in [
            ('width','上传宽度上限',320,4096,960,' px'),('fps','输入帧率',0,240,0,' FPS'),
            ('skew-ms','双光容许时间差',1,500,25,' ms'),('limit','处理帧数',0,1000000,0,''),
            ('crf','x264 · CRF',1,51,15,''),('icq','QSV · ICQ',1,51,10,''),('quality','JPEG 质量',20,100,92,'')]:
            spin = QSpinBox()
            spin.setRange(lo,hi)
            spin.setValue(default)
            spin.setSuffix(unit)
            if lo==0:
                spin.setSpecialValueText('不限' if key=='limit' else '自动')
            form.addRow(title,spin)
            self.numbers[key] = spin
        self.unpaced = QCheckBox('文件不限速测速')
        form.addRow('',self.unpaced)
        layout.addLayout(form)
        buttons = QDialogButtonBox()
        buttons.addButton('取消',QDialogButtonBox.ButtonRole.RejectRole)
        buttons.addButton('确定',QDialogButtonBox.ButtonRole.AcceptRole).setObjectName('primary')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def choose(self,index):
        path,_ = QFileDialog.getOpenFileName(self,'选择文件','',
            'JSON (*.json)' if index==2 else '视频 (*.mp4 *.avi *.mkv *.mov *.ts *.m4v);;全部文件 (*)')
        if path:
            self.inputs[index].setText(path)

    def configure(self,mode,codec):
        self.mode = mode
        self.paths.setVisible(mode in ('single','dual'))
        for i in (1,2):
            self.paths.layout().setRowVisible(i,mode=='dual')
        for k in ('crf','icq','quality'):
            self.numbers[k].setEnabled(k=={'qsv':'icq','jpeg':'quality'}.get(codec,'crf'))
        self.numbers['skew-ms'].setEnabled(mode!='single')
        before = self.values()
        self.adjustSize()
        if self.exec():
            return True
        edits,numbers,fast = before
        for w,v in zip(self.inputs,edits):
            w.setText(v)
        for k,v in numbers.items():
            self.numbers[k].setValue(v)
        self.unpaced.setChecked(fast)
        return False

    def values(self):
        return ([e.text().strip() for e in self.inputs],
                {k:w.value() for k,w in self.numbers.items()},self.unpaced.isChecked())

    def accept(self):
        (rgb,ir,reg),_,_ = self.values()
        if self.mode in ('single','dual'):
            sources = [rgb,ir] if self.mode=='dual' else [rgb]
            live = [s.isdecimal() or '://' in s for s in sources]
            if not all(v or Path(s).is_file() for v,s in zip(live,sources)) or len(set(live))>1:
                QMessageBox.warning(self,'输入源','请选择有效视频文件，或使用同类实时输入源。')
                return
            if self.mode=='dual' and not Path(reg).is_file():
                QMessageBox.warning(self,'双光配准','请选择对应相机的配准 JSON 文件。')
                return
        super().accept()

    def arguments(self,mode,codec,record):
        (rgb,ir,reg),numbers,fast = self.values()
        argv = ['--headless']
        if mode in ('demo','replay'):
            argv.append('--'+mode)
        else:
            argv += ['--rgb',rgb]
            if mode=='dual':
                argv += ['--ir',ir,'--registration',reg]
        if mode!='replay':
            argv += ['--codec','jpeg'] if codec=='jpeg' else ['--encoder',codec]
        if record:
            argv.append('--record')
        if fast:
            argv.append('--unpaced')
        for k,v in numbers.items():
            argv += ['--'+k,str(v)]
        return argv
