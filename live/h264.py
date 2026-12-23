"""One persistent Annex B encoder per input, with one access unit per call."""
from fractions import Fraction

import cv2

ENCODERS = ('x264','x264-ref','qsv')


class H264:
    def __init__(self,fps,width,crf,encoder='x264',icq=10):
        if encoder not in ENCODERS:
            raise ValueError('Unknown H.264 encoder: '+str(encoder))
        try:
            import av
        except ImportError as e:
            raise RuntimeError('H.264 needs PyAV. Install av==16.1.0 or use --codec jpeg.') from e
        self.av = av
        self.rate = Fraction(fps).limit_denominator(10000)
        self.max_width = width
        self.crf = crf
        self.encoder = encoder
        self.icq = icq
        self.ctx = av.CodecContext.create('h264_qsv' if encoder=='qsv' else 'libx264','w')
        self.shape = None
        self.seq = 0

    def prepare(self,w,h):
        c = self.ctx
        if self.shape is not None or min(w,h)<=0:
            raise ValueError('Expected a new encoder and valid source dimensions')
        c.width = min(w,self.max_width)//4*4
        c.height = 2*round(h*c.width/(2*w))
        if not (16<=c.width<=4096 and 16<=c.height<=2160):
            raise ValueError('Invalid H.264 resolution')
        c.time_base = 1/self.rate
        c.framerate = self.rate
        c.gop_size = max(1,round(self.rate))
        c.max_b_frames = 0
        if self.encoder=='qsv':
            c.pix_fmt = 'nv12'
            c.options = {'preset':'veryfast','async_depth':'1','look_ahead':'0',
                         'low_power':'1','global_quality':str(self.icq)}
        else:
            c.pix_fmt = 'yuv420p'
            c.thread_count = 6 if self.encoder=='x264' else 1
            params = 'annexb=1:repeat-headers=1:aud=1:scenecut=0:rc-lookahead=0:sync-lookahead=0'
            # Slice threads parallelize one frame without delaying it for future frames.
            if self.encoder=='x264':
                params += ':sliced-threads=1'
            c.options = {'preset':'ultrafast','tune':'zerolatency','crf':str(self.crf),
                         'x264-params':params}
        try:
            c.open()
        except Exception as e:
            if self.encoder=='qsv':
                raise RuntimeError('Intel Quick Sync initialization failed; retry with --encoder x264') from e
            raise
        if c.options:
            raise RuntimeError('Unsupported encoder options: '+str(c.options))
        self.shape = (h,w)

    def encode(self,image):
        h,w = image.shape[:2]
        c = self.ctx
        if self.shape is None:
            self.prepare(w,h)
        elif self.shape!=(h,w):
            raise ValueError('Input dimensions changed; restart the H.264 stream')
        if (w,h)!=(c.width,c.height):
            image = cv2.resize(image,(c.width,c.height))
        yuv = cv2.cvtColor(image,cv2.COLOR_BGR2YUV_I420)
        ctor = (self.av.VideoFrame.from_ndarray if self.encoder=='x264-ref'
                else self.av.VideoFrame.from_numpy_buffer)
        frame = ctor(yuv,format='yuv420p')
        if self.encoder=='qsv':
            frame = frame.reformat(format='nv12')
        frame.pts = self.seq
        packets = c.encode(frame)
        if len(packets)!=1 or packets[0].pts!=self.seq or packets[0].dts!=self.seq:
            raise RuntimeError('H.264 encoder buffered or reordered frames')
        data = bytes(packets[0])
        if not data.startswith((b'\0\0\0\1',b'\0\0\1')) or (not self.seq and not packets[0].is_keyframe):
            raise RuntimeError('Expected Annex B with initial keyframe')
        self.seq += 1
        return data

    def finish(self):
        if self.seq and self.ctx.encode(None):
            raise RuntimeError('Delayed H.264 packets at end of stream')
