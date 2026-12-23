import socket
from collections import Counter
import unittest
from unittest.mock import Mock, patch
import numpy as np

from calibrate import estimate
from h264 import H264
from link import connect
from dual_demo import TwoSubjects
from sources import PairSource
from swarm import Swarm
from wire import HEADER, MAX_JPEG, recv, send


class FakeBackend:
    def infer(self,seq,a,b):
        return [[.4,.4,.05,.05,.8]],[[.4,.4,.05,.05,.7]],4.,5.

    def preview(self,tracks):
        return b'annotated'


class StreamTest(unittest.TestCase):
    def test_encoder_preopen_and_legacy(self):
        import av
        for name in ('x264','x264-ref'):
            enc = H264(20,960,15,name)
            enc.prepare(1920,1080)
            self.assertEqual(enc.seq,0)
            im = np.full((1080,1920,3),128,np.uint8)
            decoder = av.CodecContext.create('h264','r')
            frame, = decoder.decode(av.Packet(enc.encode(im)))
            self.assertEqual((frame.width,frame.height),(960,540))
            self.assertTrue(frame.key_frame)
            enc.finish()
        with self.assertRaises(ValueError):
            H264(20,960,15,'unknown')

    def test_qsv_low_delay_and_no_silent_fallback(self):
        backend = Mock()
        backend.open.side_effect = RuntimeError('no hardware')
        with patch('av.CodecContext') as context:
            context.create.return_value = backend
            enc = H264(20,960,15,'qsv',12)
            with self.assertRaisesRegex(RuntimeError,'Quick Sync'):
                enc.prepare(1920,1080)
        context.create.assert_called_once_with('h264_qsv','w')
        self.assertEqual((backend.max_b_frames,backend.pix_fmt),(0,'nv12'))
        self.assertEqual(backend.options['async_depth'],'1')
        self.assertEqual(backend.options['global_quality'],'12')
        self.assertIsNone(enc.shape)

    def test_h264_order_restart_and_odd_size(self):
        import av
        for _ in range(2):
            encoder = H264(20,960,15)
            decoder = av.CodecContext.create('h264','r')
            for seq in range(23):
                image = np.full((97,167,3),seq*10,np.uint8)
                data = encoder.encode(image)
                self.assertTrue(data.startswith(b'\x00\x00\x00\x01'))
                frame, = decoder.decode(av.Packet(data))
                self.assertEqual((frame.width,frame.height),(164,96))
                self.assertEqual(bool(frame.key_frame),seq%20==0)
                self.assertAlmostEqual(float(frame.to_ndarray(format='bgr24').mean()),seq*10,delta=6)
            with self.assertRaises(ValueError):
                encoder.encode(image[:-1])
            encoder.finish()
            self.assertFalse(decoder.decode(None))

    def test_video_eos_and_session_reset(self):
        backend = Mock()
        backend.decode_ms = 1.
        backend.pull_video.return_value = [],[],4.,5.
        with connect(None,backend) as s:
            for single in (False,True):
                send(s,dict(op='setup',codec='h264',single=single,local=True,fps=20,
                            registration={'ir_to_rgb':[1,0,0,0,1,0,0,0,1]}))
                self.assertEqual(recv(s)[0]['decoder'],'nvv4l2decoder')
                send(s,dict(op='pair',seq=0),b'left',b'' if single else b'right')
                send(s,dict(op='end',again=not single))
                result,a,b = recv(s)
                self.assertEqual((result['seq'],result['codec'],a,b),(0,'h264',b'',b''))
                self.assertEqual(recv(s)[0]['op'],'end')
        self.assertEqual(backend.lib.nx_stream_eos.call_count,2)
        self.assertEqual(backend.lib.nx_stream_close.call_count,2)
        backend.preview.assert_not_called()

    def test_metadata_only_single(self):
        backend = FakeBackend()
        with patch.object(backend,'infer',return_value=([[.1,.2,.2,.1,.9]],[],5.,0.)) as infer, \
                patch.object(backend,'preview') as preview, connect(None,backend) as s:
            send(s,dict(op='setup',single=True,local=True,fps=30,
                        registration={'ir_to_rgb':[1,0,0,0,1,0,0,0,1]}))
            self.assertEqual(recv(s)[0]['op'],'ready')
            send(s,dict(op='pair',seq=0),b'visible')
            result,a,b,size = recv(s,with_size=True)
            self.assertEqual((a,b),(b'',b''))
            self.assertGreater(size,HEADER.size)
            self.assertEqual(result['tracks'][0]['source'],'RGB')
            self.assertFalse(result['raw_ir'])
            infer.assert_called_once_with(0,b'visible',b'')
            preview.assert_not_called()
            send(s,dict(op='end'))
            self.assertEqual(recv(s)[0]['op'],'end')

    def test_swarm_duplicates_and_switch_after_gap(self):
        s = Swarm.__new__(Swarm)
        s.stats,s.last = Counter(),{}
        box = [.2,.1,.05,.04]
        s.labels = {i:[(6,box)] for i in range(3)}
        s.step(0,[dict(id=2,rgb=box),dict(id=3,rgb=box)])
        s.step(1,[])
        s.step(2,[dict(id=4,rgb=box)])
        self.assertEqual([s.stats[k] for k in ('tp','fp','fn','id_changes')],[2,1,1,1])

    def test_dual_native_boxes_include_confidence(self):
        demo = TwoSubjects.__new__(TwoSubjects)
        demo.stats, demo.last = Counter(), {}
        demo.labels = {(key,i):[[x,.2,.05,.06]] for key in ('rgb','ir')
                       for i,x in enumerate((.1,.8))}
        tracks = [dict(id=i+1,rgb=demo.labels['rgb',i][0]+[.9],ir=None) for i in range(2)]
        demo.step(0,tracks)
        self.assertEqual((demo.stats['tp'],demo.stats['both']),(2,1))
        demo.step(0,[tracks[0],dict(tracks[0],id=4)])
        self.assertEqual((demo.stats['tp'],demo.stats['fp'],demo.stats['fn']),(3,1,1))

    def test_sizes_and_truncation(self):
        for header,err in ((HEADER.pack(b'NXF1',8,MAX_JPEG+1,1),ValueError),
                           (HEADER.pack(b'NXF1',8,1,1)+b'{',EOFError),
                           (HEADER.pack(b'1234',8,0,0),ValueError)):
            tx,rx = socket.socketpair()
            with tx,rx:
                tx.sendall(header)
                tx.shutdown(socket.SHUT_WR)
                with self.assertRaises(err):
                    recv(rx)

    def test_two_streams_reset_session(self):
        with connect(None,FakeBackend()) as s:
            for again in (True,False):
                send(s,dict(op='setup',registration={'ir_to_rgb':[1,0,0,0,1,0,0,0,1]},fps=20))
                self.assertEqual(recv(s)[0]['op'],'ready')
                for k in range(3):
                    send(s,dict(op='pair',seq=k),b'a',b'b')
                    result,jpeg,_ = recv(s)
                    self.assertEqual(result['seq'],k)
                    self.assertEqual(result['tracks'][0]['id'],1)
                    self.assertEqual(result['tracks'][0]['source'],'RGB+IR')
                    self.assertEqual(jpeg,b'annotated')
                send(s,dict(op='end',again=again))
                self.assertEqual(recv(s)[0]['op'],'end')

    def test_registration(self):
        pts = [p for x in (.1,.4,.8) for y in (.2,.7) for p in ((x,y-.06),(x,y))]
        self.assertAlmostEqual(estimate(pts)['ir_to_rgb'][5],-.06)
        with self.assertRaises(ValueError):
            estimate(pts[:6])

    def test_drop_stale_input(self):
        with patch('sources.cv2.VideoCapture') as camera:
            camera.return_value.isOpened.return_value = True
            source = PairSource('0','1',20,25)
        def feed(k):
            if k==0:
                source.buffers[0].put((1.,'too early'))
            source.buffers[k].put((1.1+k*.01,'frame'+str(k)))
        source._read = feed
        try:
            seq,_,skew,a,b = next(source.frames(1))
            self.assertEqual((seq,a,b),(0,'frame0','frame1'))
            self.assertAlmostEqual(skew,10)
            self.assertEqual(source.discard,[1,0])
        finally:
            source.close()


if __name__=='__main__':
    unittest.main()
