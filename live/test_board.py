import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

import numpy as np

import local_node
import nx_stream


class BoardTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.viewer = Mock(cancel=threading.Event())
        self.cap = Mock()
        self.cap.retrieve.return_value = True,np.zeros((100,100,3),np.uint8)
        self.config = dict(clip='hfr',fps=120,preview_limit=30,record=False,frames=10)

    def consume(self,seqs):
        rows = [(dict(op='tracks',source_seq=i,elapsed=(i+1)*.005,nx_fps=200.,gpu_v=4.,gpu_i=0.,
                      gpu_ms=4.,fusion_ms=.2,tracks=[]),b'',b'') for i in seqs]
        rows.append((dict(op='end',status='complete',nx_frames=len(seqs)),b'',b''))
        with patch.object(nx_stream,'recv',side_effect=rows):
            return nx_stream.consume(None,self.root,self.viewer,self.config,[self.cap])

    def test_annotated_samples_keep_source_number(self):
        result = self.consume(range(10))
        self.assertEqual(self.cap.grab.call_count,10)
        self.assertEqual(result['pairs'],3)
        self.assertEqual(len((self.root/'nx_frames.jsonl').read_text().splitlines()),10)
        samples = (self.root/'tracks.jsonl').read_text().splitlines()
        self.assertEqual([json.loads(a)['source_seq'] for a in samples],[0,6,9])

    def test_dropped_frame_is_not_silently_relabelled(self):
        with self.assertRaisesRegex(ValueError,'乱序'):
            self.consume([0,2])

    def test_early_eof_is_not_success(self):
        with self.assertRaisesRegex(ValueError,'不一致'):
            self.consume([0,1])

    def test_cancel_and_cleanup(self):
        backend = Mock()
        backend.lib.local_open.return_value = 0
        result = local_node.measure(backend,'hfr',cancelled=lambda:True)
        self.assertEqual(result['status'],'stopped')
        self.assertEqual(result['nx_frames'],0)
        backend.lib.local_close.assert_called_once()

    def test_decode_failure_closes_pipeline(self):
        backend = Mock()
        backend.lib.local_open.return_value = 0
        backend.lib.local_next.return_value = -1
        with self.assertRaisesRegex(RuntimeError,'Missing NX frame'):
            local_node.measure(backend,'hfr')
        backend.lib.local_close.assert_called_once()
