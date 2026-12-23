import io
import json
import unittest
from unittest.mock import Mock

from bench import rate
from compare_runs import parse
from multi_eval import pair_truth, score_two
from stable_bench import assert_same_tracks, quality_ok, single_events


class EvaluationTests(unittest.TestCase):
    def score(self, rows):
        table = Mock()
        table.open.return_value = io.StringIO('frame,track,x,y,width,height,confidence\n'+rows)
        return score_two([{0:(1,2,10,10), 1:(21,2,10,10)}]*2,table)

    def test_two_independent_targets(self):
        result = self.score('0,1,1,2,10,10,.8\n0,2,21,2,10,10,.9\n'
                            '1,2,21,2,10,10,.9\n1,1,1,2,10,10,.8\n')
        self.assertEqual(result['longest_both'],2)
        self.assertEqual(result['id_changes'],0)
        self.assertEqual(result['f1'],1)

    def test_duplicate_false_positive(self):
        result = self.score('0,1,1,2,10,10,.8\n0,2,1,2,10,10,.9\n')
        self.assertEqual(result['both_matched'],0)
        self.assertEqual((result['fp'],result['fn']),(1,3))

    def test_duplicate_id(self):
        with self.assertRaises(ValueError):
            self.score('0,1,1,2,10,10,.8\n0,1,21,2,10,10,.9\n')

    def test_id_change_and_miss(self):
        result = self.score('0,1,1,2,10,10,.8\n1,2,1,2,10,10,.8\n')
        self.assertEqual(result['id_changes'],1)
        self.assertEqual(result['both_recall'],0)

    def test_workload(self):
        path=Mock()
        log=('GPU ready 416x416 batch=1, tracking=two-pass-Kalman, save=1\n'
             'RESULT frames=1000 source=640x512 input=416x416 video_fps=20.000 '
             'frames_with_boxes=900 boxes=900 ids=5 seconds=5.000 fps=200.000')
        path.read_text.return_value=log+' single=1'
        single=parse(path)
        path.read_text.return_value=log+' single=0'
        self.assertNotEqual(single[0],parse(path)[0])
        path.read_text.return_value=log.replace('5.000','4.000')
        with self.assertRaises(ValueError):
            parse(path)

    def test_median(self):
        result=rate([110,10,100],[120,130,15])
        self.assertAlmostEqual(result['gain_pct'],20)

    def test_quality_cannot_trade_false_positives_for_more_misses(self):
        before=dict(fp=4,fn=46,id_changes=3,both_matched=254)
        after=dict(fp=0,fn=46,id_changes=0,both_matched=254)
        self.assertTrue(quality_ok(before,after))
        for key,value in [('fn',47),('id_changes',4),('both_matched',253)]:
            self.assertFalse(quality_ok(before,{**after,key:value}))

    def test_continuous_id_scoring_and_oversize(self):
        labels,table=Mock(),Mock()
        labels.read_text.return_value=json.dumps(dict(exist=[1]*1001,gt_rect=[[0,0,10,10]]*1001))
        table.open.return_value=io.StringIO('frame,track,x,y,width,height,confidence\n'
            '749,1,0,0,10,10,.7\n750,2,0,0,100,100,.6\n751,1,0,0,10,10,.6\n'
            '820,3,0,0,10,10,.5\n1000,4,0,0,10,10,.7\n')
        self.assertEqual(single_events(labels,table),dict(id_changes=1,changed_at=[820],
                         oversized_at=[750],window_hits=1))

    def test_hardware_modes_must_preserve_track_ids(self):
        table=Mock()
        table.read_bytes.return_value=b'0,1,0,0,10,10,.7'
        assert_same_tracks(table.read_bytes(),table,'serial')
        with self.assertRaises(ValueError):
            assert_same_tracks(b'0,2,0,0,10,10,.7',table,'pipe')

    def test_paired_offsets(self):
        gt=dict(exist=[1,1,1],gt_rect=[[n,10,10,10] for n in range(3)])
        truth=pair_truth(gt,640,2,1)
        self.assertEqual(truth[1],{0:(1,10,10,10),1:(642,10,10,10)})
        with self.assertRaises(ValueError):
            pair_truth(gt,640,3,1)


if __name__=='__main__':
    unittest.main()
