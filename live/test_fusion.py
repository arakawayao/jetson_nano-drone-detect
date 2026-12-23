import csv
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from fusion import Fusion, assign, project

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/'sample.json').read_text(encoding='utf8'))


def records(root, name, w, h):
    out = defaultdict(list)
    with (root/('stable_'+name+'.csv')).open() as f:
        for r in csv.DictReader(f):
            out[int(r['frame'])].append([float(r[k])/scale for k,scale in zip(
                ('x','y','width','height','confidence'), (w,h,w,h,1))])
    return out


def replay():
    root = HERE.parent/'stable-results-10796-29343'
    v = records(root, 'visible', 1920, 1080)
    i = records(root, 'infrared', 640, 512)
    f = Fusion(CONFIG, 20)
    sources, tracks = Counter(), Counter()
    for frame in range(1000):
        result = f.step(frame, v[frame], i[frame])
        sources['simultaneous'] += int(bool(v[frame] and i[frame]))
        sources['multiple'] += len(result) > 1
        sources['blank'] += not result
        sources.update(b['source'] for b in result)
        tracks.update(b['id'] for b in result)
    return dict(events=dict(sources), id_frames=dict(tracks))


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.f = Fusion(CONFIG, 20)
        self.v = [.4,.2,.05,.04,.58]
        self.i = [.4,.26,.05,.04,.65]

    def test_loss_and_reacquire(self):
        for n in range(6):
            r, = self.f.step(n,[self.v],[self.i])
            self.assertEqual((r['id'],r['source']), (1,'RGB+IR'))
            self.assertGreater(r['score'],.65)
        ir, = self.f.step(6,[],[self.i])
        self.assertIsNone(ir['rgb'])
        self.assertEqual(ir['id'],1)
        self.assertEqual(self.f.step(7,[],[]),[])
        self.assertEqual(self.f.step(16,[self.v],[])[0]['id'],1)
        self.assertEqual(self.f.step(60,[self.v],[self.i])[0]['id'],2)

    def test_reversed_and_crossing(self):
        for n in range(24):
            a,b = .27+.02*n,.73-.02*n
            v = [[x]+self.v[1:] for x in (a,b)]
            i = [[x]+self.i[1:] for x in (b,a)]
            results = self.f.step(n,v,i)
            self.assertEqual([r['id'] for r in results],[1,2])
            self.assertEqual([r['ir'][0] for r in results],[a,b])

    def test_no_double_assignment(self):
        self.assertEqual(assign([[.25,.4],[.15,2]],2), {0:1,1:0})
        self.assertEqual(assign([[.25],[.15]],1), {1:0})
        self.assertEqual(assign([[2]],1), {})
        self.assertEqual(self.f.step(0,[self.v],[]), [])
        self.assertEqual(self.f.step(1,[],[]), [])

    def test_geometry_and_order(self):
        self.assertAlmostEqual(project(self.i, self.f.h)[1],.2)
        with self.assertRaises(ValueError):
            Fusion({'ir_to_rgb':[0]*9},20)
        self.f.step(3,[],[])
        with self.assertRaises(ValueError):
            self.f.step(3,[],[])

    def test_duplicate_and_persistent_weak_background(self):
        alt = [.405,.26,.05,.04,.42]
        bg = [.02,.6,.06,.04,.35]
        for n in range(10):
            track, = self.f.step(n,[self.v],[self.i,alt,bg])
            self.assertEqual(track['id'],1)

    def test_two_single_sensor_targets(self):
        for n in range(4):
            out = self.f.step(n,[self.v],[[.8]+self.i[1:]])
        self.assertEqual({t['source'] for t in out},{'IR','RGB'})
        self.assertEqual(len({t['id'] for t in out}),2)

    def test_osd_is_opt_in_and_sensor_specific(self):
        caption = [.8,.01,.05,.04,.9]
        self.assertEqual(self.f.step(0,[caption],[]),[])
        reg = {'ir_to_rgb':CONFIG['ir_to_rgb']}
        free = Fusion(reg,20)
        self.assertEqual(len(free.step(0,[caption],[])),1)
        self.assertEqual(len(self.f.step(1,[],[caption])),1)


if __name__ == '__main__':
    print(json.dumps(replay(), indent=2))
    unittest.main()
