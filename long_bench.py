"""Real 5000-frame runs of the available clips, not the unavailable historical clip."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import bench
from multi_eval import make_pair, score_two
from pair import probe


def prepare(source, out, name):
    original=source/(name+'_h264.mp4')
    frames,fps,width,height=probe(original)
    if frames!=1000 or fps!='20':
        raise ValueError('Expected 1000 frames at 20 Hz')
    resized=original
    if name=='visible':
        resized=out/'visible720.mp4'
        subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-i',str(original),'-an',
                        '-vf','scale=1280:720','-pix_fmt','yuv420p','-c:v','libx264','-crf','15',
                        '-threads','3','-preset','veryfast','-bf','0',str(resized)],check=True)
    video=out/(name+'_5k.mp4')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-stream_loop','4','-i',str(resized),
                    '-an','-c:v','copy',str(video)],check=True)
    meta=probe(video)
    if meta!=[5000,'20',*([1280,720] if name=='visible' else [width,height])]:
        raise ValueError('Unexpected 5k metadata: '+str(meta))
    gt=json.loads((source/(name+'.json')).read_text())
    labels=out/(name+'_5k.json')
    boxes=gt['gt_rect']
    if name=='visible':
        boxes=[[v*s for v,s in zip(box,(1280/width,720/height)*2)] if box else [] for box in boxes]
    labels.write_text(json.dumps({'exist':gt['exist']*5,'gt_rect':boxes*5}))
    return video,labels


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('experiment', type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    reference=args.experiment.resolve(strict=True)
    if not (reference/'benchmark.json').exists():
        raise ValueError('Finish the first benchmark before running this test')
    out=Path(__file__).resolve().parent
    print('WORKSPACE='+str(out),flush=True)
    bench.HERE=out
    bench.OLD=reference.parent
    bench.FAST=out/'nx_native'
    bench.F32=bench.OLD/'models'/'mixed.engine'
    bench.F16=reference/'mixed_fp16.engine'
    source=bench.OLD/'videos'/'20190926_134054_1_1'
    for path in (bench.FAST,bench.OLD/'nx_native',bench.F32,bench.F16):
        subprocess.run(['sha256sum',str(path)],check=True)
    results={}
    pair=out/'two_inputs.mp4'
    truth=make_pair(source/'infrared_h264.mp4',source/'infrared.json',pair)
    for tiles in (False,True):
        name='tiles' if tiles else 'whole'
        r,table=bench.detect(name,bench.FAST,bench.F16,pair,single=False,tiles=tiles)
        scores=score_two(truth,table)
        scores.update(fps=float(r['fps']),peak_tracks=int(r['peak_tracks']),multi_frames=int(r['multi_frames']))
        print('MULTI',name,json.dumps(scores),flush=True)
        (out/(name+'_summary.json')).write_text(json.dumps(scores,indent=2))
    for name in ('infrared','visible'):
        video,labels=prepare(source,out,name)
        results[name]=bench.single_bench(video,labels,name+'_5k')
        (out/(name+'_summary.json')).write_text(json.dumps(results[name],indent=2))
    print('LONG_BENCH_FINISHED',flush=True)


if __name__=='__main__':
    main()
