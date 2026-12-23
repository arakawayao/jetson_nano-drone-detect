"""Synchronized one or two H.264 streams, independent track IDs, FP32 TensorRT."""
import argparse, json, time, subprocess, tempfile, os, csv, queue, threading
from pathlib import Path
from fractions import Fraction
from collections import Counter, defaultdict
root=Path(__file__).resolve().parent
def probe(path):
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=codec_name,avg_frame_rate,time_base,width,height,nb_frames:packet=pts','-of','json',str(path)])
    info=json.loads(raw)
    meta=info['streams'][0]
    fps=Fraction(meta['avg_frame_rate'])
    pts=sorted(int(p['pts'])*Fraction(meta['time_base']) for p in info['packets'])
    if meta['codec_name']!='h264' or len(pts)!=int(meta['nb_frames']):
        raise ValueError('Expected H.264 MP4 with known number of frames')
    if any(abs((t-pts[0])-i/fps) > Fraction(1,10000) for i,t in enumerate(pts)):
        raise ValueError('Input must be constant frame rate')
    return [len(pts),str(fps),int(meta['width']),int(meta['height'])]

def iou(a,b):
    x,y,w,h=a; u,v,p,q=b
    area=max(0,min(x+w,u+p)-max(x,u))*max(0,min(y+h,v+q)-max(y,v))
    return area/max(1e-8,w*h+p*q-area)

def evaluate(labels,out,count):
    gt=json.loads(labels.read_text())
    assert len(gt['gt_rect'])==len(gt['exist'])==count
    pred=defaultdict(list)
    with out.open() as f:
        for row in csv.DictReader(f):
            i=int(row['frame'])
            assert 0<=i<count
            pred[i].append((int(row['track']),[float(row[k]) for k in ('x','y','width','height')]))
    gt_n=tp=fp_empty=0; matches=Counter()
    for i,(exists,b) in enumerate(zip(gt['exist'],gt['gt_rect'])):
        if not exists:
            fp_empty+=len(pred[i])
            continue
        assert len(b)==4 and min(b[2:])>0
        gt_n+=1
        good={t for t,p in pred[i] if iou(b,p)>=.5}
        tp+=bool(good)
        matches.update(good)
    n=sum(map(len,pred.values()))
    return dict(gt=gt_n,tp=tp,fp=n-tp,fn=gt_n-tp,fp_on_absent=fp_empty,precision=tp/max(n,1),
                recall=tp/max(gt_n,1),f1=2*tp/max(1,n+gt_n),idf1=2*max(matches.values(),default=0)/max(1,n+gt_n))

def receive(proc,log,events):
    with log.open('w') as f:
        for line in proc.stdout:
            if line.startswith('BARRIER ') or line.startswith('RESULT '):
                events.put(line.strip())
            if not line.startswith('BARRIER '):
                f.write(line)
                f.flush()
    events.put('EXIT')

def execute(args):
    os.umask(0o077)
    streams=['infrared','visible'] if args.mode=='dual' else [args.mode]
    folder=root/'videos'/args.sequence
    engines={s:root/'models'/((args.model if args.model!='specialists' else
             ('ir' if s=='infrared' else 'rgb'))+'.engine') for s in streams}
    videos={s:getattr(args,s) or (folder/(s+'_h264.mp4')) for s in streams}
    for path in [*engines.values(),*videos.values(),root/'nx_tracking']:
        if not path.is_file(): raise FileNotFoundError(path)
    meta={s:probe(v) for s,v in videos.items()}
    if len({tuple(m[:2]) for m in meta.values()})!=1:
        raise ValueError('Video pairs must match in frames and frame rate')
    count=meta[streams[0]][0]
    base=root/'results';base.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix=args.model+'_'+args.mode+'_',dir=base))
    print('OUTPUT',out,flush=True)
    procs={}; qs={}; records={}
    wall=time.perf_counter()
    def read(s,expected):
        line=qs[s].get(timeout=120)
        if line!=expected: raise RuntimeError((s,line,expected,'See '+str(out)))
    try:
        for s in streams:
            cmd=[str(root/'nx_tracking'),str(engines[s]),str(videos[s]),'--barrier',
                '--expect',str(count),'--save',str(out/(s+'.mp4')),'--csv',str(out/(s+'.csv'))]
            if args.single: cmd+=['--single']
            if args.paced: cmd+=['--paced']
            p=procs[s]=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,bufsize=1)
            q=qs[s]=queue.Queue()
            threading.Thread(target=receive,args=(p,out/(s+'.log'),q),daemon=True).start()
        for s in streams: read(s,'BARRIER -1')
        start=time.perf_counter()
        for i in range(count+1):
            for p in procs.values():
                p.stdin.write('g');p.stdin.flush()
            if i==count:break
            for s in streams: read(s,'BARRIER '+str(i+1))
            if (i+1)%250==0: print('paired frames',i+1,flush=True)
        for s in streams:
            line=qs[s].get(timeout=120)
            if not line.startswith('RESULT '): raise RuntimeError((s,line))
            records[s]=dict(v.split('=') for v in line.split()[1:])
            assert int(records[s]['frames'])==count
        elapsed=time.perf_counter()-start
        for p in procs.values():
            if p.wait(timeout=60)!=0: raise RuntimeError('worker failed')
        total=time.perf_counter()-wall
    finally:
        for p in procs.values():
            if p.poll() is None:p.terminate()
    result=dict(model=args.model,source={s:str(v) for s,v in videos.items()},single=args.single,
        paced=args.paced,streams=meta,seconds=elapsed,per_stream_fps=count/elapsed,
        aggregate_fps=len(streams)*count/elapsed,wall_seconds=total,workers=records,metrics={})
    for s in streams:
        if probe(out/(s+'.mp4'))!=meta[s]: raise RuntimeError('saved video format mismatch')
        ann=folder/(s+'.json')
        if getattr(args,s) is None and ann.exists():result['metrics'][s]=evaluate(ann,out/(s+'.csv'),count)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print('DONE',json.dumps(result),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--mode',choices=['infrared','visible','dual'],default='dual')
    cli.add_argument('--model',choices=['specialists','mixed','baseline'],default='specialists')
    cli.add_argument('--sequence',default='20190926_134054_1_1')
    cli.add_argument('--infrared',type=Path)
    cli.add_argument('--visible',type=Path)
    cli.add_argument('--single',action='store_true')
    cli.add_argument('--paced',action='store_true')
    execute(cli.parse_args())
