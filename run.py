"""Run the matched video pair in one process with a synchronization point after each frame."""
from pair import root, evaluate, probe
from pathlib import Path
import time, tempfile, subprocess, argparse, json, os

def run(args):
    os.umask(0o077)
    folder=root/'videos'/args.sequence
    streams=['infrared','visible'] if args.mode=='dual' else [args.mode]
    source={s:getattr(args,s) or folder/(s+'_h264.mp4') for s in streams}
    meta={s:probe(path) for s,path in source.items()}
    if len({tuple(v[:2]) for v in meta.values()})!=1:
        raise ValueError('Expected matching frame counts and rates')
    count=meta[streams[0]][0]
    base=root/'results'
    base.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='native_'+args.model+'_'+args.mode+'_',dir=base))
    print('OUTPUT',out,flush=True)
    cmd=[str(root/'nx_native')]
    for i,s in enumerate(streams):
        if i:cmd.append('--pair')
        model=args.model if args.model!='specialists' else ('ir' if s=='infrared' else 'rgb')
        engine=args.engine or root/'models'/(model+'.engine')
        if not engine.is_file(): raise FileNotFoundError(engine)
        cmd.extend([str(engine),str(source[s]),'--expect',str(count),'--save',str(out/(s+'.mp4')),
                     '--csv',str(out/(s+'.csv'))])
        cmd.append('--single' if args.single else '--multi')
        if args.tiles:cmd.append('--tiles')
        if args.stable:cmd.append('--stable')
        if args.tile_pipeline:cmd.append('--tile-pipeline')
        if args.mapped:cmd.append('--mapped')
        if args.legacy_io:cmd.append('--legacy-io')
        if args.paced:cmd.append('--paced')
    start=time.perf_counter()
    with (out/'run.log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    wall=time.perf_counter()-start
    records={}
    for line in (out/'run.log').read_text(errors='replace').splitlines():
        if not line.startswith('RESULT '):continue
        r=dict(kv.split('=') for kv in line.split()[1:])
        records[streams[int(r['channel'])]]=r
    assert set(records)==set(streams)
    elapsed=max(float(r['seconds']) for r in records.values())
    result=dict(source={s:str(v) for s,v in source.items()},streams=meta,workers=records,
                seconds=elapsed,wall_seconds=wall,per_stream_fps=count/elapsed,
                aggregate_fps=len(streams)*count/elapsed,model=args.model,
                engine_override=str(args.engine) if args.engine else None,
                single=args.single,tiles=args.tiles,mapped=args.mapped,paced=args.paced,
                stable=args.stable,tile_pipeline=args.tile_pipeline,metrics={})
    for s in streams:
        assert int(records[s]['frames'])==count
        if probe(out/(s+'.mp4'))!=meta[s]: raise ValueError('Saved video format mismatch')
        ann=folder/(s+'.json')
        if not getattr(args,s) and ann.exists():
            result['metrics'][s]=evaluate(ann,out/(s+'.csv'),count)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print('DONE',round(result['per_stream_fps'],2),'fps/stream',round(result['aggregate_fps'],2),'fps total',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['infrared','visible','dual'],default='dual')
    p.add_argument('--model',choices=['specialists','mixed','baseline'],default='mixed')
    p.add_argument('--sequence',default='20190926_134054_1_1')
    p.add_argument('--infrared',type=Path)
    p.add_argument('--visible',type=Path)
    targets=p.add_mutually_exclusive_group()
    targets.add_argument('--single',action='store_true')
    targets.add_argument('--multi',action='store_true',help='keep every confirmed track (default)')
    p.add_argument('--tiles',action='store_true',help='two overlapping horizontal crops and one global tracker')
    p.add_argument('--stable',action='store_true',help='use measured-track continuity, duplicate rejection and late recovery')
    p.add_argument('--tile-pipeline',action='store_true',help='overlap consecutive tiled frames using three slots')
    p.add_argument('--mapped',action='store_true',help='use mapped pinned input/output buffers on integrated GPUs')
    p.add_argument('--legacy-io',action='store_true',help='use the original copying video path')
    p.add_argument('--engine',type=Path,help='override the mixed engine for all selected inputs')
    p.add_argument('--paced',action='store_true')
    options=p.parse_args()
    if options.tiles and options.single:p.error('--tiles requires multi-target mode')
    if options.tile_pipeline and not options.tiles:p.error('--tile-pipeline requires --tiles')
    if options.engine and options.model!='mixed':p.error('--engine overrides only the mixed model')
    run(options)
