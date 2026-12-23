"""Test the same 720p packets, engine and tracking results with mapped I/O."""
import json
from statistics import median

from bench import HERE, FAST, F16, detect

source=HERE.parent/'visible_5k.mp4'
reference=HERE.parent/'visible_5k_fast_0.csv'
previous=json.loads((HERE.parent/'visible_summary.json').read_text())
assert previous['frames']==5000 and previous['source']==str(source)
records=[]
for i in range(3):
    r,csv=detect('mapped_'+str(i),FAST,F16,source,mapped=True)
    if (csv.read_bytes()!=reference.read_bytes() or r['mapped']!='1' or r['input']!=previous['input']
            or r['source']!='1280x720' or r['frames']!='5000'):
        raise ValueError('Mapped output or workload mismatch')
    records.append(r)
    print('CSV_IDENTICAL',i,flush=True)
values=[float(r['fps']) for r in records]
current=median(values)
result=dict(runs=values,median=current,identical_csv=True,threshold=207.864,
            at_target=current>=207.864,vs_fp16_pct=(current/previous['after']-1)*100,
            vs_fp32_pct=(current/previous['before']-1)*100)
print('MAPPED',json.dumps(result),flush=True)
(HERE/'mapped_summary.json').write_text(json.dumps(result,indent=2))
print('MAPPED_FINISHED',flush=True)
