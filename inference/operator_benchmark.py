"""CPU operator profile and separate, profiler-free paired trials."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import time
import torch
from torch.profiler import profile, ProfilerActivity
from inference.model import Config, Decoder, decode
from inference.scheduler import Request
from inference.budget import schedule_budget


def run(repeats=7):
    if repeats<1: raise ValueError('positive repeats required')
    torch.set_num_threads(1); torch.manual_seed(42)
    m=Decoder(Config(vocab=64,width=64,heads=4,layers=2,max_seq=256)).eval()
    specs=[(64,8),(96,12),(48,4),(128,8)]*2
    req=[Request(str(i),i//2,tuple((i+j)%64 for j in range(p)),n) for i,(p,n) in enumerate(specs)]
    refs={r.id:decode(m,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in req}
    def trial(fast):
        start=time.perf_counter()
        r=schedule_budget(m,req,4,512,256,singleton_fastpath=fast,profile=False)
        elapsed=time.perf_counter()-start
        assert {x['id']:x['output'] for x in r['requests']}==refs
        return elapsed,r
    rows=[]
    for i in range(-2,repeats):
        pair=[]
        for fast in ((False,True) if i%2==0 else (True,False)):
            elapsed,r=trial(fast); pair.append(r)
            if i>=0: rows.append(dict(repeat=i,fastpath=fast,seconds=elapsed,copy_bytes=r['scheduler_kv_copy_bytes']))
        assert pair[0]['trace']==pair[1]['trace']
    operators=[]
    for fast in (False,True):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            trial(fast)
        events=sorted(prof.key_averages(),key=lambda e:e.self_cpu_time_total,reverse=True)
        operators.append(dict(fastpath=fast,events=[dict(name=e.key,calls=e.count,self_cpu_us=e.self_cpu_time_total,total_cpu_us=e.cpu_time_total) for e in events]))
    med=[statistics.median(r['seconds'] for r in rows if r['fastpath']==fast) for fast in (False,True)]
    return dict(scope='random-weight CPU model; separate profiler-free timing; scheduler copy accounting retained',platform=platform.platform(),torch=torch.__version__,threads=1,seed=42,model=m.config.__dict__,workload=specs,repeats=repeats,summary=dict(baseline_seconds=med[0],fastpath_seconds=med[1],speedup=med[0]/med[1]),rows=rows,operators=operators)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--repeats',type=int,default=7); p.add_argument('--out',default='artifacts/operators.json'); a=p.parse_args()
    r=run(a.repeats); path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8'); print(r['summary']); print([(x['fastpath'],[(e['name'],e['calls']) for e in x['events'] if e['name'] in ('aten::cat','aten::clone','aten::copy_')]) for x in r['operators']])
