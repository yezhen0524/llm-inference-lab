"""Measure synchronized CPU wall time for two reservation budgets on same workload."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request
from inference.budget import schedule_budget


def run(repeats=5):
    if repeats<1: raise ValueError('repeats must be positive')
    torch.set_num_threads(1); torch.manual_seed(42)
    m=Decoder(Config(vocab=64,width=32,heads=4,layers=2,max_seq=128)).eval()
    req=[Request(str(i),i//2,tuple((i+j)%64 for j in range(p)),n) for i,(p,n) in enumerate([(16,4),(32,12),(8,3),(24,7),(16,4),(32,10),(8,2),(24,6)])]
    refs={r.id:decode(m,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in req}
    rows=[]
    for rep in range(-2,repeats):
        for budget in ((64,256) if rep%2==0 else (256,64)):
            r=schedule_budget(m,req,4,budget,64)
            assert {x['id']:x['output'] for x in r['requests']}==refs
            if rep>=0:
                rows.append(dict(repeat=rep,kv_budget=budget,seconds=r['elapsed_seconds'],rounds=r['finish_tick'],forwards=sum(t['forwards'] for t in r['trace']),peak_reserved=max(t['reserved'] for t in r['trace']),trace=r['trace']))
    return dict(scope='random-weight CPU model; logical arrivals; wall time of whole scheduler, not per-request physical latency',torch=torch.__version__,seed=42,slots=4,token_budget=64,requests=[r.__dict__ for r in req],correctness='all outputs match independent greedy decode',rows=rows,summary=[dict(kv_budget=b,median_seconds=statistics.median(r['seconds'] for r in rows if r['kv_budget']==b),rounds=next(r['rounds'] for r in rows if r['kv_budget']==b),forwards=next(r['forwards'] for r in rows if r['kv_budget']==b)) for b in (64,256)])


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--repeats',type=int,default=5); p.add_argument('--out',default='artifacts/budget.json'); a=p.parse_args()
    r=run(a.repeats); path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(r,separators=(',',':'))+'\n',encoding='utf-8'); print(r['summary'])
