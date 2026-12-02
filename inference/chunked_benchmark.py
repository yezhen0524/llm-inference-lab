"""Paired workload sweep for chunk caps; actual CPU forwards, logical arrivals."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import torch
from inference.model import Config,Decoder,decode
from inference.scheduler import Request
from inference.chunked_prefill import schedule_chunked


def run(repeats=5):
    if repeats<1: raise ValueError('positive repetitions required')
    torch.set_num_threads(1);torch.manual_seed(42)
    m=Decoder(Config(vocab=64,width=64,heads=4,layers=2,max_seq=256)).eval()
    workloads={'mixed':[(16,4),(32,12),(8,3),(24,7),(16,4),(32,10),(8,2),(24,6)],'long':[(64,8),(96,12),(48,4),(128,8)]*2}
    caps=[4,16,32];rows=[]
    for name,specs in workloads.items():
        req=[Request(str(i),i//2,tuple((i+j)%64 for j in range(p)),n) for i,(p,n) in enumerate(specs)]
        refs={r.id:decode(m,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in req}
        traces={}
        for rep in range(-2,repeats):
            for cap in caps[rep%len(caps):]+caps[:rep%len(caps)]:
                r=schedule_chunked(m,req,4,512,32,cap)
                assert {q['id']:q['output'] for q in r['requests']}==refs
                assert all(t['input_tokens']<=32 and t['reserved']<=512 and t['active']<=4 for t in r['trace'])
                if cap in traces: assert r['trace']==traces[cap]
                else: traces[cap]=r['trace']
                if rep>=0: rows.append(dict(workload=name,repeat=rep,chunk_cap=cap,seconds=r['elapsed_seconds'],rounds=r['finish_tick'],forwards=sum(t['forwards'] for t in r['trace']),mean_first_rounds=statistics.mean(q['first_tick']-q['arrival'] for q in r['requests']),mean_finish_rounds=statistics.mean(q['finish_tick']-q['arrival'] for q in r['requests']),peak_reserved=max(t['reserved'] for t in r['trace']),requests=r['requests'],trace=r['trace']))
    summary=[]
    for name in workloads:
        for cap in caps:
            rr=[r for r in rows if r['workload']==name and r['chunk_cap']==cap];times=[r['seconds'] for r in rr];first=rr[0]
            summary.append(dict(workload=name,chunk_cap=cap,median_ms=statistics.median(times)*1000,min_ms=min(times)*1000,max_ms=max(times)*1000,**{k:first[k] for k in ('rounds','forwards','mean_first_rounds','mean_finish_rounds','peak_reserved')}))
    return dict(scope='random-weight CPU model; whole-scheduler wall time; logical arrivals and first-token rounds; not GPU latency',platform=platform.platform(),torch=torch.__version__,threads=1,seed=42,model=m.config.__dict__,slots=4,kv_budget=512,token_budget=32,warmups=2,repeats=repeats,workloads=workloads,correctness='all greedy IDs match independent cached decoding',summary=summary,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repeats',type=int,default=5);p.add_argument('--out',default='artifacts/chunked.json');a=p.parse_args();r=run(a.repeats)
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(r,separators=(',',':'))+'\n',encoding='utf-8');print(json.dumps(r['summary'],indent=2))
