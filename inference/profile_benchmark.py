"""CPU paired singleton fast-path experiment. Phase timers include instrumentation."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request
from inference.budget import schedule_budget


def run(repeats=5):
    if repeats < 1:
        raise ValueError('positive repeats required')
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Decoder(Config(vocab=64, width=64, heads=4, layers=2, max_seq=256)).eval()
    workloads = {'uniform': [(16,8)]*8,
                 'mixed': [(16,4),(32,12),(8,3),(24,7),(16,4),(32,10),(8,2),(24,6)],
                 'long': [(64,8),(96,12),(48,4),(128,8)]*2}
    rows = []
    for name, specs in workloads.items():
        requests = [Request(str(i), i//2, tuple((i+j)%64 for j in range(p)), n) for i,(p,n) in enumerate(specs)]
        refs = {r.id: decode(model,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in requests}
        for rep in range(-2,repeats):
            pair = []
            for fast in ((False,True) if rep%2==0 else (True,False)):
                r = schedule_budget(model,requests,4,512,256,singleton_fastpath=fast,profile=True)
                assert {x['id']:x['output'] for x in r['requests']} == refs
                pair.append(r)
                if rep >= 0:
                    rows.append(dict(workload=name, repeat=rep, fastpath=fast,
                        seconds=r['elapsed_seconds'], rounds=r['finish_tick'],
                        forwards=sum(t['forwards'] for t in r['trace']), singleton_groups=r['singleton_groups'],
                        scheduler_kv_copy_bytes=r['scheduler_kv_copy_bytes'], phase_seconds=r['phase_seconds']))
            assert pair[0]['trace'] == pair[1]['trace']
    summary = []
    for name in workloads:
        base,fast = [[r for r in rows if r['workload']==name and r['fastpath']==v] for v in (False,True)]
        b,f = [statistics.median(r['seconds'] for r in rs) for rs in (base,fast)]
        summary.append(dict(workload=name,baseline_ms=b*1000,fastpath_ms=f*1000,speedup=b/f,
            baseline_copy_bytes=base[0]['scheduler_kv_copy_bytes'],fastpath_copy_bytes=fast[0]['scheduler_kv_copy_bytes'],
            forwards=base[0]['forwards'],singleton_groups=base[0]['singleton_groups']))
    return dict(scope='random-weight CPU model; instrumented wall time; logical scheduler-level KV copy volume, not measured memory traffic',
        platform=platform.platform(),torch=torch.__version__,threads=1,seed=42,model=model.config.__dict__,
        slots=4,kv_budget=512,token_budget=256,warmups=2,repeats=repeats,workloads=workloads,summary=summary,rows=rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--repeats',type=int,default=5); p.add_argument('--out',default='artifacts/profile.json'); a=p.parse_args()
    r=run(a.repeats); path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(r,separators=(',',':'))+'\n',encoding='utf-8'); print(json.dumps(r['summary'],indent=2))
