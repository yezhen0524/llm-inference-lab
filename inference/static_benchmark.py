"""Paired dynamic vs static cache benchmark with allocation included in TTFT."""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from inference.device import describe, resolve, synchronize
from inference.model import Config, Decoder, cache_bytes, decode
from inference.static_cache import decode_static


def run(device_name, lengths, steps, repeats, batch, warmups=2, seed=42):
    if min(*lengths,steps,repeats,batch) < 1 or warmups < 0:
        raise ValueError('invalid benchmark configuration')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    device = resolve(device_name)
    model = Decoder(Config(max_seq=max(lengths)+steps)).eval().to(device)
    rng = torch.Generator().manual_seed(seed+1)
    rows = []
    for length in lengths:
        prompt = torch.randint(model.config.vocab,(batch,length),generator=rng).to(device)
        for rep in range(-warmups,repeats):
            outputs = {}
            for static in ((False,True) if rep%2==0 else (True,False)):
                stamps = []
                def observe(_):
                    synchronize(device)
                    stamps.append(time.perf_counter())
                synchronize(device)
                start = time.perf_counter()
                if static:
                    out,past = decode_static(model,prompt,steps,observe)
                    used = sum(p.used_bytes for p in past)
                    allocated = sum(p.allocated_bytes for p in past)
                else:
                    out,past = decode(model,prompt,steps,True,observe)
                    used = allocated = cache_bytes(past)
                outputs[static] = out.cpu().tolist()
                if rep >= 0:
                    rows.append(dict(length=length,repeat=rep,static=static,ttft_ms=round((stamps[0]-start)*1000,4),decode_ms=round((stamps[-1]-stamps[0])*1000,4),total_ms=round((stamps[-1]-start)*1000,4),used_bytes=used,allocated_bytes=allocated))
                del past,out
            if outputs[True] != outputs[False]:
                raise RuntimeError(f'greedy mismatch length={length}, repeat={rep}')
    summary = []
    for length in lengths:
        d,s = [statistics.median(r['total_ms'] for r in rows if r['length']==length and r['static']==mode) for mode in (False,True)]
        summary.append(dict(length=length,dynamic_ms=round(d,4),static_ms=round(s,4),speedup=round(d/s,4)))
    return dict(environment=describe(device),config=model.config.__dict__,steps=steps,batch=batch,repeats=repeats,warmups=warmups,seed=seed,correctness='all greedy pairs matched',summary=summary,rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device',default='cpu',choices=['cpu','xpu','cuda'])
    p.add_argument('--lengths',type=int,nargs='+',default=[128,512,1024])
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--out',default='artifacts/static.json')
    a = p.parse_args()
    result = run(a.device,a.lengths,a.steps,a.repeats,a.batch)
    path = Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result['summary'],indent=2))
