"""Paired CPU timing; count vocabulary projections separately from timing."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request
from inference.chunked_prefill import schedule_chunked


def run(repeats=5):
    if repeats<1: raise ValueError('positive repetitions required')
    torch.set_num_threads(1)
    specs=[(64,8),(96,12),(48,4),(128,8)]*2
    requests=[Request(str(i),i//2,tuple((i+j)%64 for j in range(p)),n) for i,(p,n) in enumerate(specs)]
    rows=[]; summary=[]
    for vocab in (64,4096,16384):
        torch.manual_seed(42)
        model=Decoder(Config(vocab=vocab,width=64,heads=4,layers=2,max_seq=256)).eval()
        refs={r.id:decode(model,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in requests}
        def trial(skip):
            result=schedule_chunked(model,requests,4,512,32,8,skip_unused_logits=skip)
            assert {r['id']:r['output'] for r in result['requests']}==refs
            return result
        counts={}
        for skip in (False,True):
            shape=[]
            hook=model.lm_head.register_forward_hook(lambda m,i,o: shape.append(o.numel()//vocab))
            try: trial(skip)
            finally: hook.remove()
            counts[skip]={'head_calls':len(shape),'projected_rows':sum(shape)}
        for rep in range(-2,repeats):
            paired=[]
            for skip in ((False,True) if rep%2==0 else (True,False)):
                r=trial(skip);paired.append(r)
                if rep>=0: rows.append(dict(vocab=vocab,repeat=rep,skip_unused_logits=skip,seconds=r['elapsed_seconds'],rounds=r['finish_tick'],**counts[skip]))
            assert paired[0]['requests']==paired[1]['requests'] and paired[0]['trace']==paired[1]['trace']
        a,b=[statistics.median(r['seconds'] for r in rows if r['vocab']==vocab and r['skip_unused_logits']==skip) for skip in (False,True)]
        summary.append(dict(vocab=vocab,baseline_ms=1000*a,skip_ms=1000*b,speedup=a/b,baseline=counts[False],optimized=counts[True]))
    return dict(scope='CPU random-weight decoder; final head skipped only for all-intermediate groups; counts measured separately; no GPU or pretrained claim',platform=platform.platform(),torch=torch.__version__,threads=1,seed=42,slots=4,kv_budget=512,token_budget=32,chunk_cap=8,warmups=2,repeats=repeats,specs=specs,correctness='output IDs and traces match',summary=summary,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repeats',type=int,default=5);p.add_argument('--out',default='artifacts/logits.json');a=p.parse_args();r=run(a.repeats)
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8');print(json.dumps(r['summary'],indent=2))
