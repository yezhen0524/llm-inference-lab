"""Paired batch-size-four mixed-row ablation on the repository CPU toy decoder."""
import json
import platform
import statistics
import sys
from pathlib import Path
import torch
from inference.model import Config,Decoder,decode
from inference.scheduler import Request
from inference.chunked_prefill import schedule_chunked


@torch.inference_mode()
def measure():
    torch.set_num_threads(1)
    report=dict(torch=str(torch.__version__),platform=platform.platform(),threads=1,seed=42,rows=[],summary=[])
    for vocab in (64,4096,16384):
        torch.manual_seed(42)
        model=Decoder(Config(vocab=vocab,width=64,heads=4,layers=2,max_seq=128)).eval()
        for kind,sizes in [('mixed',[8,17,8,17]*3),('uniform',[16]*12)]:
            req=[Request(str(i),0,tuple((i+k)%64 for k in range(n)),4) for i,n in enumerate(sizes)]
            expected={r.id:decode(model,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist() for r in req}
            def trial(mode):
                result=schedule_chunked(model,req,4,256,16,4,skip_unused_logits=True,select_mixed_rows=mode)
                assert {r['id']:r['output'] for r in result['requests']}==expected
                return result
            counts={}
            for mode in (False,True):
                shapes=[]
                h=model.lm_head.register_forward_hook(lambda m,i,o:shapes.append(o.numel()//vocab))
                try: trial(mode)
                finally: h.remove()
                counts[mode]=sum(shapes)
            times={False:[],True:[]}
            for repeat in range(-2,10):
                pair={}
                for mode in ((False,True) if repeat%2==0 else (True,False)):
                    pair[mode]=trial(mode)
                    if repeat>=0:
                        t=pair[mode]['elapsed_seconds']
                        times[mode].append(t)
                        report['rows'].append(dict(vocab=vocab,workload=kind,repeat=repeat,select=mode,seconds=t))
                assert pair[False]['trace']==pair[True]['trace'] and pair[False]['requests']==pair[True]['requests']
            a,b=map(statistics.median,(times[False],times[True]))
            report['summary'].append(dict(vocab=vocab,workload=kind,baseline_rows=counts[False],selected_rows=counts[True],
                baseline_ms=1000*a,selected_ms=1000*b,ratio=a/b,
                paired_ratios=[x/y for x,y in zip(times[False],times[True])]))
    return report


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(measure(),indent=2))
