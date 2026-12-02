"""Optional pretrained-model comparison. Requires locally installed Transformers.
No automatic model download unless --allow-download is explicitly supplied.
"""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from inference.device import describe, resolve, synchronize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='local model directory or Hugging Face model ID')
    p.add_argument('--device', choices=['cpu','xpu','cuda'], default='cpu')
    p.add_argument('--dtype', choices=['float32','float16','bfloat16'], default='float32')
    p.add_argument('--lengths', nargs='+', type=int, default=[32,128])
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--allow-download', action='store_true')
    p.add_argument('--out', default='artifacts/hf_benchmark.json')
    a = p.parse_args()
    if min(*a.lengths,a.steps,a.repeats)<1 or a.warmup<0: p.error('invalid counts')
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version
    device = resolve(a.device)
    opts = {'local_files_only': not a.allow_download, 'trust_remote_code': False}
    tokenizer = AutoTokenizer.from_pretrained(a.model, **opts)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch,a.dtype), **opts).eval().to(device)
    # Repeat a fixed text token pattern and truncate to exact input lengths.
    pattern = tokenizer.encode('Explain the relationship between memory bandwidth and autoregressive decoding. ', add_special_tokens=False)
    if not pattern: raise RuntimeError('tokenizer returned empty prompt')
    rows = []
    @torch.inference_mode()
    def trial(ids,cached):
        synchronize(device); start=time.perf_counter()
        generated=model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1, use_cache=cached, max_new_tokens=a.steps, min_new_tokens=a.steps, pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        synchronize(device); elapsed=time.perf_counter()-start
        new=generated[:,ids.shape[1]:]
        if new.shape[1]!=a.steps: raise RuntimeError('model returned unexpected output length')
        return {'seconds':elapsed,'tokens_per_second':new.numel()/elapsed,'generated_ids':new.cpu().tolist()}
    for n in a.lengths:
        ids=torch.tensor([(pattern*((n+len(pattern)-1)//len(pattern)))[:n]],device=device)
        for _ in range(a.warmup):
            for cached in (False,True): trial(ids,cached)
        for rep in range(a.repeats):
            order=(False,True) if rep%2==0 else (True,False)
            pair={}
            for cached in order:
                pair[cached]=trial(ids,cached)
            match=pair[False]['generated_ids']==pair[True]['generated_ids']
            for cached in order:
                rows.append({'prompt_tokens':n,'repeat':rep,'use_cache':cached,'paired_greedy_match':match,**pair[cached]})
    summary=[]
    for n in a.lengths:
        no=statistics.median(r['seconds'] for r in rows if r['prompt_tokens']==n and not r['use_cache']); yes=statistics.median(r['seconds'] for r in rows if r['prompt_tokens']==n and r['use_cache'])
        summary.append({'prompt_tokens':n,'full_median_seconds':no,'cache_median_seconds':yes,'speedup':no/yes,'all_paired_outputs_match':all(r['paired_greedy_match'] for r in rows if r['prompt_tokens']==n)})
    report={'model':a.model,'device':describe(device),'dtype':a.dtype,'transformers':transformers_version,'steps':a.steps,'repeats':a.repeats,'warmup':a.warmup,'summary':summary,'rows':rows}
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
