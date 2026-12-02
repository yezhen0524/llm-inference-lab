"""Measure actual synchronized prefill/decode wall-clock time, not estimated speedups."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path
import torch
from inference.device import describe, resolve, synchronize
from inference.model import Config, Decoder, cache_bytes, decode


def timed(model, prompt, steps, use_cache):
    device = prompt.device
    synchronize(device)
    start = time.perf_counter()
    stamps = []
    def observe(_):
        synchronize(device)
        stamps.append(time.perf_counter())
    output, past = decode(model, prompt, steps, use_cache, observe)
    e2e = stamps[-1]-start
    return {'first_token_seconds': stamps[0]-start,
            'decode_seconds': stamps[-1]-stamps[0],
            'end_to_end_seconds': e2e,
            'mean_time_per_output_token_after_first_seconds': (stamps[-1]-stamps[0])/(steps-1) if steps > 1 else None,
            'output_tokens_per_second_e2e': output.numel()/e2e,
            'kv_tensor_bytes_end': cache_bytes(past), 'generated_ids': output.cpu().tolist()}


def run(device_name, lengths, steps, repeats, warmup, batch, seed, threads):
    if min(*lengths, steps, repeats, batch, threads) < 1 or warmup < 0: raise ValueError('invalid benchmark configuration')
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    device = resolve(device_name)
    c = Config(max_seq=max(lengths)+steps)
    model = Decoder(c).eval().to(device)
    generator = torch.Generator().manual_seed(seed+1)
    rows = []
    for length in lengths:
        prompt = torch.randint(c.vocab, (batch, length), generator=generator).to(device)
        for _ in range(warmup):
            for cached in (False, True): decode(model, prompt, steps, cached)
        for rep in range(repeats):
            # Alternate execution order to mitigate systematic warm-cache bias.
            order = (False, True) if rep % 2 == 0 else (True, False)
            pair = {}
            for cached in order:
                r = timed(model, prompt, steps, cached)
                pair[cached] = r
                rows.append({'prompt_tokens_per_sequence': length, 'batch': batch, 'new_tokens_per_sequence': steps, 'repeat': rep, 'use_cache': cached, **r})
            if pair[False]['generated_ids'] != pair[True]['generated_ids']:
                raise RuntimeError(f'greedy output mismatch: length={length}, repeat={rep}')
    summaries = []
    for length in lengths:
        def med(cached, key):
            return statistics.median(r[key] for r in rows if r['prompt_tokens_per_sequence']==length and r['use_cache']==cached)
        baseline = med(False, 'end_to_end_seconds'); cached = med(True, 'end_to_end_seconds')
        summaries.append({'prompt_tokens_per_sequence': length, 'full_recompute_median_seconds': baseline, 'kv_cache_median_seconds': cached, 'end_to_end_speedup': baseline/cached, 'kv_tensor_bytes_end': med(True, 'kv_tensor_bytes_end')})
    return {'experiment': 'random-weight controlled decoder; not a pretrained LLM benchmark', 'platform': platform.platform(), 'environment': describe(device), 'config': c.__dict__, 'seed': seed, 'warmups_per_condition': warmup, 'repeats': repeats, 'batch': batch, 'generated_tokens_per_sequence': steps, 'correctness': 'greedy outputs matched every paired run', 'summary': summaries, 'rows': rows}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['auto','cpu','xpu','cuda'], default='cpu')
    p.add_argument('--lengths', nargs='+', type=int, default=[32,128,256])
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--out', default='artifacts/benchmark.json')
    a = p.parse_args()
    report = run(a.device,a.lengths,a.steps,a.repeats,a.warmup,a.batch,a.seed,a.threads)
    path = Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'environment':report['environment'],'summary':report['summary']},indent=2))
