"""Decode-first chunked-prefill scheduler with actual grouped toy-decoder forwards."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
import time
import torch
from inference.device import synchronize


@dataclass
class Sequence:
    request: object
    prefilled: int = 0
    past: tuple | None = None
    emitted: list[int] = field(default_factory=list)
    first: int | None = None


@torch.inference_mode()
def schedule_chunked(model, requests, slots, kv_budget, token_budget, chunk_cap, *, skip_unused_logits=False, select_mixed_rows=False):
    """Strict FCFS admission; reserve full worst-case KV, prioritize active decode.

    Prefill chunks fill remaining token budget in admission order. Each request
    has at most one forward per tick. No ragged kernels, preemption, or paged KV.
    Logical arrival ticks are not physical time; synchronized elapsed is CPU/GPU
    scheduler computation only. Tests and measurements currently CPU only.
    """
    c=model.config
    if min(slots,kv_budget,token_budget,chunk_cap)<1 or slots>token_budget:
        raise ValueError('invalid budgets')
    def reserve(r): return len(r.prompt)+r.steps-1
    if len({r.id for r in requests})!=len(requests) or any(r.arrival<0 or r.steps<1 or not r.prompt or reserve(r)>min(kv_budget,c.max_seq) or any(t<0 or t>=c.vocab for t in r.prompt) for r in requests):
        raise ValueError('invalid or unreservable request')
    incoming=deque(sorted(requests,key=lambda r:r.arrival));waiting=deque();active=[];finished=[];trace=[]
    device=next(model.parameters()).device
    synchronize(device);start=time.perf_counter();tick=0
    while incoming or waiting or active:
        if not active and not waiting and incoming: tick=max(tick,incoming[0].arrival)
        while incoming and incoming[0].arrival<=tick: waiting.append(incoming.popleft())
        admitted=[];reserved=sum(reserve(s.request) for s in active)
        while waiting and len(active)<slots and reserved+reserve(waiting[0])<=kv_budget:
            r=waiting.popleft();reserved+=reserve(r);active.append(Sequence(r));admitted.append(r.id)
        groups=defaultdict(list);remaining=token_budget;plan=[]
        # Decode consumes one input token for each request with a completed prefill.
        for s in active:
            if s.prefilled==len(s.request.prompt):
                plan.append((s,torch.tensor([[s.emitted[-1]]],device=device),False));remaining-=1
        # One chunk per eligible prefill per tick; unused budget is allowed.
        for s in active:
            if s.prefilled==len(s.request.prompt) or remaining==0: continue
            n=min(chunk_cap,remaining,len(s.request.prompt)-s.prefilled)
            ids=torch.tensor([s.request.prompt[s.prefilled:s.prefilled+n]],device=device)
            plan.append((s,ids,True));remaining-=n
        if not plan: raise RuntimeError('scheduler made no progress')
        for s,ids,is_prefill in plan:
            offset=0 if s.past is None else s.past[0][0].shape[-2]
            groups[(offset,ids.shape[-1])].append((s,ids,is_prefill))
        events=[]
        for (offset,n),group in groups.items():
            if len(group)==1:
                s,ids,_=group[0];past=s.past
            else:
                ids=torch.cat([x[1] for x in group],dim=0)
                past=None if offset==0 else tuple(tuple(torch.cat([x[0].past[i][j] for x in group],dim=0) for j in (0,1)) for i in range(c.layers))
            # Only skip if no member of this equal-shape group emits this round.
            if not select_mixed_rows:
                skip = skip_unused_logits and all(prefill and seq.prefilled+n<len(seq.request.prompt) for seq,_,prefill in group)
                logits,cache=model(ids,past=past,use_cache=True,last_only=True,cache_only=skip)
                tokens=[None]*len(group) if skip else logits[:,-1].argmax(dim=-1).tolist()
            else:
                emit_rows = [i for i,(seq,_,prefill) in enumerate(group)
                             if not prefill or seq.prefilled+n == len(seq.request.prompt)]
                skip = not emit_rows
                mixed = 0 < len(emit_rows) < len(group)
                kwargs = {}
                if mixed:
                    kwargs["output_rows"] = torch.tensor(emit_rows, device=device, dtype=torch.long)
                logits,cache = model(ids,past=past,use_cache=True,last_only=True,cache_only=skip,**kwargs)
                tokens = [None] * len(group)
                if not skip:
                    selected = logits[:,-1].argmax(dim=-1).tolist()
                    if mixed:
                        for idx,token in zip(emit_rows,selected):
                            tokens[idx] = token
                    else:
                        tokens = selected
            for i,((s,_,is_prefill),token) in enumerate(zip(group,tokens)):
                s.past=cache if len(group)==1 else tuple(tuple(t[i:i+1].clone() for t in pair) for pair in cache)
                if is_prefill: s.prefilled+=n
                emits=s.prefilled==len(s.request.prompt)
                if emits:
                    s.emitted.append(token)
                    if s.first is None: s.first=tick+1
                events.append(dict(id=s.request.id,phase='prefill' if is_prefill else 'decode',input_tokens=n,prefilled=s.prefilled,emitted=int(emits)))
        completed=[]
        for s in active:
            if len(s.emitted)==s.request.steps:
                completed.append(s.request.id)
                finished.append(dict(id=s.request.id,arrival=s.request.arrival,first_tick=s.first,finish_tick=tick+1,output=s.emitted))
        trace.append(dict(tick=tick,admitted=admitted,active=len(active),reserved=reserved,input_tokens=token_budget-remaining,forwards=len(groups),events=events,completed=completed))
        active=[s for s in active if s.request.id not in completed];tick+=1
    synchronize(device)
    return dict(elapsed_seconds=time.perf_counter()-start,finish_tick=tick,requests=finished,trace=trace)
