"""Iteration-level FCFS scheduling with actual toy-decoder forwards.

Ticks are logical scheduling rounds, not milliseconds. Equal-shape requests
share a forward; other shapes form separate microbatches. No paged KV allocator.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field
import torch


@dataclass(frozen=True)
class Request:
    id: str
    arrival: int
    prompt: tuple[int, ...]
    steps: int


@dataclass
class State:
    request: Request
    chunk: torch.Tensor
    past: tuple | None = None
    emitted: list[int] = field(default_factory=list)
    first: int | None = None


@torch.inference_mode()
def schedule(model, requests, capacity, policy):
    if capacity < 1 or policy not in ('static', 'continuous'):
        raise ValueError('invalid scheduler configuration')
    if len({r.id for r in requests}) != len(requests):
        raise ValueError('duplicate request ID')
    c = model.config
    if any(r.arrival < 0 or r.steps < 1 or not r.prompt or
           len(r.prompt)+r.steps-1 > c.max_seq or
           any(t < 0 or t >= c.vocab for t in r.prompt) for r in requests):
        raise ValueError('invalid request')
    incoming = deque(sorted(requests, key=lambda r:r.arrival))
    waiting, active, finished, trace = deque(), [], [], []
    device = next(model.parameters()).device
    tick = 0
    while incoming or waiting or active:
        if not active and not waiting and incoming:
            tick = max(tick, incoming[0].arrival)
        while incoming and incoming[0].arrival <= tick:
            waiting.append(incoming.popleft())
        admitted = []
        if policy == 'continuous' or not active:
            while waiting and len(active) < capacity:
                r = waiting.popleft()
                active.append(State(r, torch.tensor([r.prompt],device=device)))
                admitted.append(r.id)
        groups = defaultdict(list)
        for s in active:
            offset = 0 if s.past is None else s.past[0][0].shape[-2]
            groups[(offset,s.chunk.shape[-1])].append(s)
        for (offset,_), group in groups.items():
            chunks = torch.cat([s.chunk for s in group],dim=0)
            past = None if offset == 0 else tuple(tuple(torch.cat([s.past[layer][kv] for s in group],dim=0) for kv in (0,1)) for layer in range(c.layers))
            logits, cache = model(chunks,past=past,use_cache=True,last_only=True)
            tokens = logits[:,-1,:].argmax(dim=-1).tolist()
            for i,(s,token) in enumerate(zip(group,tokens)):
                s.emitted.append(token)
                s.chunk = torch.tensor([[token]],device=device)
                # Own each cache to avoid retaining completed batch storage via views.
                s.past = tuple(tuple(t[i:i+1].clone() for t in pair) for pair in cache)
                if s.first is None: s.first = tick+1
        completed = []
        survivors = []
        for s in active:
            r = s.request
            if len(s.emitted) == r.steps:
                completed.append(r.id)
                finished.append(dict(id=r.id,arrival=r.arrival,first_tick=s.first,finish_tick=tick+1,output=s.emitted))
            else: survivors.append(s)
        trace.append(dict(tick=tick,admitted=admitted,active=[s.request.id for s in active],groups=[len(g) for g in groups.values()],completed=completed))
        active = survivors
        tick += 1
    return dict(policy=policy,capacity=capacity,finish_tick=tick,requests=finished,trace=trace)
