"""Conservative FCFS KV reservation; actual forward computation, not a GPU allocator."""
from collections import defaultdict, deque
import time
import torch
from inference.device import synchronize
from inference.scheduler import State


@torch.inference_mode()
def schedule_budget(model, requests, slots, kv_budget, token_budget):
    """Reserve worst-case consumed KV tokens; cap input tokens processed per tick.

    Strict FCFS (no bypass); full prompt must fit token_budget. Active decode
    steps run before new prefills. All limits are logical, not allocator peaks.
    """
    c = model.config
    if min(slots, kv_budget, token_budget) < 1 or slots > token_budget:
        raise ValueError('invalid budgets: slots must fit decode token budget')
    if len({r.id for r in requests}) != len(requests):
        raise ValueError('duplicate request ID')
    def reserve(r): return len(r.prompt) + r.steps - 1
    if any(r.arrival < 0 or r.steps < 1 or not r.prompt or
           reserve(r) > min(c.max_seq, kv_budget) or len(r.prompt) > token_budget or
           any(t < 0 or t >= c.vocab for t in r.prompt) for r in requests):
        raise ValueError('request cannot fit budgets or model')
    incoming = deque(sorted(requests, key=lambda r: r.arrival))
    waiting, active, finished, trace = deque(), [], [], []
    device = next(model.parameters()).device
    synchronize(device)
    start = time.perf_counter()
    tick = 0
    while incoming or waiting or active:
        if not active and not waiting and incoming:
            tick = max(tick, incoming[0].arrival)
        while incoming and incoming[0].arrival <= tick:
            waiting.append(incoming.popleft())
        reserved = sum(reserve(s.request) for s in active)
        used_tokens = len(active)  # one decode input token for each survivor
        admitted = []
        while waiting and len(active) < slots:
            r = waiting[0]
            if reserved + reserve(r) > kv_budget or used_tokens + len(r.prompt) > token_budget:
                break
            waiting.popleft()
            reserved += reserve(r); used_tokens += len(r.prompt)
            active.append(State(r, torch.tensor([r.prompt], device=device)))
            admitted.append(r.id)
        groups = defaultdict(list)
        for s in active:
            offset = 0 if s.past is None else s.past[0][0].shape[-2]
            groups[(offset, s.chunk.shape[-1])].append(s)
        for (offset, _), group in groups.items():
            chunks = torch.cat([s.chunk for s in group], dim=0)
            past = None if offset == 0 else tuple(tuple(torch.cat([s.past[i][j] for s in group], dim=0) for j in (0,1)) for i in range(c.layers))
            logits, cache = model(chunks, past=past, use_cache=True, last_only=True)
            for i, (s, token) in enumerate(zip(group, logits[:, -1].argmax(dim=-1).tolist())):
                s.emitted.append(token)
                s.chunk = torch.tensor([[token]], device=device)
                s.past = tuple(tuple(t[i:i+1].clone() for t in pair) for pair in cache)
                if s.first is None: s.first = tick+1
        completed = []
        for s in active:
            if len(s.emitted) == s.request.steps:
                completed.append(s.request.id)
                finished.append(dict(id=s.request.id, output=s.emitted, first_tick=s.first, finish_tick=tick+1))
        trace.append(dict(tick=tick, admitted=admitted, active=len(active), reserved=reserved,
                          input_tokens=used_tokens, forwards=len(groups), completed=completed))
        active = [s for s in active if s.request.id not in completed]
        tick += 1
    synchronize(device)
    return dict(elapsed_seconds=time.perf_counter()-start, finish_tick=tick, requests=finished, trace=trace)
