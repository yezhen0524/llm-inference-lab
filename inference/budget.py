"""Conservative FCFS KV reservation; actual forward computation, not a GPU allocator."""
from collections import defaultdict, deque
import time
import torch
from inference.device import synchronize
from inference.scheduler import State


@torch.inference_mode()
def schedule_budget(model, requests, slots, kv_budget, token_budget, *, singleton_fastpath=False, profile=False):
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
    if profile and device.type != "cpu":
        raise ValueError("phase timers currently support CPU only")
    phases = dict(pack=0., forward=0., unpack=0.)
    copied_bytes = 0
    singleton_groups = 0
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
            single = len(group) == 1
            singleton_groups += int(single)
            direct = singleton_fastpath and single
            stamp = time.perf_counter() if profile else 0.
            if direct:
                chunks, past = group[0].chunk, group[0].past
            else:
                chunks = torch.cat([s.chunk for s in group], dim=0)
                past = None if offset == 0 else tuple(tuple(torch.cat([s.past[i][j] for s in group], dim=0) for j in (0,1)) for i in range(c.layers))
                if past is not None:
                    copied_bytes += sum(t.numel()*t.element_size() for pair in past for t in pair)
            if profile:
                phases['pack'] += time.perf_counter()-stamp
                stamp = time.perf_counter()
            logits, cache = model(chunks, past=past, use_cache=True, last_only=True)
            if profile:
                phases['forward'] += time.perf_counter()-stamp
                stamp = time.perf_counter()
            for i, (s, token) in enumerate(zip(group, logits[:, -1].argmax(dim=-1).tolist())):
                s.emitted.append(token)
                s.chunk = torch.tensor([[token]], device=device)
                if direct:
                    s.past = cache  # sole owner; no batch storage to split
                else:
                    s.past = tuple(tuple(t[i:i+1].clone() for t in pair) for pair in cache)
                    copied_bytes += sum(t.numel()*t.element_size() for pair in s.past for t in pair)
                if s.first is None: s.first = tick+1
            if profile:
                phases['unpack'] += time.perf_counter()-stamp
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
    elapsed = time.perf_counter()-start
    if profile:
        phases["other"] = max(0., elapsed-sum(phases.values()))
    return dict(elapsed_seconds=elapsed, finish_tick=tick, requests=finished, trace=trace,
                singleton_groups=singleton_groups, scheduler_kv_copy_bytes=copied_bytes,
                phase_seconds=phases if profile else None)
