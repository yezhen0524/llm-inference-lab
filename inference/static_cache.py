"""Preallocated per-layer KV storage; inference only, fixed batch and capacity."""
import torch


class StaticLayerCache:
    def __init__(self, batch, heads, capacity, head_dim, *, device, dtype):
        if min(batch, heads, capacity, head_dim) < 1:
            raise ValueError('cache dimensions must be positive')
        shape = (batch, heads, capacity, head_dim)
        self.key = torch.empty(shape, device=device, dtype=dtype)
        self.value = torch.empty_like(self.key)
        self.length = 0

    def __getitem__(self, index):
        return (self.key, self.value)[index][..., :self.length, :]

    def append(self, key, value):
        expected = self.key.shape
        if (key.ndim != 4 or key.shape != value.shape or key.shape[:2] != expected[:2]
                or key.shape[-1] != expected[-1] or key.shape[-2] < 1
                or any(t.device != self.key.device or t.dtype != self.key.dtype for t in (key, value))):
            raise ValueError('incompatible cache append')
        end = self.length + key.shape[-2]
        if end > expected[-2]:
            raise ValueError('static cache capacity exceeded')
        self.key[..., self.length:end, :].copy_(key)
        self.value[..., self.length:end, :].copy_(value)
        self.length = end
        return self[0], self[1]

    @property
    def allocated_bytes(self):
        return 2 * self.key.numel() * self.key.element_size()

    @property
    def used_bytes(self):
        return 2 * self[0].numel() * self.key.element_size()


@torch.inference_mode()
def decode_static(model, prompt, steps, on_token=None, capacity=None):
    if steps < 1 or prompt.ndim != 2 or prompt.shape[1] < 1:
        raise ValueError('invalid generation dimensions')
    required = prompt.shape[1] + steps - 1
    capacity = required if capacity is None else capacity
    c = model.config
    if not required <= capacity <= c.max_seq:
        raise ValueError('capacity must cover generation and fit max_seq')
    dtype = model.token.weight.dtype
    past = tuple(StaticLayerCache(prompt.shape[0], c.heads, capacity, c.width//c.heads,
                                  device=prompt.device, dtype=dtype) for _ in range(c.layers))
    chunk = prompt
    emitted = []
    for i in range(steps):
        logits, past = model(chunk, past=past, use_cache=True, last_only=True)
        chunk = logits[:, -1:, :].argmax(dim=-1)
        emitted.append(chunk)
        if on_token is not None:
            on_token(i)
    return torch.cat(emitted, dim=1), past
