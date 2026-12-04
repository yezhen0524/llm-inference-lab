"""A small randomly initialized causal decoder for controlled systems experiments.

This is not a pretrained language model. Caches are dynamic concatenation or fixed preallocation, not PagedAttention.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from inference.static_cache import StaticLayerCache


@dataclass(frozen=True)
class Config:
    vocab: int = 1024
    width: int = 128
    heads: int = 4
    layers: int = 2
    max_seq: int = 2048

    def __post_init__(self):
        if min(self.vocab, self.width, self.heads, self.layers, self.max_seq) < 1 or self.width % self.heads:
            raise ValueError('invalid model dimensions')


class CausalAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c.heads
        self.d = c.width // c.heads
        self.qkv = nn.Linear(c.width, c.width*3)
        self.out = nn.Linear(c.width, c.width)

    def forward(self, x, past=None):
        b, t, w = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.h, self.d).permute(2, 0, 3, 1, 4).unbind(0)
        offset = 0 if past is None else past[0].shape[-2]
        if isinstance(past, StaticLayerCache):
            k, v = past.append(k, v)
        elif past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        # For cached multi-token chunks, absolute positions preserve the causal mask.
        qi = torch.arange(offset, offset+t, device=x.device)[:, None]
        kj = torch.arange(offset+t, device=x.device)[None, :]
        score = (q @ k.transpose(-2, -1)) / math.sqrt(self.d)
        score = score.masked_fill(kj > qi, float('-inf'))
        y = torch.softmax(score, dim=-1) @ v
        return self.out(y.transpose(1, 2).reshape(b, t, w)), past if isinstance(past, StaticLayerCache) else (k, v)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.width)
        self.attn = CausalAttention(c)
        self.norm2 = nn.LayerNorm(c.width)
        self.ff = nn.Sequential(nn.Linear(c.width, 4*c.width), nn.GELU(), nn.Linear(4*c.width, c.width))

    def forward(self, x, past):
        y, cache = self.attn(self.norm1(x), past)
        x = x + y
        return x + self.ff(self.norm2(x)), cache


class Decoder(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(config.vocab, config.width)
        self.pos = nn.Embedding(config.max_seq, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.lm_head = nn.Linear(config.width, config.vocab, bias=False)

    def forward(self, ids, past=None, use_cache=False, last_only=False, cache_only=False, output_rows=None):
        if ids.ndim != 2 or ids.shape[1] < 1: raise ValueError('ids must be nonempty [batch, seq]')
        if past is not None and not use_cache: raise ValueError('past requires use_cache=True')
        if cache_only and not use_cache: raise ValueError('cache_only requires use_cache=True')
        offset = 0 if past is None else past[0][0].shape[-2]
        if offset + ids.shape[1] > self.config.max_seq: raise ValueError('context exceeds max_seq')
        positions = torch.arange(offset, offset+ids.shape[1], device=ids.device)
        x = self.token(ids) + self.pos(positions)
        caches = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, None if past is None else past[i])
            if use_cache: caches.append(cache)
        # Intermediate prefill needs the layer KV tensors, not final vocabulary logits.
        if cache_only:
            return None, tuple(caches)
        if output_rows is not None:
            if not last_only or not use_cache:
                raise ValueError('output_rows requires last_only and use_cache')
            x = x.index_select(0, output_rows)
        # Only the last logits are needed for next-token decoding.
        return self.lm_head(self.norm(x[:, -1:] if last_only else x)), tuple(caches) if use_cache else None


def cache_bytes(past):
    return sum(t.numel()*t.element_size() for pair in past for t in pair) if past else 0


@torch.inference_mode()
def decode(model, prompt, steps, use_cache, on_token=None):
    if steps < 1: raise ValueError('steps must be positive')
    ids = prompt
    past = None
    emitted = []
    for i in range(steps):
        chunk = ids if i == 0 or not use_cache else emitted[-1]
        logits, past = model(chunk, past=past, use_cache=use_cache, last_only=True)
        nxt = logits[:, -1:, :].argmax(dim=-1)
        emitted.append(nxt)
        if not use_cache: ids = torch.cat((ids, nxt), dim=1)
        if on_token is not None: on_token(i)
    return torch.cat(emitted, dim=1), past
