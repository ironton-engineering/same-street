"""The EdenLive transformer rewritten for streaming: same weights and maths, no copying of its short-term memory.

Keys and values sit in a ring: a fixed start (`sink`) and slots that are overwritten oldest first. Attention does not care
about the order of keys, so instead of shifting gigabytes each chunk, only the position table is reordered.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rot(x, cos, sin):
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def text(self, t):
        a = self.b.attn2
        return (a.norm_k(a.to_k(t)).unflatten(2, (a.heads, -1)).transpose(1, 2), a.to_v(t).unflatten(2, (a.heads, -1)).transpose(1, 2))

    def forward(self, x, e, tk, tv, K, V, at, qc, qs, kc, ks):
        """x 1 L C; e 1 1|L 6 C; K, V 1 heads tokens dim, written in place at token numbers `at`; as many tokens are attended as kc has."""
        b, a = self.b, self.b.attn1
        s1, c1, g1, s2, c2, g2 = (b.scale_shift_table[:, None] + e.float()).unbind(2)
        h = (b.norm1(x.float()) * (1 + c1) + s1).type_as(x)
        q = a.norm_q(a.to_q(h)).unflatten(2, (a.heads, -1)).transpose(1, 2)
        k = a.norm_k(a.to_k(h)).unflatten(2, (a.heads, -1)).transpose(1, 2)
        v = a.to_v(h).unflatten(2, (a.heads, -1)).transpose(1, 2)
        K.index_copy_(2, at, k)
        V.index_copy_(2, at, v)
        seen = kc.shape[0]
        h = F.scaled_dot_product_attention(_rot(q, qc, qs).type_as(v), _rot(K[:, :, :seen], kc, ks).type_as(v), V[:, :, :seen])
        x = (x.float() + a.to_out[0](h.transpose(1, 2).flatten(2)) * g1).type_as(x)
        a = b.attn2
        h = b.norm2(x.float()).type_as(x)
        q = a.norm_q(a.to_q(h)).unflatten(2, (a.heads, -1)).transpose(1, 2)
        x = x + a.to_out[0](F.scaled_dot_product_attention(q, tk, tv).transpose(1, 2).flatten(2))
        h = (b.norm3(x.float()) * (1 + c2) + s2).type_as(x)
        return (x.float() + b.ffn(h).float() * g2).type_as(x)


class FastDiT:
    def __init__(self, dit, n: int, window: int, sink: int, compile: bool = True):
        assert window % n == 0 and sink % n == 0 and sink + n < window
        self.d, self.n, self.window, self.sink, self.type = dit, n, window, sink, dit.patch_embedding.weight.dtype
        self.blocks = [Block(b) for b in dit.blocks]
        self.fast = [Block(b) for b in dit.blocks] if compile else self.blocks
        if compile:
            torch._dynamo.config.recompile_limit = 64
            for b in self.fast:
                b.compile(fullgraph=True, dynamic=False)
        self.K = None

    def set_text(self, text):
        t = self.d.condition_embedder.text_embedder(text)
        self.txt = [b.text(t) for b in self.blocks]

    def begin(self):
        self.done = 0          # chunks finished

    def _table(self, h, w, dev):
        r = self.d.rope
        cos, sin = (t.to(dev).float().split([r.t_dim, r.h_dim, r.w_dim], 1) for t in (r.freqs_cos, r.freqs_sin))
        f = self.window
        def grid(t, step):
            p = (t[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1), t[1][:h].view(1, h, 1, -1).expand(f, h, w, -1), t[2][:w].view(1, 1, w, -1).expand(f, h, w, -1))
            return torch.cat(p, -1).reshape(f * h * w, -1)[:, step::2]
        self.cos, self.sin = grid(cos, 0), grid(sin, 1)

    def put(self, z, ctrl):
        """Overwrite the fixed start of the memory with other clean latents, `sink` of them."""
        assert self.done >= self.sink // self.n
        for i in range(self.sink // self.n):
            a = slice(i * self.n, (i + 1) * self.n)
            self(z[:, :, a], torch.zeros(1, device=z.device), ctrl[:, :, a], False, only=i)

    def __call__(self, z, t, ctrl, last: bool, only: int | None = None):
        """One pass over the current chunk. t: one noise level, one per latent frame, or one per token. last: the chunk is final after this pass."""
        d, n = self.d, self.n
        h, w = z.shape[-2] // 2, z.shape[-1] // 2
        per = h * w * n
        if self.K is None:
            a = d.blocks[0].attn1
            size = (1, a.heads, per * (self.window // n), d.config.attention_head_dim)
            self.K = [torch.zeros(size, dtype=self.type, device=z.device) for _ in self.blocks]
            self.V = [torch.zeros(size, dtype=self.type, device=z.device) for _ in self.blocks]
            self._table(h, w, z.device)
        slots, fixed = self.window // n, self.sink // n
        full = self.done >= slots - 1
        slot = self.done if self.done < slots else fixed + (self.done - fixed) % (slots - fixed)
        if only is not None:
            slot, place = only, list(range(only + 1))
        elif self.done < slots:
            place = list(range(self.done + 1))                                       # slot -> position
        else:
            age = [(s - slot - 1) % (slots - fixed) for s in range(fixed, slots)]      # 0 oldest .. newest is this chunk
            place = list(range(fixed)) + [fixed + v for v in age]
        idx = torch.tensor([p * per for p in place], device=z.device)[:, None] + torch.arange(per, device=z.device)
        kc, ks = self.cos[idx.flatten()], self.sin[idx.flatten()]
        qc, qs = self.cos[idx[slot]], self.sin[idx[slot]]
        x = d.patch_embedding(torch.cat([z.to(self.type), ctrl.to(self.type)], 1)).flatten(2).transpose(1, 2)
        at = torch.arange(slot * per, slot * per + per, device=z.device)
        many = t.numel() > 1
        t = t.flatten().repeat_interleave(h * w) if t.numel() == n and many else t.flatten()
        te = d.condition_embedder.timesteps_proj(t)
        if many:
            te = te[None]
        te = d.condition_embedder.time_embedder(te.to(next(d.condition_embedder.time_embedder.parameters()).dtype)).to(self.type)
        pr = d.condition_embedder.time_proj(d.condition_embedder.act_fn(te).to(d.condition_embedder.time_proj.weight.dtype))
        e = pr.unflatten(-1, (6, -1)) if many else pr.unflatten(-1, (6, -1))[:, None]
        te = te if many else te[:, None]
        run = self.fast if full and t.numel() != n * h * w * int(self.done == 0) else self.blocks
        if only is not None:                                                           # a chunk that sees nothing but itself
            kc, ks, at, run = qc, qs, at - slot * per, self.blocks
        for b, (tk, tv), K, V in zip(run, self.txt, self.K, self.V):
            if only is not None:
                K, V = (m[:, :, slot * per:(slot + 1) * per] for m in (K, V))
            x = b(x, e, tk, tv, K, V, at, qc, qs, kc, ks)
        if only is not None:
            return None
        shift, scale = (d.scale_shift_table[:, None] + te[:, :, None]).unbind(2)
        x = d.proj_out((d.norm_out(x.float()) * (1 + scale) + shift).type_as(x))
        x = x.reshape(1, n, h, w, 1, 2, 2, -1).permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        if last:
            self.done += 1
        return x.float()
