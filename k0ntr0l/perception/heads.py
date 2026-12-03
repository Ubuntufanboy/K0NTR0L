"""K0NTR0L's small trained heads on top of a frozen pretrained vision encoder.

  * Statement scorer (mini VL-JEPA-style): a free-text statement, embedded by a frozen sentence encoder,
    becomes a query that cross-attends over the frozen patch tokens of the current + previous frame and
    predicts P(statement is true now). Any wording works; wording close to the training vocabulary works best.
  * Skill policy (System 1 driving): a query built from the skill conditioning vector (e.g. speed, lane)
    cross-attends over the same tokens and outputs controller buttons (steer L/0/R, throttle brake/coast/accel).

Both share one token projection, so the per-frame cost is: encoder + one projection + a few attention reads.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class XRead(nn.Module):
    """Multi-head cross-attention read: queries (B,Q,d) over memory (B,N,d)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, q, mem, k=None, v=None):
        B, Q, d = q.shape
        h = self.h
        qq = self.q(q).view(B, Q, h, d // h).transpose(1, 2)
        kk = (k if k is not None else self.k(mem)).view(B, -1, h, d // h).transpose(1, 2)
        vv = (v if v is not None else self.v(mem)).view(B, -1, h, d // h).transpose(1, 2)
        z = F.scaled_dot_product_attention(qq, kk, vv)
        return self.o(z.transpose(1, 2).reshape(B, Q, d))


class K0NTR0LHead(nn.Module):
    def __init__(self, n_tok: int, vis_dim: int, txt_dim: int, cond_dim: int, d: int = 128, heads: int = 4,
                 n_frames: int = 2):
        super().__init__()
        self.cfg = dict(n_tok=n_tok, vis_dim=vis_dim, txt_dim=txt_dim, cond_dim=cond_dim, d=d, heads=heads,
                        n_frames=n_frames)
        self.norm = nn.LayerNorm(vis_dim)
        self.proj = nn.Linear(vis_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, 1, n_tok, d))
        self.time = nn.Parameter(torch.zeros(1, n_frames, 1, d))
        self.mem_norm = nn.LayerNorm(d)
        # statement scorer
        self.q_txt = mlp(txt_dim, 2 * d, d)
        self.read_s = XRead(d, heads)
        self.read_s2 = XRead(d, heads)
        self.out_s = mlp(2 * d, d, 1)
        # skill policy
        self.q_pol = mlp(cond_dim, d, 2 * d)
        self.read_p = XRead(d, heads)
        self.out_p = mlp(3 * d, d, 6)
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)   # set by calibration

    def memory(self, toks: torch.Tensor) -> torch.Tensor:
        """toks: (B, T, N, vis_dim) frozen tokens for [now, prev, ...] -> (B, T*N, d)."""
        B, T, N, _ = toks.shape
        h = self.proj(self.norm(toks.float())) + self.pos + self.time[:, :T]
        return self.mem_norm(h.reshape(B, T * N, -1))

    def score(self, mem: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        """mem (B,M,d); q_emb (Q,txt) shared or (B,Q,txt) per-sample -> logits (B,Q)."""
        B = mem.shape[0]
        q = self.q_txt(q_emb)
        if q.dim() == 2:
            q = q.unsqueeze(0).expand(B, -1, -1)
        k, v = self.read_s.k(mem), self.read_s.v(mem)
        z = q + self.read_s(q, mem, k, v)
        z = z + self.read_s2(z, mem)
        return self.out_s(torch.cat([z, q], -1)).squeeze(-1)

    def policy(self, mem: torch.Tensor, cond: torch.Tensor):
        """cond (B, cond_dim) -> steer logits (B,3) [L,0,R], throttle logits (B,3) [brake,coast,accel]."""
        q = self.q_pol(cond).view(cond.shape[0], 2, -1)
        z = self.read_p(q, mem)
        out = self.out_p(torch.cat([z.flatten(1), q[:, 0]], -1))
        return out[:, :3], out[:, 3:]

    def save(self, path: str, extra: dict):
        torch.save({"cfg": self.cfg, "state": self.state_dict(), **extra}, path)

    @staticmethod
    def load(path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = K0NTR0LHead(**ck["cfg"])
        m.load_state_dict(ck["state"])
        return m.eval(), ck
