#!/usr/bin/env python
"""Load a Tape-exported GPT checkpoint in PyTorch and verify parity.

The C++ example (example/example1.cpp) trains a compact GPT, switches to FP32,
and writes example/build/gpt.safetensors containing:
  * the FP32 parameters (PyTorch state_dict names)
  * the FP32 gradients after one backward pass  (grad.<name>)
  * reference logits and loss                  (ref.logits / ref.loss)

This script rebuilds the identical model in PyTorch, loads the safetensors
weights, and compares forward logits/loss and backward gradients.
"""
import argparse
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def gelu_tanh(x):
    c = 0.7978845608028654
    return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * x * x * x)))


class Attn(nn.Module):
    def __init__(self, d, h, dh):
        super().__init__()
        self.h, self.dh = h, dh
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, B, S):
        q = self.q_proj(x).view(B, S, self.h, self.dh).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.h, self.dh).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.h, self.dh).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        mask = torch.tril(torch.ones(S, S, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))
        p = torch.softmax(scores, dim=-1)
        o = (p @ v).transpose(1, 2).reshape(B * S, -1)
        return self.out_proj(o)


class MLP(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.fc1 = nn.Linear(d, f)
        self.fc2 = nn.Linear(f, d)

    def forward(self, x):
        return self.fc2(gelu_tanh(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d, h, dh, f, eps):
        super().__init__()
        self.ln1 = RMSNorm(d, eps)
        self.attn = Attn(d, h, dh)
        self.ln2 = RMSNorm(d, eps)
        self.mlp = MLP(d, f)

    def forward(self, x, B, S):
        x = x + self.attn(self.ln1(x), B, S)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        L, V, S, D, H, Dh, F = (cfg["layers"], cfg["V"], cfg["S"], cfg["D"],
                                cfg["H"], cfg["Dh"], cfg["F"])
        assert D == H * Dh
        self.tok_emb = nn.Embedding(V, D)
        self.pos_emb = nn.Embedding(S, D)
        self.blocks = nn.ModuleList([Block(D, H, Dh, F, cfg["eps"]) for _ in range(L)])
        self.ln_f = RMSNorm(D, cfg["eps"])

    def forward(self, ids, targets, B, S):
        pos = torch.arange(S, device=ids.device).repeat(B)
        x = self.tok_emb(ids.view(B, S)) + self.pos_emb(pos.view(B, S))
        x = x.reshape(B * S, self.cfg["D"])
        for blk in self.blocks:
            x = blk(x, B, S)
        h = self.ln_f(x)
        logits = F.linear(h, self.tok_emb.weight)  # tied head
        loss = F.cross_entropy(logits, targets) if targets is not None else None
        return logits, loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="example/build")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--atol", type=float, default=5e-4)
    a = ap.parse_args()
    torch.set_num_threads(8)
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")

    with open(os.path.join(a.dir, "gpt_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(a.dir, "gpt_batch.json"), "r", encoding="utf-8") as f:
        batch = json.load(f)

    st = load_file(os.path.join(a.dir, "gpt.safetensors"))
    weights = {k: v for k, v in st.items() if not k.startswith(("grad.", "ref."))}
    model = GPT(cfg).to(dev)
    sd = model.state_dict()
    print(f"checkpoint: {len(weights)} tensors (safetensors), model: {len(sd)} tensors")
    missing = sorted(set(sd) - set(weights))
    extra = sorted(set(weights) - set(sd))
    if missing or extra:
        print("  missing:", missing)
        print("  extra  :", extra)
        raise SystemExit("state_dict key mismatch")
    model.load_state_dict({k: v.to(dev) for k, v in weights.items()}, strict=True)

    ids = torch.tensor(batch["ids"], dtype=torch.long, device=dev)
    tgt = torch.tensor(batch["targets"], dtype=torch.long, device=dev)
    ref_logits = st["ref.logits"].to(dev).float()
    ref_loss = float(st["ref.loss"].item())

    B, S = cfg["B"], cfg["S"]
    logits, loss = model(ids, tgt, B, S)
    dlog = (logits.detach() - ref_logits).abs()
    loss_diff = abs(float(loss.item()) - ref_loss)

    model.zero_grad()
    loss.backward()
    worst = (0.0, "")
    grad_rows = []
    for name, p in model.named_parameters():
        g = st["grad." + name].to(dev).float()
        if p.grad is None:
            print("  missing grad for", name)
            continue
        d = (p.grad - g).abs().max().item()
        grad_rows.append((d, name))
        if d > worst[0]:
            worst = (d, name)
    grad_rows.sort(reverse=True)

    print(f"logits  max|Δ| = {dlog.max().item():.3e}   mean|Δ| = {dlog.mean().item():.3e}")
    print(f"loss    |Δ|    = {loss_diff:.3e}   (Tape {ref_loss:.6f} / torch {float(loss.item()):.6f})")
    print("gradients (worst 5):")
    for d, n in grad_rows[:5]:
        print(f"  {n:<32} {d:.3e}")

    ok = (dlog.max().item() < a.atol and loss_diff < a.atol and
          worst[0] < a.atol)
    print(("PASS" if ok else "FAIL") +
          f": Tape weights reproduce exactly in PyTorch (atol {a.atol:g})")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
