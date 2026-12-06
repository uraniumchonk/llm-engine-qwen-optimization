"""Recover the refusal direction r of an abliterated checkpoint from its own weights.

The abliteration in orcarouter/Qwen3.8-27B-Uncensored (README: W' = W - r(r^T W) on every
residual-writing matrix, embed_tokens edited in row space) leaves E' r = 0 for the embedding
and r^T W' = 0 for o_proj / linear_attn.out_proj / down_proj.  So r is the null direction
of E'^T E', checked against the FP8 matrices: |r^T W'| / |u^T W'| for random unit u.

Usage: python -I extract_refusal_dir.py <checkpoint dir> <out .npy>
Needs numpy and torch. refusal_dir_orcarouter_fp8.npy next to this file is its output on
orcarouter/Qwen3.8-27B-Uncensored-FP8 (2026-11-28). The sign of r is arbitrary;
x - a r (r^T x) does not depend on it.
"""
import json
import struct
import sys

import numpy as np
import torch

torch.set_num_threads(6)
ckpt, out = sys.argv[1].rstrip("/") + "/", sys.argv[2]
wm = json.load(open(ckpt + "model.safetensors.index.json"))["weight_map"]


def load(name):
    f = ckpt + wm[name]
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))[name]
    a, b = h["data_offsets"]
    dt = {"BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}[h["dtype"]]
    buf = np.memmap(f, dtype=np.uint8, mode="r", offset=8 + n + a, shape=(b - a,))
    return torch.frombuffer(bytearray(buf), dtype=dt).reshape(h["shape"])


emb_name = [k for k in wm if k.endswith("language_model.embed_tokens.weight")][0]
E = load(emb_name)
G = torch.zeros(E.shape[1], E.shape[1], dtype=torch.float64)
for i in range(0, E.shape[0], 16384):
    c = E[i : i + 16384].to(torch.float64)
    G += c.T @ c
del E
w, V = torch.linalg.eigh(G)
r = V[:, 0].clone()
print(f"embed Gram eigenvalues (smallest 4): {[f'{x:.4g}' for x in w[:4].tolist()]}; median {w.median().item():.4g}")
print(f"ratio smallest / second: {(w[0] / w[1]).item():.3g}")


def dequant(name):
    W = load(name).to(torch.float32)
    s = load(name + "_scale_inv").to(torch.float32)
    bs = 128
    return W * s.repeat_interleave(bs, 0)[: W.shape[0]].repeat_interleave(bs, 1)[:, : W.shape[1]]


g = torch.Generator().manual_seed(0)
U = torch.randn(64, r.numel(), generator=g, dtype=torch.float64)
U /= U.norm(dim=1, keepdim=True)
checks = [k[: -len(".weight")] for k in wm if k.endswith(".weight") and (
    k.endswith("layers.0.mlp.down_proj.weight") or k.endswith("layers.3.self_attn.o_proj.weight")
    or k.endswith("layers.40.linear_attn.out_proj.weight") or k.endswith("layers.63.mlp.down_proj.weight"))
    and "language_model" in k]
for base in checks:
    W = dequant(base + ".weight").to(torch.float64)
    nr = (r @ W).norm().item()
    nu = (U @ W).norm(dim=1)
    print(f"{base}: |r^T W'| = {nr:.4g}; random unit median {nu.median().item():.4g}; ratio {nr / nu.median().item():.3g}")
np.save(out, r.numpy().astype(np.float32))
print("saved", out)
