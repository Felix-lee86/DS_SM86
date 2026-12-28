#!/usr/bin/env python3
"""DFly2.1 골든 (사용: HY41_DFLY_DUMP=<dir> 로 hy41_gate_dfly_dynamic 실행 후 python3 dfly_golden.py <dir>): AngelSpec 공식 수식(FP32, BF16 가중치)으로 Rust 덤프(r{i}_*.bin)를 재계산해 비교.

공식 근거(Tencent/AngelSpec):
- MTPFusion(fuse012): fused = eh_proj([enorm(anchor_emb), hnorm(target_norm(h_{a-1}))]); slot0/1/2 += gate/gate1/gate2 * fused
- 5층: MLA(q_a→norm→q_b, kv_a→norm, GPTJ RoPE θ=1e7) + 타깃 KV + block causal + sink, attn*sigmoid(linear_gate(h)),
  o_proj → post_proj_norm → 잔차, post_attention_layernorm → SwiGLU → 잔차, final_norm
- LogitCorrection: low = down(silu(g(cat))*u(cat)) * slot_scale[s], cat=[hidden_norm(h), embed_norm(prev_emb)]
- Confidence: sigmoid(proj([h_final, low]))
"""
import glob, json, math, os, re, sys
import numpy as np
import torch
from safetensors import safe_open

MD = os.environ.get("HY41_MODEL_DIR", "/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw")
DUMP = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dfly_dump"
D, V, EPS, THETA = 3072, 120832, 1e-5, 1e7
idx = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
P = "model.dfly_layers."
_files = {}


def W(name):
    f = idx[name]
    if f not in _files:
        _files[f] = safe_open(f"{MD}/{f}", framework="pt")
    return _files[f].get_tensor(name).float()


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):  # GPTJ interleaved, x[..., 64]
    i = torch.arange(32, dtype=torch.float64)
    inv = 1.0 / (THETA ** (i / 32.0))
    ang = pos.double()[:, None] * inv[None]
    c, s = torch.cos(ang).float(), torch.sin(ang).float()
    sh = [1] * (x.dim() - 2)
    c = c.view(x.shape[0], *sh, 32); s = s.view(x.shape[0], *sh, 32)
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = a * c - b * s
    out[..., 1::2] = a * s + b * c
    return out


def rd(pre, tag, dt=np.float32):
    return np.fromfile(f"{pre}_{tag}.bin", dtype=dt)


def cos(a, b):
    a = a.double().flatten(); b = b.double().flatten()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30)), float((a - b).abs().max())


def run(pre):
    meta = open(f"{pre}_meta.bin").read()
    m = dict(re.findall(r"(\w+)=(\[[^\]]*\]|\S+)", meta))
    start, k = int(m["start"]), int(m["k"])
    drafts = json.loads(m["drafts"])
    x0 = torch.from_numpy(rd(pre, "x0")).view(k, D)
    th = torch.from_numpy(rd(pre, "th"))
    x = x0.clone()
    fused = W(P + "mtp_fusion.eh_proj.weight") @ torch.cat(
        [rms(x0[0], W(P + "mtp_fusion.enorm.weight")), rms(th, W(P + "mtp_fusion.hnorm.weight"))])
    for r, g in enumerate(["gate", "gate1", "gate2"][: min(k, 3)]):
        x[r] += W(P + "mtp_fusion." + g) * fused
    pos = torch.arange(start, start + k)
    res = {}
    for d in range(5):
        p = f"{P}{d}.self_attn."
        h = rms(x, W(f"{P}{d}.input_layernorm.weight"))
        q = rms(h @ W(p + "q_a_proj.weight").T, W(p + "q_a_layernorm.weight")) @ W(p + "q_b_proj.weight").T
        q = q.view(k, 32, 256)
        q_nope, q_pe = q[..., :192], rope(q[..., 192:], pos)
        kva = h @ W(p + "kv_a_proj_with_mqa.weight").T
        lat = rms(kva[:, :512], W(p + "kv_a_layernorm.weight"))
        kpe = rope(kva[:, 512:], pos)
        if os.path.exists(f"{pre}_kvs{d}.bin"):
            raw = torch.from_numpy(rd(pre, f"kv{d}", np.int8).astype(np.float32)).view(start, 18, 32)
            sc = torch.from_numpy(rd(pre, f"kvs{d}", np.float16).astype(np.float32)).view(start, 18, 1)
            ctx = (raw * sc).view(start, 576)
        else:
            ctx = torch.from_numpy(rd(pre, f"kv{d}")).view(start, 576)
        keys = torch.cat([ctx, torch.cat([lat, kpe], -1)], 0)  # [start+k, 576]
        kvb = W(p + "kv_b_proj.weight").view(32, 448, 512)
        wk, wv = kvb[:, :192], kvb[:, 192:]
        kn = torch.einsum("hdc,nc->nhd", wk, keys[:, :512])
        vv = torch.einsum("hdc,nc->nhd", wv, keys[:, :512])
        sc_ = (torch.einsum("qhd,nhd->hqn", q_nope, kn) + torch.einsum("qhd,nd->hqn", q_pe, keys[:, 512:])) / 16.0
        mask = torch.ones(k, start + k, dtype=torch.bool)
        for r in range(k):
            mask[r, start + r + 1:] = False
        sc_ = sc_.masked_fill(~mask[None], float("-inf"))
        sink = W(p + "learnable_sink_param").view(32, 1, 1).expand(32, k, 1)
        pr = torch.softmax(torch.cat([sc_, sink], -1), -1)[..., :-1]
        attn = torch.einsum("hqn,nhd->qhd", pr, vv).reshape(k, 8192)
        attn = attn * torch.sigmoid(h @ W(p + "linear_gate.weight").T)
        x = x + rms(attn @ W(p + "o_proj.weight").T, W(p + "post_proj_norm.weight"))
        h2 = rms(x, W(f"{P}{d}.post_attention_layernorm.weight"))
        mp = f"{P}{d}.mlp."
        x = x + (torch.nn.functional.silu(h2 @ W(mp + "gate_proj.weight").T) * (h2 @ W(mp + "up_proj.weight").T)) @ W(mp + "down_proj.weight").T
        res[f"h{d}"] = cos(x, torch.from_numpy(rd(pre, f"h{d}")).view(k, D))
    hf = rms(x, W(P + "final_norm.weight"))
    hf_r = torch.from_numpy(rd(pre, "hf")).view(k, D)
    res["hf"] = cos(hf, hf_r)
    ec = torch.from_numpy(rd(pre, "ec")).view(-1, D)
    low_r = torch.from_numpy(rd(pre, "low")).view(-1, 128)
    conf_r = rd(pre, "conf")
    base = torch.from_numpy(rd(pre, "base")).view(k, V)
    lc = P + "logit_correction."
    ss = W(lc + "slot_scale")
    cw, cb = W(P + "confidence_head.proj.weight").view(-1), W(P + "confidence_head.proj.bias")
    out_p = W(lc + "out_proj.weight")
    n = ec.shape[0]
    lows, confs, top_py, top_rs, top_base = [], [], [], [], []
    for s in range(n):
        # 공식: hidden은 Rust와 같은 hf_r를 넣어 LC 단독 정합을 본다(누적 오차 분리).
        cat = torch.cat([rms(hf_r[s], W(lc + "hidden_norm.weight")), rms(ec[s], W(lc + "embed_norm.weight"))])
        low = (torch.nn.functional.silu(W(lc + "gate_proj.weight") @ cat) * (W(lc + "up_proj.weight") @ cat))
        low = (W(lc + "down_proj.weight") @ low) * ss[s]
        conf = torch.sigmoid(cw @ torch.cat([hf_r[s], low]) + cb)
        lows.append(low); confs.append(float(conf))
        lg = base[s] + out_p @ low
        top_py.append(int(lg.argmax())); top_base.append(int(base[s].argmax()))
    res["low"] = cos(torch.stack(lows), low_r[:n])
    res["conf"] = (confs, [float(c) for c in conf_r[:n]])
    res["top1_py"], res["top1_rs"], res["top1_base_only"] = top_py, drafts[:n], top_base
    # 공식 conf의 각 성분 크기(포화 원인 분해): w_h·h, w_lc·low, bias
    s = 0
    res["conf_terms_s0"] = (float(cw[:D] @ hf_r[s]), float(cw[D:] @ lows[0]), float(cb))
    return res


for pre in sorted({f[:-len("_meta.bin")] for f in glob.glob(f"{DUMP}/r*_meta.bin")}):
    print("==", pre)
    for kk, vv in run(pre).items():
        print(f"  {kk}: {vv}")
