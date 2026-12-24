"""독립 기준선: HF `modeling_qwen4_exp`(공식 모델 코드) + FITQ 공식 레퍼런스 리더(reader2, numpy)로
model.fitq를 층 단위로 복원·실행해 레이어별 은닉/최종 로짓을 덤프한다. (Rust 코드와 무관)

사용: python qwen4_hf_baseline.py MODEL_DIR OUT_DIR --ids 1,2,3  [--device cuda|cpu]
"""
import argparse, gc, json, math, os, sys, time, copy
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/projects/Fish-Drama3 opimization/third_party/fitq/reader2")
from fitq_read import FitqFile  # noqa: E402

from transformers.models.qwen4_exp import modeling_qwen4_exp as M  # noqa: E402
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig  # noqa: E402

P = "model.language_model."


def load_cfg(path):
    raw = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))
    patched = copy.deepcopy(raw)
    patched["model_type"] = "qwen4_exp"
    for sub, old, new in (("text_config", "qwen4_moe_text", "qwen4_exp_text"),
                          ("vision_config", "qwen4_moe_vision", "qwen4_exp_vision")):
        if isinstance(patched.get(sub), dict) and patched[sub].get("model_type") == old:
            patched[sub]["model_type"] = new
    cfg = Qwen4ExpConfig(**patched)
    return cfg.text_config


class FitqEmbedding(nn.Module):
    """ngram_embedding 대체: FITQ int8row 샤드에서 행을 읽는다."""

    def __init__(self, ff, layer, rows_per_shard):
        super().__init__()
        self.ff, self.layer, self.rps = ff, layer, rows_per_shard
        self.weight = torch.empty(0)  # 장치 판별용(cpu)
        self.scales = {}

    def _scale(self, shard):
        if shard not in self.scales:
            name = f"{P}layers.{self.layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
            self.scales[shard] = (name, self.ff.part(name, "scale").view("<u2"))
        return self.scales[shard]

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy().astype(np.int64)
        out = np.zeros((flat.size, 128), dtype=np.float32)
        for i, r in enumerate(flat):
            shard, lo = divmod(int(r), self.rps)
            name, sc = self._scale(shard)
            u8 = self.ff.part(name, "u8").reshape(-1, 128)[lo]
            s = np.float32(np.frombuffer(sc[lo:lo + 1].tobytes(), dtype=np.float16)[0])
            out[i] = s * (u8.astype(np.float32) - 128.0)
        return torch.from_numpy(out).reshape(*ids.shape, 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--topk", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device(a.device)
    ids_list = [int(x) for x in a.ids.split(",")]
    T = len(ids_list)
    tc = load_cfg(a.model_dir)
    tc._attn_implementation = "sdpa"
    print("open fitq...", flush=True)
    t0 = time.time()
    ff = FitqFile(os.path.join(a.model_dir, "model.fitq"), verify_hashes=False)
    print(f"opened in {time.time()-t0:.1f}s", flush=True)

    def dec(name):
        return ff.decode(name)[2]

    ids = torch.tensor([ids_list], dtype=torch.long)
    # 임베딩
    en = f"{P}embed_tokens.weight"
    u8 = ff.part(en, "u8").reshape(-1, tc.hidden_size)
    sc = ff.part(en, "scale").view("<u2")
    rows = []
    for t in ids_list:
        s = np.float32(np.frombuffer(sc[t:t + 1].tobytes(), dtype=np.float16)[0])
        rows.append(s * (u8[t].astype(np.float32) - 128.0))
    emb = torch.from_numpy(np.stack(rows))[None].to(dev)  # [1,T,D]
    hidden = emb.repeat(1, 1, tc.hc_count).contiguous()
    cap = {"emb": hidden[0, -1].cpu().numpy()}

    rot = M.Qwen4ExpTextRotaryEmbedding(tc).to(dev)
    pos = torch.arange(T, device=dev).view(1, 1, -1).expand(3, 1, -1)
    pe = rot(hidden, pos)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))[None, None]

    for l in range(tc.num_hidden_layers):
        t1 = time.time()
        pre = f"{P}layers.{l}."
        with torch.device("meta"):
            layer = M.Qwen4ExpTextDecoderLayer(tc, l)
        ple_mod = layer.ple
        if ple_mod is not None:
            ng = ple_mod.ple_embedding
            ple_mod.ple_embedding = None
        layer = layer.to_empty(device=dev)
        layer = layer.float()
        loaded = 0
        for name, p in layer.named_parameters():
            if name.startswith("mlp.experts.") or name.startswith("ple.ple_embedding"):
                continue
            arr = dec(pre + name)
            p.data.copy_(torch.from_numpy(np.ascontiguousarray(arr)).reshape(p.shape).to(dev))
            loaded += 1
        if ple_mod is not None:
            base = f"{pre}ple.ple_embedding."
            for bn in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                v = ff.part(base + bn, "data").view("<i8").astype(np.int64).copy()
                setattr(ng, bn, None) if False else None
                ng._buffers[bn] = torch.from_numpy(v).to(dev)
            shard0 = ff.tensors[f"{base}ngram_embedding.shard_0.weight"]["shape"][0]
            ng.ngram_embedding = FitqEmbedding(ff, l, shard0)
            ple_mod.ple_embedding = ng
        # 전문가 지연 로딩
        ex = layer.mlp.experts
        ex.gate_up_proj = nn.Parameter(torch.zeros(ex.num_experts, 2 * ex.intermediate_dim, ex.hidden_dim, device=dev), requires_grad=False)
        ex.down_proj = nn.Parameter(torch.zeros(ex.num_experts, ex.hidden_dim, ex.intermediate_dim, device=dev), requires_grad=False)
        got = set()
        orig_fwd = ex.forward

        def lazy_fwd(hs, top_k_index, top_k_weights, _ex=ex, _got=got, _pre=pre, _orig=orig_fwd):
            for e in sorted(set(top_k_index.reshape(-1).tolist())):
                if e in _got:
                    continue
                _ex.gate_up_proj.data[e].copy_(torch.from_numpy(np.ascontiguousarray(dec(f"{_pre}mlp.experts.{e}.gate_up"))).to(dev))
                _ex.down_proj.data[e].copy_(torch.from_numpy(np.ascontiguousarray(dec(f"{_pre}mlp.experts.{e}.down"))).to(dev))
                _got.add(e)
            return _orig(hs, top_k_index, top_k_weights)

        ex.forward = lazy_fwd
        layer.eval()
        with torch.no_grad():
            if ple_mod is not None:
                h_ple = hidden + ple_mod(hidden, ids.to(dev), None, conv_mask=None)
                cap["ple"] = h_ple[0, -1].cpu().numpy()
            hidden = layer(hidden, position_embeddings=pe, attention_mask=mask, conv_mask=None,
                           past_key_values=None, ple_input_ids=ids.to(dev))
        cap[f"L{l}"] = hidden[0, -1].cpu().numpy()
        np.save(os.path.join(a.out_dir, f"L{l}_all.npy"), hidden[0].cpu().numpy())
        print(f"layer {l} ok ({time.time()-t1:.1f}s, params {loaded}, experts {len(got)})", flush=True)
        ex.gate_up_proj = nn.Parameter(torch.empty(0), requires_grad=False)
        ex.down_proj = nn.Parameter(torch.empty(0), requires_grad=False)
        ex.forward = None
        for prm in layer.parameters():
            prm.data = torch.empty(0)
        del layer, ex, lazy_fwd, got, orig_fwd, ple_mod
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 최종 믹서 + lm_head
    with torch.device("meta"):
        mixer = M.Qwen4ExpTextGatedResidual(tc, use_combine=False)
    mixer = mixer.to_empty(device=dev).float()
    for name, p in mixer.named_parameters():
        p.data.copy_(torch.from_numpy(np.ascontiguousarray(dec(f"{P}hyper_connection_mixer.{name}"))).reshape(p.shape).to(dev))
    with torch.no_grad():
        h_final = mixer(hidden)[0, -1]
    cap["final"] = h_final.cpu().numpy()
    print("decode lm_head...", flush=True)
    head = torch.from_numpy(dec("lm_head.weight")).to(dev)
    logits = (head @ h_final).float().cpu().numpy()
    np.save(os.path.join(a.out_dir, "logits.npy"), logits)
    np.savez(os.path.join(a.out_dir, "ckpt.npz"), **cap)
    top = np.argsort(-logits)[: a.topk]
    json.dump({"ids": ids_list, "top": [[int(i), float(logits[i])] for i in top]},
              open(os.path.join(a.out_dir, "top.json"), "w"), ensure_ascii=False)
    print("TOP", [(int(i), round(float(logits[i]), 4)) for i in top[:10]])


if __name__ == "__main__":
    main()
