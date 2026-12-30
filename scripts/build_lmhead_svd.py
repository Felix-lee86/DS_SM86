#!/usr/bin/env python3
"""Muse-Glimmer FITQ plain8 lm_head용 Hybrid Core-Exact + Tail-SVD Shortlist 인덱스 생성기.

출력 바이너리(lmhead_svd<rank>.bin):
  [64B 헤더]
    magic[8]          = b"DS86SVD2"
    vocab(u32)        = 202048
    padded_tail(u32)  = align128(vocab - core_vocab)
    k(u32)            = 6656
    rank(u32)         = 384 (128 배수)
    lm_sha256[32]     = model.fitq lm_head.weight sha256 (32B raw)
    core_vocab(u32)   = 16384 (128 배수, 0이면 전체 SVD)
    spec_start(u32)   = 199936 (128 배수, 0이면 특수 토큰 분리 없음; spec_start..vocab 정확 계산)
  [페이로드 (각 섹션 64B 정렬)]
    vt_u8   : [rank, k] u8              (plain8: round(Vt / vt_srow) + 128)
    vt_srow : [rank] f16
    u_u8    : [padded_tail, rank] u8    (plain8: round((W_tail @ Vt^T) / u_srow) + 128)
    u_srow  : [padded_tail] f16
"""
import argparse, json, mmap, os, struct, time
import numpy as np
import torch


def quant_plain8(mat_f32: torch.Tensor):
    rmax = mat_f32.abs().amax(dim=1).clamp(min=1e-8)
    s_row = (rmax / 127.0).to(torch.float16)
    s_f32 = s_row.float().unsqueeze(1).clamp(min=1e-12)
    q = torch.round(mat_f32 / s_f32).clamp(-127, 127).to(torch.int16) + 128
    return q.to(torch.uint8).cpu().numpy(), s_row.cpu().numpy()


def align64(n: int) -> int:
    return (n + 63) & ~63


def unsupported_head_message(kind: str, head_name: str) -> str:
    """plain8 이외 lm_head(fq6 등)용 안내문. 런타임 SVD 드래프터 헤드는 plain8 u8 행을 __dp4a로
    정확 재평가하므로(`muse_gpu_exec.rs` target_v2_plain8), 다른 형식은 SVD 파일을 만들어도 쓰이지 않는다."""
    return (
        f"[build_lmhead_svd] {head_name}의 kind={kind!r}은 지원하지 않습니다(plain8 전용).\n"
        "  SVD 드래프터 헤드는 Core/Special/Tail 재평가를 원본 plain8 lm_head(u8 + s_row)로 계산하므로\n"
        f"  {kind} 헤드용 lmhead_svd*.bin은 만들어도 엔진이 사용하지 않습니다.\n"
        "  이 모델은 SVD 파일 없이 그대로 기동하면 됩니다(드래프터는 표준 lm_head 경로로 자동 폴백, 출력 무손실).\n"
        "  SVD 가속이 필요하면 plain8 lm_head 체크포인트(예: Full/t4 계열)를 사용하세요."
    )


def load_lm_head(model_path: str):
    """FITQ 1.0 (.fitq) 또는 FITQ 2.0 (디렉토리 / fitq_manifest.json)에서 plain8 lm_head를 로드한다."""
    manifest_path = None
    if os.path.isdir(model_path):
        cand = os.path.join(model_path, "fitq_manifest.json")
        if os.path.isfile(cand):
            manifest_path = cand
        elif os.path.isfile(os.path.join(model_path, "model.fitq")):
            model_path = os.path.join(model_path, "model.fitq")
    elif os.path.basename(model_path).lower() == "fitq_manifest.json":
        manifest_path = model_path

    if manifest_path is not None:
        from safetensors import safe_open
        v2_dir = os.path.dirname(manifest_path)
        with open(manifest_path, "r", encoding="utf-8") as f:
            mf = json.load(f)
        head_name = mf["meta"]["names"]["head"]
        lm = mf["tensors"][head_name]
        if lm["kind"] != "plain8":
            raise SystemExit(unsupported_head_message(lm["kind"], head_name))
        V, K = lm["shape"]
        shard_file = os.path.join(v2_dir, mf["meta"]["shards"][lm["shard"]]["file"])
        u8_key = lm["parts"]["u8"]
        sr_key = lm["parts"]["s_row"]
        with safe_open(shard_file, framework="numpy") as sf:
            u8 = np.array(sf.get_tensor(u8_key), dtype=np.uint8, copy=True).reshape(V, K)
            sr = np.array(sf.get_tensor(sr_key), dtype=np.float32, copy=True).reshape(V)
        lm_sha = bytes.fromhex(mf["meta"].get("weights_sha256", ""))[:32].ljust(32, b"\x00")
        return V, K, u8, sr, lm_sha, v2_dir

    with open(model_path, "rb") as f:
        magic, ver, hlen = struct.unpack("<4sIQ", f.read(16))
        assert magic == b"FITQ" and ver == 1
        hdr = json.loads(f.read(hlen))
        data_off = align64(16 + hlen)

    lm = hdr["tensors"]["lm_head.weight"]
    V, K = lm["shape"]
    lm_sha = bytes.fromhex(lm["sha256"]) if "sha256" in lm else b"\x00" * 32
    p_u8 = lm["parts"]["u8"][0]
    p_sr = lm["parts"]["s_row"][0]
    with open(model_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        u8 = np.array(np.frombuffer(mm, dtype=np.uint8, count=V * K, offset=data_off + p_u8).reshape(V, K), copy=True)
        sr = np.array(np.frombuffer(mm, dtype=np.float16, count=V, offset=data_off + p_sr), copy=True).astype(np.float32)
        mm.close()
    return V, K, u8, sr, lm_sha, os.path.dirname(model_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t4/model.fitq")
    ap.add_argument("--rank", type=int, default=512)
    ap.add_argument("--core-vocab", type=int, default=16384)
    ap.add_argument("--spec-start", type=int, default=199936)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert args.rank % 128 == 0, "rank must be multiple of 128"
    assert args.core_vocab % 128 == 0, "core_vocab must be multiple of 128"
    assert args.spec_start % 128 == 0, "spec_start must be multiple of 128"

    t0 = time.time()
    V, K, u8, sr, lm_sha, out_dir = load_lm_head(args.model)
    out_path = args.out or os.path.join(out_dir, f"lmhead_svd{args.rank}.bin")
    core_V = args.core_vocab
    spec_start = args.spec_start
    assert spec_start == 0 or (core_V < spec_start < V), "spec_start must be in (core_vocab, vocab)"
    tail_end = spec_start if spec_start > 0 else V
    tail_V = tail_end - core_V
    padded_tail = ((tail_V + 127) // 128) * 128

    W_tail = torch.from_numpy(u8[core_V:tail_end]).to("cuda:0", dtype=torch.float16)
    W_tail.sub_(128.0)
    W_tail.mul_(torch.from_numpy(sr[core_V:tail_end]).to("cuda:0", dtype=torch.float16).unsqueeze(1))

    torch.manual_seed(42)
    R = args.rank
    # Tail 중 상대적 고빈도(core_V..65536)에 완만한 가중치(2.0)를 주어 실사용 어휘 기저 강화.
    row_w = torch.ones((tail_V, 1), device="cuda:0", dtype=torch.float16)
    mid_end = max(0, min(tail_V, 65536 - core_V))
    if mid_end > 0:
        row_w[:mid_end] = 2.0
    W_w = W_tail * row_w
    G = torch.randn(K, R + 32, device="cuda:0", dtype=torch.float16)
    Y = (W_w @ G).float()
    Q, _ = torch.linalg.qr(Y)
    for _ in range(3):
        Z = (W_w.T @ Q.half()).float()
        Qz, _ = torch.linalg.qr(Z)
        Y = (W_w @ Qz.half()).float()
        Q, _ = torch.linalg.qr(Y)
    B = (Q.half().T @ W_w).float()
    _, _, Vh = torch.linalg.svd(B, full_matrices=False)
    Vt = Vh[:R, :]
    # 직교 기저 확정 후 원본 W_tail을 가중치 왜곡 없이 직접 투영.
    U_scaled = (W_tail @ Vt.half().T).float()

    vt_u8, vt_srow = quant_plain8(Vt)
    u_u8_raw, u_srow_raw = quant_plain8(U_scaled)
    u_u8 = np.full((padded_tail, R), 128, dtype=np.uint8)
    u_u8[:tail_V, :] = u_u8_raw
    u_srow = np.zeros((padded_tail,), dtype=np.float16)
    u_srow[:tail_V] = u_srow_raw

    # Tail recall sanity check
    Vt_q = (torch.from_numpy(vt_u8).to("cuda:0").float() - 128.0) * torch.from_numpy(vt_srow).to("cuda:0").float().unsqueeze(1)
    U_q = (torch.from_numpy(u_u8[:tail_V]).to("cuda:0").float() - 128.0) * torch.from_numpy(u_srow[:tail_V]).to("cuda:0").float().unsqueeze(1)
    idx = torch.randint(0, tail_V, (32,), device="cuda:0")
    X = W_tail[idx].float() + 0.4 * torch.randn(32, K, device="cuda:0") * W_tail[idx].float().std(dim=1, keepdim=True)
    exact = X @ W_tail.float().T
    approx = (X @ Vt_q.T) @ U_q.T
    top1_ex = exact.topk(1, dim=-1).indices
    cands = []
    n_chunks = 48
    per = ((tail_V + n_chunks - 1) // n_chunks + 3) & ~3
    for ch in range(n_chunks):
        c0 = min(tail_V, ch * per)
        c1 = min(tail_V, c0 + per)
        if c0 < c1:
            cands.append(approx[:, c0:c1].topk(min(16, c1 - c0), dim=-1).indices + c0)
    cand768 = torch.cat(cands, dim=-1)
    hit1 = (cand768 == top1_ex).any(dim=-1).float().mean().item() * 100.0
    top16_ex = exact.topk(16, dim=-1).indices
    rec16 = (cand768.unsqueeze(2) == top16_ex.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
    print(
        f"Hybrid Core={core_V} + Spec={spec_start}..{V} + Tail-SVD rank={R} built in {time.time()-t0:.2f}s"
        f" | tail 768-cand top1={hit1:.1f}% top16_rec={rec16:.1f}%"
    )

    header = struct.pack("<8sIIII32sII", b"DS86SVD2", V, padded_tail, K, R, lm_sha, core_V, spec_start)
    assert len(header) == 64
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header)
        for arr in (vt_u8, vt_srow, u_u8, u_srow):
            b = arr.tobytes()
            f.write(b)
            pad = align64(len(b)) - len(b)
            if pad:
                f.write(b"\x00" * pad)
    os.replace(tmp, out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/(1024*1024):.2f} MiB)")


if __name__ == "__main__":
    main()
