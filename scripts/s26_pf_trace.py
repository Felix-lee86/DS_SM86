#!/usr/bin/env python3
"""S26 8K 프리필 nsys 트레이스 층별 분해: Copy Engine(H2D)·MoE GEMM·어텐션 구간 점유.

사용: python3 -I s26_pf_trace.py <trace.sqlite>
마지막 프리필(가장 늦게 끝난 pf_moe 클러스터 묶음)의 MoE 층 40개를 찾아
층마다 어텐션 창(직전 MoE 끝→이번 MoE 시작)과 MoE 창의 H2D 바이트·점유, GEMM 점유를 낸다.
"""
import sqlite3
import sys


def union(iv):
    iv = sorted(iv)
    tot, cur_s, cur_e = 0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def clip(iv, lo, hi):
    return [(max(s, lo), min(e, hi)) for s, e in iv if e > lo and s < hi]


def main(path):
    c = sqlite3.connect(path)
    names = dict(c.execute("select id, value from StringIds"))
    ks = [(s, e, st, names.get(n, "?")) for s, e, st, n in
          c.execute("select start, end, streamId, shortName from CUPTI_ACTIVITY_KIND_KERNEL")]
    ms = list(c.execute("select start, end, streamId, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"))
    pf = sorted((s, e, st) for s, e, st, n in ks if n.startswith("hy41_pf_moe"))
    # pf 커널을 20ms 간격으로 클러스터링 → MoE 층 창.
    cl = []
    for s, e, st in pf:
        if cl and s - cl[-1][1] < 20e6:
            cl[-1][1] = max(cl[-1][1], e)
            cl[-1][2].append((s, e))
        else:
            cl.append([s, e, [(s, e)]])
    # 마지막 40개 = 8K 프리필의 MoE 층 1..40.
    layers = cl[-40:]
    pf_stream = pf[-1][2]
    h2d = sorted((s, e, b, st) for s, e, st, b, k in ms if k == 1)
    copy_streams = {}
    for s, e, b, st in h2d:
        if s >= layers[0][0] - 200e6:
            copy_streams[st] = copy_streams.get(st, 0) + b
    print("pf stream", pf_stream, "H2D streams(bytes in window)", {k: round(v / 2**30, 2) for k, v in copy_streams.items()})
    ring_st = max(copy_streams, key=copy_streams.get)
    ring = [(s, e, b) for s, e, b, st in h2d if st == ring_st]
    all_k = [(s, e) for s, e, st, n in ks]
    tot = dict(attn=0, moe=0, gemm=0, h2d_moe=0, h2d_attn=0, bytes=0, first_h2d=0, tail=0)
    print("L  attn_ms moe_ms gemm_ms gpu_moe_idle_ms h2d_busy_ms h2d_GiB GBps first_h2d_ms tail_after_h2d_ms h2d_in_attn_ms")
    prev_end = None
    for i, (s, e, iv) in enumerate(layers):
        attn = (s - prev_end) if prev_end else 0
        r = clip([(a, b) for a, b, _ in ring], s - (attn if prev_end else 0), e)
        r_moe = clip([(a, b) for a, b, _ in ring], s, e)
        byt = sum(b for a, z, b in ring if a >= s - 5e6 and z <= e + 5e6)
        busy = union(r_moe)
        gemm = union(iv)
        first = min((a for a, z, b in ring if a >= s - 5e6 and z <= e + 5e6), default=s) - s
        last_end = max((z for a, z, b in ring if a >= s - 5e6 and z <= e + 5e6), default=s)
        h2d_attn = union(clip([(a, b) for a, b, _ in ring], prev_end, s)) if prev_end else 0
        bw = byt / busy if busy else 0
        print(f"{i+1:2d} {attn/1e6:7.1f} {(e-s)/1e6:6.1f} {gemm/1e6:7.1f} {(e-s-gemm)/1e6:15.1f} {busy/1e6:11.1f} {byt/2**30:7.3f} {bw:5.2f} {first/1e6:12.1f} {(e-last_end)/1e6:17.1f} {h2d_attn/1e6:14.1f}")
        tot["attn"] += attn
        tot["moe"] += e - s
        tot["gemm"] += gemm
        tot["h2d_moe"] += busy
        tot["h2d_attn"] += h2d_attn
        tot["bytes"] += byt
        tot["tail"] += e - last_end
        prev_end = e
    print({k: (round(v / 1e9, 3) if k != "bytes" else round(v / 2**30, 2)) for k, v in tot.items()})
    # 개별 H2D 크기·속도 분포(링 청크).
    sz = sorted(b for a, z, b in ring if a >= layers[0][0])
    rates = sorted(b / (z - a) for a, z, b in ring if a >= layers[0][0] and z > a and b > 1 << 20)
    if sz:
        print("ring H2D count", len(sz), "median MiB", round(sz[len(sz) // 2] / 2**20, 1),
              "rate p10/p50/p90 GB/s", [round(rates[int(len(rates) * q)], 2) for q in (0.1, 0.5, 0.9)])
    # 첫 MoE 창 직전 ~ 마지막 창 끝까지 전체 GPU 점유.
    lo, hi = layers[0][0], layers[-1][1]
    print("window s", round((hi - lo) / 1e9, 3), "gpu busy(any kernel) s", round(union(clip(all_k, lo, hi)) / 1e9, 3))


if __name__ == "__main__":
    main(sys.argv[1])
