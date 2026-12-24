#!/usr/bin/env python3
"""장문 바늘 찾기 9문항(70K/80K/90K 토큰 × 바늘 위치 20/50/80%), 비반복 한국어 문서.

사용: python3 needle_9q.py --url http://127.0.0.1:18096 --effort none --out result.json
문서: 서버의 한국어 마크다운 문서를 중복 제거·고정 시드 셔플로 이어 붙여 사용한다(반복 패딩 없음).
정답 판정: 응답 본문(`content`)에 코드가 그대로 들어 있으면 PASS.
"""
import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

ROOTS = [Path(p) for p in (
    "/projects/DS_SM86", "/projects/MusicLab", "/projects/MaroStudio/projects/llm-dashboard",
    "/projects/MaroStudio/GPT-SoVITS/docs/ko", "/projects/FELIX-01-redesign",
    "/projects/cp_engine", "/projects/family-messenger",
)]
TOKENIZER = "/projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t4/tokenizer.json"
LENGTHS = (70_000, 80_000, 90_000)
POSITIONS = (0.20, 0.50, 0.80)


def build_corpus(tok, need_tokens):
    paths = sorted({p for root in ROOTS for pat in ("*.md", "docs/*.md", "deploy/*.md") for p in root.glob(pat)})
    parts, seen = [], set()
    for p in paths:
        raw = p.read_bytes()
        s = raw.decode("utf-8", errors="replace")
        if raw in seen or sum("가" <= c <= "힣" for c in s) < 1000:
            continue
        seen.add(raw)
        parts.append("\n\n" + s + "\n\n")
    random.Random(20261224).shuffle(parts)
    corpus = "".join(parts)
    enc = tok.encode(corpus, add_special_tokens=False)
    if len(enc.offsets) < need_tokens:
        raise SystemExit(f"문서 부족: {len(enc.offsets)} < {need_tokens}")
    return corpus, enc.offsets


def post(url, body, timeout=900):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18096")
    ap.add_argument("--effort", default="none")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lengths", type=int, nargs="*", default=list(LENGTHS))
    a = ap.parse_args()
    tok = Tokenizer.from_file(TOKENIZER)
    corpus, offsets = build_corpus(tok, max(a.lengths) + 2000)
    rows, passed = [], 0
    rng = random.Random(7)
    for L in a.lengths:
        for pos in POSITIONS:
            code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(4)) + "-" + \
                   "".join(rng.choice("0123456789") for _ in range(5))
            tpos = int(L * pos)
            cut = offsets[tpos][0]
            end = offsets[L][0]
            needle = f"\n\n[메모] 내부 점검 코드는 {code} 이다.\n\n"
            doc = corpus[:cut] + needle + corpus[cut:end]
            q = "위 문서에는 '내부 점검 코드'가 한 번 적혀 있다. 그 코드를 정확히 답하라. 코드만 출력하라."
            body = {"model": "muse-glimmer-1.5", "temperature": 0, "max_tokens": 4096, "reasoning_effort": a.effort,
                    "messages": [{"role": "user", "content": doc + "\n\n" + q}]}
            t0 = time.time()
            r = post(a.url, body)
            wall = time.time() - t0
            msg = r["choices"][0]["message"]
            ans = (msg.get("content") or "")
            ok = code in ans.replace(" ", "")
            passed += ok
            st = r.get("ds_sm86") or {}
            rows.append({"len": L, "pos": pos, "code": code, "ok": ok, "answer": ans[:120],
                         "prompt_tokens": r["usage"]["prompt_tokens"], "wall_s": round(wall, 1),
                         "prefill_tps": st.get("prefill_tps"), "decode_tps": st.get("decode_tps"),
                         "engine_round_ms": st.get("engine_round_ms")})
            print(f"L={L//1000}K pos={int(pos*100)}% {'PASS' if ok else 'FAIL'} ans={ans[:50]!r} wall={wall:.0f}s", flush=True)
    print(f"SUMMARY effort={a.effort} {passed}/{len(rows)}")
    if a.out:
        json.dump({"effort": a.effort, "passed": passed, "total": len(rows), "rows": rows},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
