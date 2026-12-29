#!/usr/bin/env python3
"""Hy4.1 롱컨텍스트 벤치(`hy41_exec::longctx_bench`, `HY41_LONGCTX_CORPUS`) 코퍼스(결정론, S31 원본).
실제 영어 지문(MMLU auxiliary_train), 한국어 문장(KLUE NLI train), 코드(Python 표준 라이브러리 +
Rust 크레이트 소스)를 EN → KO → CODE 블록으로 교대 배치해 2K 토큰 구간마다 세 종류가 섞이게 한다.
s24 히트맵 보정 문서(calib.txt: graphlib.py·itoa 크레이트·직접 작성 문단)와 겹치는 원천은 제외하고,
문장 단위 전역 중복 제거로 단순 반복을 배제한다.
사용: longctx_corpus.py <출력 경로> [목표 문자 수]
기본 600000자 → S31 corpus.txt(606386자, 205928토큰, sha256 fca9bc7d…19232)."""
import glob
import random
import re
import sys

H = "/home/felix/.cache/huggingface/datasets/"
EN_SRC = H + "cais___mmlu/all/0.0.0/c30699e8356da336a370243923dbaf21066bb9fe/mmlu-auxiliary_train.arrow"
KO_SRC = H + "klue___klue/nli/0.0.0/349481ec73fff722f88e0453ca05c77a447d967c/klue-train.arrow"
PY_GLOB = "/usr/lib/python3.12/*.py"
RS_GLOB = "/projects/.rustup/cargo/registry/src/*/*/src/*.rs"


def dedup(units):
    seen, out = set(), []
    for u in units:
        u = u.strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def en_sentences():
    raw = open(EN_SRC, "rb").read(16_000_000)
    text = "\n".join(r.decode() for r in re.findall(rb"[\x20-\x7e\n]{300,}", raw))
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text)
    return [s for s in dedup(sents) if 25 <= len(s) <= 600]


def ko_sentences():
    raw = open(KO_SRC, "rb").read().decode("utf-8", "ignore")
    sents = []
    for r in re.findall(r"[가-힣0-9A-Za-z ,.?!'\"()%·~\-]{12,}", raw):
        sents += re.split(r"(?<=[.!?])(?=\S)", r)
    hangul = re.compile(r"[가-힣]")
    out = [s for s in dedup(sents) if len(hangul.findall(s)) >= 6]
    # 원본 열이 가나다순 정렬이라 유사 문장이 몰려 있다 → 고정 시드로 섞어 주제 다양성 확보.
    random.Random(31).shuffle(out)
    return out


def blocks(units, size, joiner):
    cur, n = [], 0
    for u in units:
        cur.append(u)
        n += len(u) + 1
        if n >= size:
            yield joiner.join(cur)
            cur, n = [], 0
    if cur:
        yield joiner.join(cur)


def code_blocks():
    py = sorted(p for p in glob.glob(PY_GLOB) if not p.endswith("/graphlib.py"))
    rs = sorted(p for p in glob.glob(RS_GLOB) if "/itoa-" not in p)

    def gen(files, lang):
        for f in files:
            try:
                lines = open(f, encoding="utf-8").read().splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            for b in blocks(lines, 2400, "\n"):
                yield f"```{lang}\n{b}\n```"

    gp, gr = gen(py, "python"), gen(rs, "rust")
    while True:
        yield next(gp)
        yield next(gr)


def main():
    path = sys.argv[1]
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 600_000
    src = {
        "en": blocks(en_sentences(), 2400, " "),
        "ko": blocks(ko_sentences(), 1400, " "),
        "code": code_blocks(),
    }
    out, total, counts = [], 0, {k: 0 for k in src}
    while total < target:
        for k, g in src.items():
            b = next(g)
            out.append(b)
            total += len(b)
            counts[k] += len(b)
    text = "\n\n".join(out)
    open(path, "w", encoding="utf-8").write(text)
    print(f"blocks={len(out)} chars={len(text)} " + " ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
