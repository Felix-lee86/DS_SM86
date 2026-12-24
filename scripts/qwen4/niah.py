#!/usr/bin/env python3
"""Qwen4 NIAH(3바늘: 15% / 50% / 85%) 프롬프트 생성·채점 도구 (Phase 2B 게이트용).

  make   --tok TOKENIZER_DIR --len N --out PREFIX [--seed S]   토큰 길이 N짜리 프롬프트 ids(`PREFIX.ids`)와 정답(`PREFIX.json`)
  check  --tok TOKENIZER_DIR --meta PREFIX.json --log LOGFILE  로그의 `TOKENS [...]`를 복호화해 3바늘 정확 추출 여부 채점

프롬프트: 채팅 템플릿(`<|im_start|>user ... <|im_end|>\n<|im_start|>assistant\n<think></think>`, effort=off) 안에 결정적 의사 난수 문장
(바늘 3개 삽입)을 채우고, 마지막에 3개 코드를 모두 묻는다. 바늘 위치는 컨텍스트 본문 토큰 기준 15/50/85%.
"""
import argparse, json, random, re, sys
from tokenizers import Tokenizer

ADJ = "quiet bright old narrow heavy golden distant fragile steady crooked pale restless gentle hollow vivid ancient modest".split()
NOUN = "river lantern harbor orchard meadow bridge garden market tower valley engine compass village library window forest".split()
VERB = "crosses guards follows reflects shelters carries borders overlooks remembers connects divides surrounds".split()
PLACE = "north shore the old mill a stone wall the east gate an empty square the long road a hidden cove".split()

def sentence(rng):
    return f"The {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(VERB)} {rng.choice(NOUN)} near {rng.choice(PLACE)} while {rng.choice(ADJ)} {rng.choice(NOUN)}s wait."

NEEDLES = [("ALPHA", "magenta-4817"), ("BRAVO", "cobalt-9253"), ("CHARLIE", "umber-6034")]
FRACS = [0.15, 0.50, 0.85]

def make(a):
    tok = Tokenizer.from_file(f"{a.tok}/tokenizer.json")
    rng = random.Random(a.seed)
    head = tok.encode("<|im_start|>user\nBelow is a long document. Read it carefully and answer the question at the end.\n\n", add_special_tokens=False).ids
    q = ("\n\nQuestion: The document hides three secret passcodes, one for each of vault ALPHA, vault BRAVO and vault CHARLIE. "
         "What are the three passcodes? Answer in the form 'ALPHA: ..., BRAVO: ..., CHARLIE: ...'.<|im_end|>\n<|im_start|>assistant\n<think></think>")
    tail = tok.encode(q, add_special_tokens=False).ids
    body_n = a.len - len(head) - len(tail)
    marks = [int(body_n * f) for f in FRACS]
    ids, k = [], 0
    while len(ids) < body_n:
        if k < 3 and len(ids) >= marks[k]:
            name, val = NEEDLES[k]
            ids += tok.encode(f" The secret passcode for vault {name} is {val}. Remember it.", add_special_tokens=False).ids
            k += 1
            continue
        ids += tok.encode(" " + sentence(rng), add_special_tokens=False).ids
    ids = ids[:body_n] if k == 3 else ids
    assert k == 3, "바늘 3개가 모두 들어가지 않음"
    full = head + ids + tail
    full = full[:a.len] if len(full) > a.len else full
    # 길이가 정확히 a.len가 되도록 본문 끝을 자르지 않고 꼬리를 보존한다(바늘 삽입분 만큼 초과 → 본문 끝에서 제거)
    if len(head) + len(ids) + len(tail) != a.len:
        over = len(head) + len(ids) + len(tail) - a.len
        ids = ids[:len(ids) - over]
        full = head + ids + tail
    open(a.out + ".ids", "w").write(",".join(map(str, full)))
    json.dump({"len": len(full), "needles": NEEDLES, "fracs": FRACS}, open(a.out + ".json", "w"))
    print(f"len {len(full)} (요청 {a.len}) → {a.out}.ids")

def check(a):
    tok = Tokenizer.from_file(f"{a.tok}/tokenizer.json")
    meta = json.load(open(a.meta))
    toks = None
    for line in open(a.log, encoding="utf-8", errors="ignore"):
        if line.startswith("TOKENS "):
            toks = json.loads(line[7:])
    if toks is None:
        print("TOKENS 줄 없음"); sys.exit(2)
    text = tok.decode(toks, skip_special_tokens=False)
    print("생성 텍스트:", repr(text))
    ok = True
    for name, val in meta["needles"]:
        hit = re.search(rf"{name}\W+{re.escape(val)}", text) is not None
        print(f"  {name}: {val} -> {'OK' if hit else 'MISS'}")
        ok &= hit
    print("NIAH 3/3" if ok else "NIAH 실패")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make"); m.add_argument("--tok", required=True); m.add_argument("--len", type=int, required=True)
    m.add_argument("--out", required=True); m.add_argument("--seed", type=int, default=7)
    c = sp.add_parser("check"); c.add_argument("--tok", required=True); c.add_argument("--meta", required=True); c.add_argument("--log", required=True)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else check(a)
