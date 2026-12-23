#!/usr/bin/env python3
"""12GB 저-VRAM(t3) 실측 하네스: 프리필 4K/16K/32K, 32K 3-Needle, sparkDash 8종(T=0/0.7).

사용: python3 lowvram_bench.py --url http://127.0.0.1:18096 --out result.json [prefill|needle|spark|all]
표준 라이브러리만 사용한다. 서버는 /v1/chat/completions(비스트림)로 호출한다.
"""
import argparse, json, random, sys, time, urllib.request

def post(url, body, timeout=900):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d, time.time() - t0

WORDS = ("orbit lattice quartz meadow vector harbor copper ember glacier ivory jungle kernel lantern "
         "marble nectar obsidian pepper quiver ripple saddle timber umbra velvet willow xenon yonder zephyr").split()

def filler(n_words, rng):
    return " ".join(rng.choice(WORDS) + str(rng.randrange(1000)) for _ in range(n_words))

def build_prompt(target_tokens, rng, calib, needles=None):
    # calib: 단어당 토큰 비율(초기 추정 후 보정)
    n_words = max(16, int(target_tokens / calib))
    body = filler(n_words, rng).split(" ")
    if needles:
        for i, (key, val) in enumerate(needles):
            pos = int(len(body) * (i + 1) / (len(needles) + 1))
            body.insert(pos, f"[NOTE: the secret code for {key} is {val}.]")
    return " ".join(body), n_words

def prefill(url, sizes, trials, rng):
    res = {}
    calib = 2.6  # 토큰/단어 초기 추정
    for tgt in sizes:
        best = None
        for t in range(trials):
            text, nw = build_prompt(tgt, rng, calib)
            d, wall = post(url, {"messages": [{"role": "user", "content": f"[{rng.random()}] " + text + "\nSay OK."}],
                                 "max_tokens": 1, "temperature": 0})
            pt = d["usage"]["prompt_tokens"]
            calib = pt / nw
            tps = pt / wall
            if best is None or tps > best["tok_s"]:
                best = {"prompt_tokens": pt, "wall_s": round(wall, 3), "tok_s": round(tps, 1)}
        res[str(tgt)] = best
        print("prefill", tgt, best, flush=True)
    return res

def needle(url, target, rng):
    needles = [("NOVA", "NOVA-7701"), ("VEGA", "VEGA-8802"), ("RIGEL", "RIGEL-9903")]
    text, nw = build_prompt(target, rng, 2.6, needles)
    q = "\nWhat are the secret codes for NOVA, VEGA and RIGEL? Answer with the three codes only."
    d, wall = post(url, {"messages": [{"role": "user", "content": f"[{rng.random()}] " + text + q}],
                         "max_tokens": 64, "temperature": 0})
    out = d["choices"][0]["message"]["content"]
    ok = all(v in out for _, v in needles)
    r = {"prompt_tokens": d["usage"]["prompt_tokens"], "wall_s": round(wall, 2), "pass": ok, "answer": out.strip()[:120]}
    print("needle", r, flush=True)
    return r

SPARK = [
    ("EN-structured", "Count from 1 to 200, separated by commas. Output only the numbers."),
    ("KO-structured", "1부터 200까지 쉼표로 구분해 숫자만 출력하세요."),
    ("EN-code", "Write a Python function that converts an integer to its binary string without using bin() or format(). Output only code."),
    ("KO-code", "정수를 이진 문자열로 변환하는 파이썬 함수를 bin()이나 format() 없이 작성하세요. 코드만 출력하세요."),
    ("KO-json", "한국의 도시 10곳의 이름, 인구, 특징을 JSON 배열로만 출력하세요."),
    ("EN-json", "Output only a JSON array describing 10 world cities with name, population and a short note."),
    ("EN-prose", "Explain in detail how a hash map handles collisions, with examples."),
    ("KO-prose", "해시맵이 충돌을 처리하는 방식을 예시와 함께 자세히 설명하세요."),
]

def spark(url, temps, max_tokens, trials):
    out = {}
    for T in temps:
        rows = []
        for name, p in SPARK:
            best = None
            for _ in range(trials):
                body = {"messages": [{"role": "user", "content": p}], "max_tokens": max_tokens,
                        "temperature": T, "seed": 1234}
                d, wall = post(url, body)
                txt = d["choices"][0]["message"]["content"]
                n = d["usage"]["completion_tokens"]
                r = {"name": name, "tokens": n, "wall_s": round(wall, 3), "tok_s": round(n / wall, 1),
                     "fffd": txt.count("\ufffd"), "text": txt}
                if best is None or r["tok_s"] > best["tok_s"]:
                    best = r
            rows.append(best)
            print("spark T=%s %s %.1f tok/s fffd=%d" % (T, name, best["tok_s"], best["fffd"]), flush=True)
        out[str(T)] = rows
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18096")
    ap.add_argument("--out", default="result.json")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("what", nargs="?", default="all", choices=["prefill", "needle", "spark", "all", "smoke"])
    a = ap.parse_args()
    rng = random.Random(20261223)
    res = {}
    if a.what == "smoke":
        res["prefill"] = prefill(a.url, [4096], 1, rng)
        res["spark"] = spark(a.url, [0.0], 64, 1)
    if a.what in ("prefill", "all"):
        res["prefill"] = prefill(a.url, [4096, 16384, 32000], a.trials, rng)
    if a.what in ("needle", "all"):
        res["needle"] = needle(a.url, 32000, rng)
    if a.what in ("spark", "all"):
        res["spark"] = spark(a.url, [0.0, 0.7], a.max_tokens, a.trials)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    sys.exit(main())
