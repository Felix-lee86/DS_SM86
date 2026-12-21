import json, os, re, sys, time, urllib.request

port = int(sys.argv[1])
logpath = sys.argv[2]
tag = sys.argv[3]
outpath = sys.argv[4]
max_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 256

WORKLOADS = [
    ("code", "Python으로 LRU 캐시를 구현하고 사용 예제를 작성해 주세요. 코드만 출력하세요.",
     "You are a precise coding assistant. Output only code."),
    ("json", "다음 정보를 아래 JSON 스키마에 맞춰 한국어 값으로 채워 JSON 객체만 출력하세요.\n"
     "스키마: {\"title\": string, \"summary\": string, \"tags\": [string], \"priority\": number, "
     "\"sections\": [{\"heading\": string, \"body\": string}]}\n주제: 로컬 LLM 추론 서버 장애 대응 런북",
     "You are a precise assistant. Output only valid JSON."),
    ("ko", "주제: GPU 메모리 계층과 캐시 일관성. 이 주제로 서론·본론·결론이 있는 자연스러운 한국어 글을 써 주세요.",
     "한국어 에세이 작가로서 바로 본문부터 씁니다."),
]


def windows(logpath):
    try:
        text = open(logpath, errors="replace").read()
    except FileNotFoundError:
        return []
    rows = []
    for m in re.finditer(
        r"DS_DEBUG_SPEC window=(\d+) accepted=(\d+) proposed=(\d+) tokens=(\d+) "
        r"avg_accepted=([\d.]+) draft_ms=([\d.]+) verify_ms=([\d.]+) "
        r"avg_draft_ms=([\d.]+) avg_verify_ms=([\d.]+)", text):
        rows.append(dict(
            window=int(m.group(1)), accepted=int(m.group(2)),
            proposed=int(m.group(3)), tokens=int(m.group(4)),
            draft=float(m.group(6)), verify=float(m.group(7))))
    return rows


def request(messages, temperature, max_tokens):
    body = {"model": "muse", "messages": messages, "max_tokens": max_tokens,
            "stream": False, "temperature": temperature, "seed": 424242}
    if temperature > 0.0:
        body.update({"top_k": 20, "top_p": 0.95, "min_p": 0.0})
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return r, time.time() - t0


with open(outpath, "a", encoding="utf-8") as out:
    # 워밍업 1회(측정 창 제외)
    request([{"role": "system", "content": WORKLOADS[2][2]},
             {"role": "user", "content": "워밍업: 간단히 인사해 주세요."}], 0.0, 64)
    time.sleep(0.2)
    for wname, prompt, system in WORKLOADS:
        for temp in (0.0, 0.7):
            before = len(windows(logpath))
            r, wall = request(
                [{"role": "system", "content": system},
                 {"role": "user", "content": prompt}], temp, max_tokens)
            time.sleep(0.15)
            rows = windows(logpath)[before:]
            stable = [x for x in rows if x["window"] > 10] or rows
            acc = sum(x["accepted"] for x in stable)
            prop = sum(x["proposed"] for x in stable)
            avg_acc = acc / len(stable) if stable else 0.0
            draft = sum(x["draft"] for x in stable) / len(stable) if stable else 0.0
            verify = sum(x["verify"] for x in stable) / len(stable) if stable else 0.0
            step = draft + verify
            ds = r.get("ds_sm86", {})
            tps = float(ds.get("decode_tps", 0.0) or 0.0)
            http_step = (avg_acc + 1.0) * 1000.0 / tps if tps > 0 else None
            content = r["choices"][0]["message"]["content"]
            rec = {
                "tag": tag, "workload": wname,
                "temp": temp, "max_tokens": max_tokens,
                "decode_tps": round(tps, 3),
                "avg_accepted": round(avg_acc, 4),
                "accept_rate_pct": round(100.0 * acc / prop, 2) if prop else None,
                "draft_ms": round(draft, 4),
                "verify_ms": round(verify, 4),
                "step_ms": round(step, 4),
                "http_step_ms": round(http_step, 4) if http_step else None,
                "windows": len(rows), "windows_stable": len(stable),
                "wall_s": round(wall, 2),
                "usage": r.get("usage", {}),
                "fffd": content.count("\ufffd"),
                "cuda_graph_captures": ds.get("cuda_graph_captures"),
                "cuda_graph_hits": ds.get("cuda_graph_hits"),
                "excerpt": content[:120],
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(json.dumps(rec, ensure_ascii=False), flush=True)
