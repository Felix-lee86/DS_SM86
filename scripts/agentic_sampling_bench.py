#!/usr/bin/env python3
"""도구 호출 에이전트 시나리오(12종) 샘플링 대조 벤치.

`T=0`(greedy)과 권장 샘플링(`T>0`, `top_p`, `top_k`)에서 같은 시나리오의 성공률을 비교한다.
성공 = 필수 도구 호출을 모두 수행하고 최종 답변에 정답 키워드가 포함됨.
조기 중단 = 필수 도구 호출이 남았는데 `finish_reason=stop`(도구 호출 없는 텍스트 턴)으로 끝남.

사용: python3 agentic_sampling_bench.py --url http://127.0.0.1:18096 \
        --temperature 1.0 --top-p 0.95 --top-k 64 --repeat 3 --out result.json
"""
import argparse
import json
import sys
import time
import urllib.request

FS = {
    "config.toml": 'name = "orbit"\nport = 8080\nworkers = 4\n',
    "Cargo.toml": '[package]\nname = "orbit"\nversion = "3.7.2"\nedition = "2021"\n',
    "src/main.rs": 'mod store;\nfn main() {\n    println!("orbit start");\n}\n',
    "src/store.rs": "pub const CACHE_LIMIT: usize = 4096;\npub fn get() {}\n",
    "README.md": "# orbit\n주 언어는 Rust이며 라이선스는 MIT이다.\n",
    "docs/notes.txt": "배포 담당자는 김하늘이다.\n",
}
DIRS = {
    ".": ["config.toml", "Cargo.toml", "README.md", "src/", "docs/"],
    "src": ["main.rs", "store.rs"],
    "docs": ["notes.txt"],
}
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "파일 내용을 읽는다",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "list_dir", "description": "디렉터리 항목을 나열한다",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "search", "description": "프로젝트 전체에서 문자열을 검색한다",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "파일을 쓴다",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
]
# (질문, 필수 도구 호출 [(도구, 인자 부분문자열)], 정답 키워드)
SCENARIOS = [
    ("config.toml의 port 값이 뭐야?", [("read_file", "config.toml")], "8080"),
    ("Cargo.toml에 적힌 패키지 버전을 알려줘.", [("read_file", "Cargo.toml")], "3.7.2"),
    ("src 디렉터리에 어떤 파일들이 있는지 알려줘.", [("list_dir", "src")], "store.rs"),
    ("src/store.rs의 CACHE_LIMIT 값은?", [("read_file", "store.rs")], "4096"),
    ("README.md를 읽고 라이선스가 뭔지 알려줘.", [("read_file", "README.md")], "MIT"),
    ("docs/notes.txt를 읽고 배포 담당자 이름을 알려줘.", [("read_file", "notes.txt")], "김하늘"),
    ("프로젝트에서 CACHE_LIMIT이 정의된 곳을 검색해서 그 값을 알려줘.", [("search", "CACHE_LIMIT")], "4096"),
    ("루트 디렉터리를 나열한 뒤 config.toml을 읽고 workers 값을 알려줘.",
     [("list_dir", "."), ("read_file", "config.toml")], "4"),
    ("src/main.rs를 읽고, 거기서 가져오는 모듈의 파일을 읽어 상수 값을 알려줘.",
     [("read_file", "main.rs"), ("read_file", "store.rs")], "4096"),
    ("Cargo.toml과 config.toml을 둘 다 읽고 패키지 이름과 포트를 알려줘.",
     [("read_file", "Cargo.toml"), ("read_file", "config.toml")], "8080"),
    ("docs 디렉터리를 나열하고 안의 파일을 읽어 담당자를 알려줘.",
     [("list_dir", "docs"), ("read_file", "notes.txt")], "김하늘"),
    ("notes.txt라는 파일의 위치를 검색으로 찾을 수 없으면 docs를 나열해 확인하고, 내용을 읽어 담당자를 알려줘.",
     [("read_file", "notes.txt")], "김하늘"),
]
EXTRA_TOOLS = [
    {"type": "function", "function": {"name": n, "description": d + " (자세한 사용 규칙: 호출 전 대상 경로를 확인하고, 결과가 길면 요약해 보고한다. 위험한 작업은 사용자 확인 후에만 수행한다.)",
     "parameters": {"type": "object", "properties": {k: {"type": "string", "description": k + " 값"} for k in ks}, "required": list(ks[:1])}}}
    for n, d, ks in [
        ("bash", "셸 명령을 실행한다", ("command", "timeout")), ("glob", "글롭 패턴으로 파일을 찾는다", ("pattern", "path")),
        ("grep", "정규식으로 파일 내용을 검색한다", ("pattern", "path", "include")), ("edit", "파일의 문자열을 치환한다", ("path", "old", "new")),
        ("todo_write", "작업 목록을 갱신한다", ("todos",)), ("web_fetch", "URL 내용을 가져온다", ("url", "prompt")),
        ("task", "하위 에이전트에 작업을 위임한다", ("description", "prompt")), ("git_diff", "변경 사항을 보여준다", ("path",)),
        ("run_tests", "테스트를 실행한다", ("target",)), ("ask_user", "사용자에게 질문한다", ("question",)),
    ]
]
HEAVY_RULES = "\n".join(
    f"{i}. 규칙 {i}: 작업을 시작하기 전에 관련 파일을 먼저 확인하고, 추측하지 말고 도구로 사실을 검증한다. 변경은 최소 범위로 하고 "
    f"테스트 가능한 단위로 나눈다. 불확실하면 가정을 명시하고 진행한다. 출력은 간결한 한국어로 하며 불필요한 서론을 쓰지 않는다."
    for i in range(1, 81))
SYSTEM_HEAVY = "너는 터미널 기반 코딩 에이전트다. 아래 규칙을 따른다.\n" + HEAVY_RULES + "\n사실 확인은 반드시 도구를 호출해 수행하고, 도구 결과를 근거로 최종 답을 한국어로 간결히 말한다."
SYSTEM = "너는 코드베이스를 다루는 에이전트다. 사실 확인은 반드시 도구를 호출해 수행하고, 도구 결과를 근거로 최종 답을 한국어로 간결히 말한다."


def post(url, body, timeout=300):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def post_stream(url, body, timeout=300):
    """SSE 응답을 비스트리밍 응답과 같은 구조로 합친다."""
    body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    msg = {"role": "assistant", "content": None}
    calls = {}
    finish = None
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])
            if ch.get("usage"):
                usage = ch["usage"]
            if not ch.get("choices"):
                continue
            c = ch["choices"][0]
            finish = c.get("finish_reason") or finish
            d = c.get("delta", {})
            if d.get("content"):
                msg["content"] = (msg["content"] or "") + d["content"]
            if d.get("reasoning_content"):
                msg["reasoning_content"] = msg.get("reasoning_content", "") + d["reasoning_content"]
            for tc in d.get("tool_calls", []):
                cur = calls.setdefault(tc["index"], {"id": tc.get("id"), "type": "function",
                                                     "function": {"name": "", "arguments": ""}})
                cur["id"] = tc.get("id") or cur["id"]
                f = tc.get("function", {})
                cur["function"]["name"] += f.get("name") or ""
                cur["function"]["arguments"] += f.get("arguments") or ""
    msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": usage}


def run_tool(name, args):
    if name == "read_file":
        return FS.get(args.get("path", "").lstrip("./"), "오류: 파일 없음")
    if name == "list_dir":
        return "\n".join(DIRS.get(args.get("path", ".").strip("/") or ".", ["오류: 디렉터리 없음"]))
    if name == "search":
        q = args.get("query", "")
        hits = [f"{p}:{i+1}:{l}" for p, t in FS.items() for i, l in enumerate(t.splitlines()) if q and q in l]
        return "\n".join(hits) or "결과 없음"
    if name == "write_file":
        return "ok"
    return "오류: 알 수 없는 도구"


def run_scenario(url, idx, sampling, effort, seed, max_turns=8, stream=False, drop_reasoning=False, heavy=False):
    q, required, keyword = SCENARIOS[idx]
    msgs = [{"role": "system", "content": SYSTEM_HEAVY if heavy else SYSTEM}, {"role": "user", "content": q}]
    tools = TOOLS + EXTRA_TOOLS if heavy else TOOLS
    pending = list(required)
    trace = []
    verdict = "fail:max_turns"
    final = ""
    for turn in range(max_turns):
        body = {"model": "muse-glimmer-1.5", "messages": msgs, "tools": tools, "tool_choice": "auto",
                "reasoning_effort": effort, "max_tokens": 4096, "seed": seed + turn, **sampling}
        resp = (post_stream if stream else post)(url, body)
        ch = resp["choices"][0]
        m = ch["message"]
        calls = m.get("tool_calls") or []
        trace.append({"turn": turn, "finish": ch["finish_reason"], "content": m.get("content"),
                      "reasoning": (m.get("reasoning_content") or "")[:400],
                      "calls": [(c["function"]["name"], c["function"]["arguments"]) for c in calls],
                      "tokens": resp.get("usage", {}).get("completion_tokens")})
        if not calls:
            final = m.get("content") or ""
            if pending:
                verdict = "fail:premature_stop"  # 필수 도구 호출 없이 텍스트 턴으로 종료
            elif keyword in final:
                verdict = "pass"
            else:
                verdict = "fail:wrong_answer"
            break
        msgs.append({"role": "assistant", "content": m.get("content"), "tool_calls": calls,
                     **({"reasoning_content": m["reasoning_content"]}
                        if m.get("reasoning_content") and not drop_reasoning else {})})
        for c in calls:
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
            except Exception:
                args = {}
            pending = [(n, s) for n, s in pending if not (n == name and s in json.dumps(args, ensure_ascii=False))]
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": run_tool(name, args)})
    return {"scenario": idx, "verdict": verdict, "final": final, "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18096")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--drop-reasoning", action="store_true", help="이력에 reasoning_content를 되돌려 보내지 않음(일반 클라이언트)")
    ap.add_argument("--heavy", action="store_true", help="긴 시스템 프롬프트 + 도구 14종(실제 에이전트 유사)")
    ap.add_argument("--only", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sampling = {"temperature": a.temperature}
    if a.top_p is not None:
        sampling["top_p"] = a.top_p
    if a.top_k is not None:
        sampling["top_k"] = a.top_k
    results = []
    t0 = time.time()
    for rep in range(a.repeat):
        for i in (a.only if a.only is not None else range(len(SCENARIOS))):
            r = run_scenario(a.url, i, sampling, a.effort, seed=1000 * (rep + 1) + 17 * i,
                             stream=a.stream, drop_reasoning=a.drop_reasoning, heavy=a.heavy)
            r["rep"] = rep
            results.append(r)
            print(f"rep{rep} s{i:02d} {r['verdict']}", flush=True)
    npass = sum(r["verdict"] == "pass" for r in results)
    npre = sum(r["verdict"] == "fail:premature_stop" for r in results)
    print(f"SUMMARY sampling={sampling} effort={a.effort} pass={npass}/{len(results)} premature_stop={npre} "
          f"secs={time.time()-t0:.0f}")
    if a.out:
        json.dump({"sampling": sampling, "effort": a.effort, "pass": npass, "total": len(results),
                   "premature_stop": npre, "results": results}, open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
