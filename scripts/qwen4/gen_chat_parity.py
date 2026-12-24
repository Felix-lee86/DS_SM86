"""Qwen4 chat_template.jinja 렌더링 픽스처 생성(HF `apply_chat_template`와 같은 jinja2 환경).

사용: python scripts/qwen4/gen_chat_parity.py <chat_template.jinja> > crates/ds-core/tests/fixtures/qwen4_chat_cases.json
JSON 객체 키는 Rust(serde_json, 알파벳순)와 같은 입력이 되도록 재귀 정렬한다.
"""
import json, sys
import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class GenerationExt(Extension):  # HF의 {% generation %} 확장과 동일하게 본문만 통과시킨다.
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_pass", []), [], [], body).set_lineno(lineno)

    def _pass(self, caller):
        return caller()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def make_env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[jinja2.ext.loopcontrols, GenerationExt])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


def srt(x):
    if isinstance(x, dict):
        return {k: srt(x[k]) for k in sorted(x)}
    if isinstance(x, list):
        return [srt(v) for v in x]
    return x


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "날씨 조회 — city 필수",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}}
BARE = {"name": "add", "description": "두 수 덧셈", "parameters": {"type": "object", "properties": {"a": {"type": "number"}}}}
WRAPPED = {"function": {"name": "ping", "parameters": {}}}
TOOL_TURNS = [
    {"role": "system", "content": "도구를 적극 활용하라."},
    {"role": "user", "content": "서울과 부산 날씨?"},
    {"role": "assistant", "content": "확인해볼게요.", "reasoning_content": "두 도시 호출",
     "tool_calls": [call("c1", "get_weather", {"city": "서울", "days": 2}),
                    call("c2", "get_weather", {"city": "Busan", "opts": {"u": "c", "l": [1, 2.5, None, True]}})]},
    {"role": "tool", "tool_call_id": "c2", "content": "부산: 맑음"},
    {"role": "tool", "tool_call_id": "c1", "content": "서울: 흐림\n기온 3도"},
    {"role": "assistant", "content": "서울은 흐리고 부산은 맑아요."},
    {"role": "user", "content": "고마워"},
]

CASES = [
    ("기본 대화(system·developer)", None, dict(messages=[
        {"role": "system", "content": "당신은 도우미"}, {"role": "developer", "content": "간결하게"},
        {"role": "user", "content": "안녕하세요 😀"}])),
    ("effort off", "off", dict(messages=[{"role": "user", "content": "hi"}])),
    ("effort low", "low", dict(messages=[{"role": "user", "content": "hi"}])),
    ("effort high", "high", dict(messages=[{"role": "user", "content": "hi"}])),
    ("effort xhigh", "xhigh", dict(messages=[{"role": "user", "content": "hi"}])),
    ("tools + tool_response 2턴", None, dict(messages=TOOL_TURNS, tools=[WEATHER, BARE, WRAPPED])),
    ("tools xhigh 생성프롬프트 없음", "xhigh", dict(messages=TOOL_TURNS[:2], tools=[WEATHER], add_generation_prompt=False)),
    ("assistant 사고·공백 trim", "low", dict(messages=[
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "  \n답변  \n", "reasoning_content": "\n\n  생각  \n"},
        {"role": "user", "content": "q2"}])),
    ("preserve_thinking=false", "high", dict(preserve_thinking=False, messages=[
        {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
        {"role": "user", "content": "u3"}])),
    ("tool id 미매칭 → 입력 순서", None, dict(messages=[
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a", "f", {}), call("b", "f", {})]},
        {"role": "tool", "tool_call_id": "b", "content": "rb"}, {"role": "tool", "content": "rx"},
        {"role": "tool", "tool_call_id": "a", "content": "ra"}])),
    ("tool 구간 2개 독립 정렬", "off", dict(messages=[
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a", "f", {"k": "v"}), call("b", "g", {})]},
        {"role": "tool", "tool_call_id": "b", "content": "rb"}, {"role": "tool", "tool_call_id": "a", "content": "ra"},
        {"role": "assistant", "content": "중간", "tool_calls": [call("z", "h", {"x": "1\n2"})]},
        {"role": "tool", "tool_call_id": "z", "content": "rz"}])),
    ("assistant tool_calls 인자 없음·특수문자", "high", dict(messages=[
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a", "noargs", {}), call("b", "q", {"s": "따옴표\" 역슬래시\\ 탭\t", "n": 0, "f": -1.5, "e": []})]}])),
    ("빈 대화", None, dict(messages=[])),
]


def main():
    tpl = make_env().from_string(open(sys.argv[1], encoding="utf-8").read())
    out = []
    for name, effort, c in CASES:
        c = srt(c)
        kw = dict(messages=c["messages"], tools=c.get("tools") or None,
                  add_generation_prompt=c.get("add_generation_prompt", True),
                  preserve_thinking=c.get("preserve_thinking", True))
        if effort is not None:
            kw["reasoning_effort"] = effort
        expected = tpl.render(**kw)
        out.append({"name": name, "effort": effort, "messages": c["messages"], "tools": c.get("tools") or [],
                    "add_generation_prompt": kw["add_generation_prompt"],
                    "preserve_thinking": kw["preserve_thinking"], "expected": expected})
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)


main()
