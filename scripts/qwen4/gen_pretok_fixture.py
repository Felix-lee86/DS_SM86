"""Qwen4 사전 토큰화 퍼지 픽스처 생성: 파이썬 `regex`(전방탐색 지원)로 정답 분할을 만든다.

사용: python scripts/qwen4/gen_pretok_fixture.py > crates/ds-core/tests/fixtures/qwen4_pretok_cases.json
"""
import json, random, sys
import regex

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
RX = regex.compile(PAT)
POOL = ["a", "Z", "é", "한", "あ", "你", "1", "٣", "²", " ", " ", "  ", "\n", "\r", "\r\n", "\t",
        "\u00a0", "\u3000", "\u2028", "!", "(", ".", "'", "s", "T", "re", "LL", "d", "\u0301", "\u0e31",
        "😀", "\u200d", "_", "<", "|", "ſ", "’"]
FIXED = ["Hello, world!", "it's I'M YOU'RE we'VE they'LL he'd 'S 'x", "a\n\n\nb", "x   \n   y\t\t z",
         "\r\n\r\n x \r\n\n", "  leading and trailing  ", "e\u0301 a\u0301!\u0301b", "   ", "", " ", "'", "'s'",
         "ſ's 'ſ", "1234567890 3.14159", "\u0301", " \u0301x", "!\u0301", "x \u00a0 y", "\n \n", " \n ", "a \t\n b"]
random.seed(20261224)
cases = list(FIXED)
for _ in range(600):
    cases.append("".join(random.choice(POOL) for _ in range(random.randint(1, 14))))
out = [{"text": t, "pieces": [m.group(0) for m in RX.finditer(t)]} for t in cases if t]
for c in out:
    assert "".join(c["pieces"]) == c["text"], c
json.dump(out, sys.stdout, ensure_ascii=False)
