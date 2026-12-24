"""실제 Qwen4 tokenizer.json으로 HF `tokenizers`(정답)의 퍼지 인코딩 결과를 만든다.

사용: python gen_hf_fuzz.py <tokenizer.json> <out.json> [N]
Rust 쪽은 QWEN4_FUZZ_JSON=<out.json> QWEN4_MODEL_DIR=<dir> 로 `qwen4_tokenizer_fuzz`를 실행한다.
"""
import json, random, sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
random.seed(7)
POOL = ["Hello", " world", "the", " quick", "brown", "fox", "한국어", " 안녕하세요", "こんにちは", "你好", "Привет", "مرحبا",
        "123", "3.14", "٣٤٥", "²", "x", "(", ")", "{", "}", "[", "]", ",", ".", ";", ":", "!", "?", "'s", "'LL", "n't",
        " ", "  ", "   ", "\n", "\n\n", "\r\n", "\t", "\u00a0", "\u3000", "é", "e\u0301", "\u0301", "😀", "🇺🇸", "👨\u200d👩",
        "def f(x):", "return x", "#", "//", "/*", "*/", "->", "=>", "==", "<", ">", "</", "<|", "|>", "<|im_", "<|im_start|>",
        "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "<|fim_prefix|>",
        "<|endoftext|>", "<|vision_start|>", "<|IM_END|>", "_", "-", "—", "…", "€", "\u0000", "\x7f"]
texts = ["".join(random.choice(POOL) for _ in range(random.randint(1, 25))) for _ in range(n)]
json.dump([{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in texts],
          open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
