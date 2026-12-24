#!/usr/bin/env python3
"""한국어 기술 문서 바늘 검증: 요청을 고정하고 응답과 계측값을 기록한다."""
import argparse
import hashlib
import json
import random
import time
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

ROOTS = [Path(p) for p in (
    '/projects/DS_SM86', '/projects/MusicLab',
    '/projects/MaroStudio/projects/llm-dashboard',
    '/projects/MaroStudio/GPT-SoVITS/docs/ko', '/projects/FELIX-01-redesign',
    '/projects/cp_engine', '/projects/family-messenger',
)]
TOKENIZER = '/projects/models/fitq/Muse-Glimmer-1.5-30B-FITQ-t4/tokenizer.json'
FACTS = [('암호코드', 'ORION-7392-SEOUL'), ('긴급예산 승인액', '4억 8,500만원'),
         ('영문 식별자', 'NOVA-KOREA-PRIME')]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def norm(x):
    return ''.join(x.split())


def prepare(out, seeds=(), spread3=False):
    tok = Tokenizer.from_file(TOKENIZER)
    paths = sorted({p for root in ROOTS for pattern in ('*.md', 'docs/*.md', 'deploy/*.md')
                    for p in root.glob(pattern)})
    parts, sources, seen = [], [], set()
    for p in paths:
        raw = p.read_bytes()
        h = digest(raw)
        s = raw.decode('utf-8', errors='replace')
        if h in seen or sum('가' <= c <= '힣' for c in s) < 1000:
            continue
        seen.add(h)
        parts.append('\n\n' + s + '\n\n')
        sources.append({'path': str(p), 'sha256': h})
    if seeds:
        order = list(range(len(parts)))
        random.Random(seeds[0]).shuffle(order)
        parts = [parts[i] for i in order]
        sources = [sources[i] for i in order]
    corpus = ''.join(parts)
    offsets = tok.encode(corpus, add_special_tokens=False).offsets
    if len(offsets) < 105001:
        raise ValueError(f'중복 제거 문서가 부족합니다: {len(offsets)} 토큰')
    cases = []
    specs = ((f's{seeds[0]}-55k-sp3', 53000, 'sp3', True), (f's{seeds[0]}-100k-sp3', 98000, 'sp3', True)) if seeds and spread3 else \
        ((f's{seeds[0]}-55k-45-3', 53000, .45, False), (f's{seeds[0]}-100k-45-3', 98000, .45, False)) if seeds else (
        ('55k-20', 53000, .20, True), ('55k-45', 53000, .45, True),
        ('55k-75', 53000, .75, True), ('55k-45-3', 53000, .45, False),
        ('100k-45-3', 98000, .45, False),
    )
    for name, count, position, spread in specs:
        source = corpus[:offsets[count][0]]
        if position == 'sp3':
            # 서로 다른 깊이(15/50/85%)의 바늘 3개를 모두 묻는다.
            spans = [int(count * x) for x in (.15, .50, .85)]
            q = FACTS
        elif spread:
            spans = [int(count * x) for x in (.20, .45, .75)]
            q = [FACTS[(.20, .45, .75).index(position)]]
        else:
            spans = [int(count * position)] * 3
            q = FACTS
        cursor, segments = 0, []
        for idx, (key, value) in sorted(zip(spans, FACTS)):
            char_idx = offsets[idx][0]
            segments.append(source[cursor:char_idx])
            segments.append(f'\n[확정 회의 기록] {key}: {value}.\n')
            cursor = char_idx
        segments.append(source[cursor:])
        question = ', '.join(k for k, _ in q)
        # 요청별 첫 청크를 다르게 만들어 별도 레고 Exact 캐시의 매칭을 막는다.
        prompt = f'검사 식별번호 {name}. 다음 문서에서 확정 회의 기록을 찾으세요.\n' + ''.join(segments)
        prompt += f'\n문서에 기록된 {question}은 각각 무엇입니까? 값만 정확히 답하세요.'
        body = {'model': 'muse-glimmer-1.5', 'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0, 'reasoning_effort': 'none', 'max_tokens': 256}
        raw = json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode()
        file = out / (name + '.json')
        file.write_bytes(raw)
        cases.append({'name': name, 'sha256': digest(raw), 'expected': [v for _, v in q],
                      'tokenizer_estimate': len(tok.encode(prompt, add_special_tokens=False).ids)})
    (out / 'manifest.json').write_text(json.dumps({'sources': sources, 'cases': cases}, ensure_ascii=False, indent=2), encoding='utf8')


def run(root, name, only=()):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    results = []
    for case in manifest['cases']:
        if only and case['name'] not in only:
            continue
        raw = (root / (case['name'] + '.json')).read_bytes()
        assert digest(raw) == case['sha256']
        req = urllib.request.Request('http://127.0.0.1:18096/v1/chat/completions', data=raw,
                                     headers={'Content-Type': 'application/json'})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=1800) as response:
            data = json.load(response)
        stats = data['ds_sm86']
        answer = data['choices'][0]['message']['content']
        result = {'name': case['name'], 'request_sha256': case['sha256'],
                  'expected': case['expected'], 'answer': answer,
                  'found': [norm(v) in norm(answer) for v in case['expected']],
                  'cached_toks': stats['cached_toks'], 'usage': data['usage'],
                  'prefill_toks': stats['prefill_toks'], 'prefill_tps': stats['prefill_tps'],
                  'prefill_ms': stats['prefill_toks'] / stats['prefill_tps'] * 1000,
                  'decode_tps': stats['decode_tps'], 'engine_round_ms': stats['engine_round_ms'],
                  'wall_ms': (time.monotonic() - start) * 1000}
        results.append(result)
        (root / (name + '.json')).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf8')
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if stats['cached_toks'] != 0 or stats['prefill_toks'] != data['usage']['prompt_tokens']:
            raise RuntimeError('캐시 복원 또는 프리필 통계 불일치: 콜드 기준 측정 중단')


SHORT = ['대한민국의 수도는 어디이고 그 도시의 특징을 세 문장으로 설명하세요.',
         '파이썬으로 피보나치 수열을 반환하는 함수를 작성하세요.',
         'Explain the difference between TCP and UDP in four sentences.',
         '1부터 100까지의 합을 단계별로 계산하세요.',
         '김치찌개를 맛있게 끓이는 방법을 순서대로 알려주세요.',
         'Write a haiku about autumn rain.',
         '광합성이 일어나는 과정을 간단히 설명하세요.',
         'List five common sorting algorithms with their time complexity.']


def short(root, name):
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for prompt in SHORT:
        body = {'model': 'muse-glimmer-1.5', 'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0, 'reasoning_effort': 'none', 'max_tokens': 128}
        req = urllib.request.Request('http://127.0.0.1:18096/v1/chat/completions',
                                     data=json.dumps(body, ensure_ascii=False).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=600) as response:
            data = json.load(response)
        results.append({'prompt': prompt, 'answer': data['choices'][0]['message']['content']})
    (root / (name + '.json')).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf8')
    print(name, len(results), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run', 'short'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--name', default='result')
    parser.add_argument('--spread3', action='store_true')
    parser.add_argument('--only', nargs='*', default=[])
    parser.add_argument('--seed', type=int, nargs='*', default=[])
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.action == 'short':
        short(args.directory, args.name)
    elif args.action == 'prepare':
        prepare(args.directory, tuple(args.seed), args.spread3)
    else:
        run(args.directory, args.name, tuple(args.only))
