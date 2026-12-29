import hashlib
import secrets
import time
from pathlib import Path

from common import check
from http_client import EvalClient

DEFAULT_COLD_K = (2, 8, 16)
DEFAULT_MILESTONES = (2, 8, 10, 16, 32, 64, 96, 128)
DEFAULT_DECODE_TOKENS = 96
HEURISTIC_CHARS_PER_TOKEN = 3
DEFAULT_SEED = 20261229

_FREEFORM_ANGLES = (
    '마지막 구간에 새로 추가된 관측 수치와 코드 기록을 바탕으로 잠재적 이상 징후와 원인을 추론하고, 현장 담당자가 확인해야 할 점검 사항을 서술문으로 설명하세요.',
    '문서 끝부분의 최신 기록과 앞선 흐름의 차이를 해석해 운영 리스크 2가지와 우선 대응 절차를 구체적인 한국어 문장으로 작성하세요.',
    '가장 마지막에 기록된 모듈·센서 항목의 동작 특성을 분석하고, 안정성 개선을 위한 실무 조치를 단계별 서술문으로 제안하세요.',
    '문서 마지막 구간의 수치 변동과 체크섬 기록을 근거로 장애 예방 시나리오와 검증 기준을 자유 서술 형식으로 정리하세요.',
)


def build_longctx_instruction(target_k, kind, idx):
    angle = _FREEFORM_ANGLES[idx % len(_FREEFORM_ANGLES)]
    tag = '진성 콜드' if kind == 'cold' else '누적'
    return (
        f'[{tag} {target_k}K 구간 분석 #{idx + 1}] {angle} '
        '원문 문장을 그대로 복사하지 말고 자연스러운 한국어 자유 서술로 3~4문장 이상 답하세요.'
    )


def parse_k_list(value):
    if isinstance(value, (list, tuple)):
        items = value
    else:
        text = str(value if value is not None else '').strip()
        items = [p.strip() for p in text.split(',') if p.strip()]
    out = []
    for item in items:
        text = str(item).strip().lower()
        if not text:
            continue
        if text.endswith('k'):
            text = text[:-1]
        try:
            k = int(float(text))
        except ValueError as exc:
            raise ValueError(f'잘못된 K 값: {item!r}') from exc
        if k <= 0:
            raise ValueError(f'K 값은 1 이상이어야 함: {item!r}')
        if k not in out:
            out.append(k)
    if not out:
        raise ValueError('K 목록이 비어 있음')
    return sorted(out)


def _load_encoder(tokenizer_json):
    if not tokenizer_json:
        return None
    p = Path(tokenizer_json)
    if p.is_dir():
        p = p / 'tokenizer.json'
    if not p.is_file():
        return None
    try:
        from tokenizers import Tokenizer
    except Exception:
        return None
    try:
        tok = Tokenizer.from_file(str(p))
        return lambda text: tok.encode(text, add_special_tokens=False).ids
    except Exception:
        return None


def count_tokens(text, encoder=None):
    if not text:
        return 0
    if encoder is not None:
        try:
            return len(encoder(text))
        except Exception:
            pass
    return max(1, len(text) // HEURISTIC_CHARS_PER_TOKEN)


def _id_word(seed, idx, tag):
    digest = hashlib.sha256(f'{seed}:{idx}:{tag}'.encode('utf-8')).hexdigest()
    return f'{tag}-{idx:06d}-{digest[:10]}'


def _make_segment(idx, seed):
    ident = _id_word(seed, idx, 'SEC')
    a = int(hashlib.sha256(f'{seed}:{idx}:a'.encode()).hexdigest()[:4], 16)
    b = int(hashlib.sha256(f'{seed}:{idx}:b'.encode()).hexdigest()[:4], 16)
    c = int(hashlib.sha256(f'{seed}:{idx}:c'.encode()).hexdigest()[:4], 16)
    domain = idx % 4
    if domain == 0:
        return (
            f"[문단 {idx:06d}] 기록 식별자 {ident}. {idx}번째 현장 관측에서 "
            f"온도 {a % 97}.{b % 10}도, 기압 {950 + b % 60} hPa, 습도 {c % 100}%가 기록되었다. "
            f"담당자는 관측값 {a:04x}{c:04x}를 점검표 {idx % 997}번에 옮겨 적었다."
        )
    if domain == 1:
        return (
            f"[SECTION {idx:06d}] Registry {ident}: station {a % 900 + 100} logged "
            f"pressure {b % 800 + 200} hPa and flow rate {c % 500 + 50} units. "
            f"Operator noted checksum {b:04x}-{c:04x} for batch {idx % 1009}."
        )
    if domain == 2:
        return (
            f"# module {ident}\n"
            f"def compute_{idx:06d}(values):\n"
            f"    base = {a % 1000}\n"
            f"    scale = {b % 97 + 2}\n"
            f"    return [(v * scale + base + {c % 37}) % 10007 for v in values]"
        )
    return (
        f"// record {ident}\n"
        f"fn measure_{idx:06d}(x: u32) -> u32 {{\n"
        f"    let bias = {a % 7919};\n"
        f"    let mask = {b % 251 + 1};\n"
        f"    (x.wrapping_mul(mask).wrapping_add(bias) ^ {c % 4093}) % 65521\n"
        f"}}"
    )


def _slice_to_tokens(text, target_tokens, encoder):
    target_tokens = max(1, int(target_tokens))
    if encoder is None:
        return text[:target_tokens * HEURISTIC_CHARS_PER_TOKEN]
    if count_tokens(text, encoder) <= target_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(text[:mid], encoder) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def build_document(target_tokens, seed=DEFAULT_SEED, encoder=None):
    target_tokens = max(1, int(target_tokens))
    parts = []
    idx = 0
    if encoder is None:
        target_chars = target_tokens * HEURISTIC_CHARS_PER_TOKEN
        size = 0
        while size < target_chars:
            seg = _make_segment(idx, seed)
            parts.append(seg)
            size += len(seg) + 2
            idx += 1
        return '\n\n'.join(parts)[:target_chars]
    text = ''
    while count_tokens(text, encoder) < target_tokens:
        batch = [_make_segment(idx + i, seed) for i in range(8)]
        text = '\n\n'.join(parts + batch)
        parts.extend(batch)
        idx += len(batch)
    return _slice_to_tokens(text, target_tokens, encoder)


def _prompt_from_document(doc, marker, instruction):
    return f'{marker}\n{doc}\n\n{instruction}'


def _vram_used_mib(client, timeout):
    r = client.get_health(timeout=min(30.0, timeout))
    if not r.ok or not isinstance(r.data, dict):
        return None
    v = r.data.get('vram_used_bytes')
    if isinstance(v, (int, float)) and v >= 0:
        return round(v / (1024 * 1024), 1)
    v = r.data.get('vram_used_mib')
    if isinstance(v, (int, float)) and v >= 0:
        return round(float(v), 1)
    return None


def _usage_cached(usage, server):
    details = usage.get('prompt_tokens_details') if isinstance(usage, dict) else None
    if isinstance(details, dict):
        v = details.get('cached_tokens')
        if isinstance(v, int) and v >= 0:
            return v
    if isinstance(usage, dict):
        v = usage.get('cached_tokens')
        if isinstance(v, int) and v >= 0:
            return v
    for key in ('cached_tokens', 'cached_toks'):
        v = server.get(key) if isinstance(server, dict) else None
        if isinstance(v, int) and v >= 0:
            return v
    return 0


def _round(v, nd=2):
    return round(float(v), nd) if isinstance(v, (int, float)) else None


def _measure(client, model, prompt, timeout, decode_tokens):
    resp = client.chat(
        [{'role': 'user', 'content': prompt}],
        model,
        stream=True,
        temperature=0.0,
        max_tokens=decode_tokens,
        timeout=timeout,
        reasoning_effort='none',
    )
    usage = resp.get('usage') if isinstance(resp.get('usage'), dict) else {}
    server = resp.get('ds_sm86') if isinstance(resp.get('ds_sm86'), dict) else {}
    pt = usage.get('prompt_tokens')
    comp = usage.get('completion_tokens')
    cached = _usage_cached(usage, server)
    if isinstance(pt, int) and pt > 0:
        cached = max(0, min(cached, pt))
        new_tokens = max(0, pt - cached)
        hit_pct = round(100.0 * cached / pt, 2)
    else:
        new_tokens = None
        hit_pct = None
    ttft = resp.get('ttft_ms')
    prefill = server.get('prefill_tps')
    if not isinstance(prefill, (int, float)) or prefill <= 0:
        if new_tokens and isinstance(ttft, (int, float)) and ttft > 0:
            prefill = new_tokens / (ttft / 1000.0)
        else:
            prefill = None
    decode = resp.get('decode_tps')
    if not isinstance(decode, (int, float)):
        decode = server.get('decode_tps')
    if not isinstance(decode, (int, float)):
        decode = None
    ok = bool(resp.get('ok')) and isinstance(pt, int) and pt > 0
    error = resp.get('error')
    if not ok and not error:
        error = 'missing_usage' if resp.get('ok') else f"http_{resp.get('status')}"
    row = {
        'ok': ok,
        'error': None if ok else error,
        'prompt_tokens': pt if isinstance(pt, int) else None,
        'ttft_ms': _round(ttft, 1),
        'prefill_tps': _round(prefill, 2),
        'decode_tps': _round(decode, 2),
        'cached_tokens': cached if isinstance(pt, int) else None,
        'new_tokens': new_tokens,
        'cache_hit_pct': hit_pct,
        'completion_tokens': comp if isinstance(comp, int) else None,
        'elapsed_ms': _round(resp.get('elapsed_ms'), 1),
        'vram_used_mib': _vram_used_mib(client, timeout),
    }
    return row


def run_longctx_sweep(
    base_url,
    model,
    mode='milestones',
    max_k=128,
    start_k=2,
    step_k=2,
    cold_k=DEFAULT_COLD_K,
    milestones=None,
    decode_tokens=DEFAULT_DECODE_TOKENS,
    timeout=180.0,
    tokenizer=None,
    seed=DEFAULT_SEED,
):
    mode = str(mode or 'off').strip().lower()
    if mode not in ('milestones', 'full'):
        raise ValueError(f'지원하지 않는 longctx 모드: {mode!r}')
    cold_list = parse_k_list(cold_k)
    milestone_list = parse_k_list(milestones) if milestones is not None else list(DEFAULT_MILESTONES)
    max_k = max(1, int(max_k))
    start_k = max(1, int(start_k))
    step_k = max(1, int(step_k))
    decode_tokens = max(1, int(decode_tokens))
    client = EvalClient(base_url, timeout=timeout)
    encoder = _load_encoder(tokenizer)
    health = client.get_health(timeout=min(30.0, timeout))
    health_data = health.data if health.ok and isinstance(health.data, dict) else {}
    ctx = health_data.get('ctx')
    ctx_limit_k = max(0, (int(ctx) - 512) // 1024) if isinstance(ctx, int) and ctx > 512 else None
    effective_max_k = min(max_k, ctx_limit_k) if ctx_limit_k is not None else max_k
    if mode == 'milestones':
        targets = [k for k in milestone_list if start_k <= k <= effective_max_k]
    else:
        targets = list(range(start_k, effective_max_k + 1, step_k))
    cold_targets = [k for k in cold_list if k <= effective_max_k]
    cold_rows = []
    for idx, k in enumerate(cold_targets):
        salt = f'{time.time_ns():x}-{secrets.token_hex(4)}'
        doc = build_document(k * 1024, seed=seed + k * 17, encoder=encoder)
        instruction = build_longctx_instruction(k, 'cold', idx)
        prompt = _prompt_from_document(doc, f'[LONGCTX-COLD salt={salt}]', instruction)
        row = _measure(client, model, prompt, timeout, decode_tokens)
        row['target_k'] = k
        cold_rows.append(row)
    cumulative_rows = []
    if targets:
        full_doc = build_document(max(targets) * 1024, seed=seed, encoder=encoder)
        for idx, k in enumerate(targets):
            doc = _slice_to_tokens(full_doc, k * 1024, encoder)
            instruction = build_longctx_instruction(k, 'cumulative', idx)
            prompt = _prompt_from_document(doc, f'[LONGCTX-DOC seed={seed}]', instruction)
            row = _measure(client, model, prompt, timeout, decode_tokens)
            row['target_k'] = k
            cumulative_rows.append(row)
    summary = summarize_longctx(cold_rows, cumulative_rows)
    details = {
        'mode': mode,
        'max_k_requested': max_k,
        'max_k_effective': effective_max_k,
        'ctx_limit_k': ctx_limit_k,
        'start_k': start_k,
        'step_k': step_k,
        'cold_targets_k': cold_targets,
        'cumulative_targets_k': targets,
        'decode_tokens': decode_tokens,
        'seed': seed,
        'tokenizer_mode': 'hf' if encoder is not None else 'heuristic',
        'cold_prefill': cold_rows,
        'cumulative_longctx': cumulative_rows,
        'summary': summary,
    }
    return details


def _numeric_values(rows, key):
    return [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]


def summarize_longctx(cold_rows, cumulative_rows):
    cold_pf = _numeric_values(cold_rows, 'prefill_tps')
    cold_dec = _numeric_values(cold_rows, 'decode_tps')
    cum_pf = _numeric_values(cumulative_rows, 'prefill_tps')
    cum_dec = _numeric_values(cumulative_rows, 'decode_tps')
    hits = _numeric_values(cumulative_rows, 'cache_hit_pct')
    dec_ok = [r for r in cumulative_rows if isinstance(r.get('decode_tps'), (int, float))]
    retention = None
    if len(dec_ok) >= 2 and dec_ok[0]['decode_tps'] > 0:
        retention = round(100.0 * dec_ok[-1]['decode_tps'] / dec_ok[0]['decode_tps'], 1)
    return {
        'cold_min_prefill_tps': _round(min(cold_pf)) if cold_pf else None,
        'cold_max_prefill_tps': _round(max(cold_pf)) if cold_pf else None,
        'cold_min_decode_tps': _round(min(cold_dec)) if cold_dec else None,
        'cold_max_decode_tps': _round(max(cold_dec)) if cold_dec else None,
        'cum_min_prefill_tps': _round(min(cum_pf)) if cum_pf else None,
        'cum_max_prefill_tps': _round(max(cum_pf)) if cum_pf else None,
        'cum_min_decode_tps': _round(min(cum_dec)) if cum_dec else None,
        'cum_max_decode_tps': _round(max(cum_dec)) if cum_dec else None,
        'decode_retention_pct': retention,
        'avg_cache_hit_pct': round(sum(hits) / len(hits), 2) if hits else None,
    }


def longctx_check(details):
    cold = details.get('cold_prefill') or []
    cum = details.get('cumulative_longctx') or []
    rows = cold + cum
    if not rows:
        return check(
            'longctx_sweep',
            False,
            detail=(
                f"실행 가능한 목표 K 없음 (mode={details.get('mode')} "
                f"ctx_limit_k={details.get('ctx_limit_k')})"
            ),
        )
    failed = [r for r in rows if not r.get('ok')]
    summary = details.get('summary') or {}
    detail = (
        f"콜드 {len(cold)}구간·누적 {len(cum)}구간 성공"
        f" · 누적 디코드 유지율 {summary.get('decode_retention_pct')}%"
        f" · 평균 캐시 적중률 {summary.get('avg_cache_hit_pct')}%"
    )
    if failed:
        detail = f'{detail} · 실패 {len(failed)}: ' + ', '.join(
            f"{r.get('target_k')}K({r.get('error')})" for r in failed[:4]
        )
    return check('longctx_sweep', not failed, detail=detail)


def _esc(v):
    return str(v if v is not None else '—').replace('\n', ' ').replace('|', '\\|')


def _num(v, fmt='{:.2f}'):
    return fmt.format(v) if isinstance(v, (int, float)) else '—'


def _md_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    return lines + ['| ' + ' | '.join(_esc(c) for c in row) + ' |' for row in rows]


def render_longctx_markdown(details):
    if not isinstance(details, dict) or not details:
        return []
    lines = ['', '### 콜드 프리필 구간별 (진성 콜드)']
    cold = details.get('cold_prefill') or []
    if cold:
        rows = []
        for r in cold:
            rows.append([
                f"{r.get('target_k')}K",
                r.get('prompt_tokens'),
                _num(r.get('prefill_tps')),
                _num(r.get('ttft_ms'), '{:.1f}'),
                _num(r.get('decode_tps')),
                r.get('cached_tokens'),
                _num(r.get('vram_used_mib'), '{:.1f}'),
            ])
        lines += _md_table(
            ['목표 K', '입력 tok', '프리필 tok/s', 'TTFT ms', '디코드 tok/s', '캐시 tok', 'VRAM MiB'],
            rows,
        )
    else:
        lines.append('- 콜드 프리필 결과 없음')
    lines += ['', '### 누적 프리필/디코드 곡선']
    cum = details.get('cumulative_longctx') or []
    if cum:
        rows = []
        for r in cum:
            rows.append([
                f"{r.get('target_k')}K",
                r.get('prompt_tokens'),
                r.get('new_tokens'),
                _num(r.get('prefill_tps')),
                _num(r.get('cache_hit_pct'), '{:.2f}%'),
                _num(r.get('decode_tps')),
                _num(r.get('ttft_ms'), '{:.1f}'),
                _num(r.get('vram_used_mib'), '{:.1f}'),
            ])
        lines += _md_table(
            [
                '구간 K',
                '입력 tok',
                '신규 tok',
                '프리필 tok/s',
                '캐시 적중률(%)',
                '디코드 tok/s',
                'TTFT ms',
                'VRAM MiB',
            ],
            rows,
        )
    else:
        lines.append('- 누적 프리필 결과 없음')
    s = details.get('summary') or {}
    if s:
        lines.append(
            f"- 누적 디코드 유지율 `{_num(s.get('decode_retention_pct'), '{:.1f}')}%`"
            f" · 평균 캐시 적중률 `{_num(s.get('avg_cache_hit_pct'), '{:.2f}')}%`"
            f" · 프리필 범위(콜드 `{_num(s.get('cold_min_prefill_tps'))}`~`{_num(s.get('cold_max_prefill_tps'))}`"
            f", 누적 `{_num(s.get('cum_min_prefill_tps'))}`~`{_num(s.get('cum_max_prefill_tps'))}` tok/s)"
        )
    return lines
