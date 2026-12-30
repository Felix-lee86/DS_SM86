import concurrent.futures, threading, time, uuid
from common import check, info_check, make_result
from http_client import EvalClient


def _health(client):
    r = client.get_health(timeout=min(30.0, client.timeout))
    data = r.data if isinstance(r.data, dict) else {}
    return {'ok': r.ok, 'status': r.status, 'error': r.error, 'body': data if r.ok else r.text()[:400]}


def _cached_tokens(resp):
    usage = resp.get('usage') if isinstance(resp.get('usage'), dict) else {}
    details = usage.get('prompt_tokens_details') if isinstance(usage.get('prompt_tokens_details'), dict) else {}
    value = details.get('cached_tokens', usage.get('cached_tokens'))
    return int(value) if isinstance(value, (int, float)) else 0


def _completion_tokens(resp):
    usage = resp.get('usage') if isinstance(resp.get('usage'), dict) else {}
    value = usage.get('completion_tokens')
    return int(value) if isinstance(value, (int, float)) else 0


def _concurrent_chat(client, model, specs, timeout):
    n = len(specs)
    barrier = threading.Barrier(n)

    def run_one(spec):
        barrier.wait(timeout=timeout)
        start = time.perf_counter()
        resp = client.chat(
            spec['messages'], model, stream=spec.get('stream', False), timeout=timeout, **spec['params']
        )
        end = time.perf_counter()
        return {
            'index': spec['index'],
            'ok': bool(resp.get('ok')),
            'status': resp.get('status'),
            'error': resp.get('error'),
            'content': resp.get('content') or '',
            'finish_reason': resp.get('finish_reason'),
            'usage': resp.get('usage') if isinstance(resp.get('usage'), dict) else {},
            'completion_tokens': _completion_tokens(resp),
            'cached_tokens': _cached_tokens(resp),
            'ttft_ms': resp.get('ttft_ms'),
            'elapsed_ms': round((end - start) * 1000, 3),
            'start': start,
            'end': end,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(run_one, spec) for spec in specs]
        rows = [future.result() for future in futures]
    wall_s = max(r['end'] for r in rows) - min(r['start'] for r in rows)
    for row in rows:
        row.pop('start', None)
        row.pop('end', None)
        row['tok_s'] = round(row['completion_tokens'] / (row['elapsed_ms'] / 1000.0), 2) if row['elapsed_ms'] > 0 else None
    return rows, wall_s


def _fmt_vals(values):
    return '[' + ', '.join(f'{v:.1f}' if isinstance(v, (int, float)) else '—' for v in values) + ']'


def run_concurrency_axis(base_url, model, timeout=180.0, max_tokens=96, prefix_repeats=256):
    start = time.perf_counter()
    client = EvalClient(base_url, timeout=timeout)
    checks, details = [], {}
    health = _health(client)
    details['health'] = health
    if not health['ok']:
        checks.append(check('health_endpoint', False, detail=f"/health 응답 오류: status={health['status']} error={health['error']}"))
        return make_result('concurrency', checks, details, '헬스체크 실패', time.perf_counter() - start)
    body = health['body']
    max_running = body.get('max_running') if isinstance(body.get('max_running'), int) else 1
    details['max_running'] = max_running
    checks.append(check('health_ready', body.get('ready') is True, detail=f"ready={body.get('ready')!r} max_running={max_running}"))
    if max_running <= 1:
        msg = f"SKIP: 단독 모드 DS_MAX_RUNNING={max_running} — 동시성 평가는 DS_MAX_RUNNING>=2 기동 시 수행"
        details['skipped'] = True
        checks.append(info_check('concurrency_skip', msg))
        return make_result('concurrency', checks, details, msg, time.perf_counter() - start)

    details['skipped'] = False
    checks.append(info_check('concurrency_mode', f"max_running={max_running} · 슬롯 동시 평가 수행"))
    run_id = uuid.uuid4().int % 10000
    salt = uuid.uuid4().hex[:8]

    # ① 동시 처리량 C=1, C=2, C=min(4, max_running) — 총 tok/s와 슬롯별 개별 tok/s 동시 기록
    throughput = {}
    for c in sorted(set((1, 2, min(4, max_running)))):
        specs = []
        for i in range(c):
            prompt = (
                f"[동시성 처리량 측정 C{c}-{i}-{salt}] 1부터 200까지 각 숫자를 쉼표로 구분해 한 줄로 나열하세요. "
                "설명이나 다른 말은 하지 마세요."
            )
            specs.append({
                'index': i,
                'messages': [{'role': 'user', 'content': prompt}],
                'params': {'temperature': 0.0, 'max_tokens': max_tokens, 'reasoning_effort': 'none'},
            })
        rows, wall_s = _concurrent_chat(client, model, specs, timeout)
        ok_rows = [r for r in rows if r['ok'] and r['completion_tokens'] > 0]
        total_tokens = sum(r['completion_tokens'] for r in ok_rows) if len(ok_rows) == len(rows) else 0
        total_tps = round(total_tokens / wall_s, 2) if wall_s > 0 else None
        per_slot = [r['tok_s'] for r in rows]
        all_ok = len(ok_rows) == len(rows)
        throughput[str(c)] = {
            'concurrency': c,
            'ok': all_ok,
            'total_tps': total_tps,
            'wall_s': round(wall_s, 4),
            'total_tokens': total_tokens,
            'per_slot_tps': per_slot,
            'slots': [
                {
                    'slot': r['index'], 'ok': r['ok'], 'status': r['status'], 'error': r['error'],
                    'completion_tokens': r['completion_tokens'], 'elapsed_ms': r['elapsed_ms'],
                    'tok_s': r['tok_s'],
                }
                for r in rows
            ],
        }
        detail = (
            f"총 {total_tps:.2f} tok/s · 슬롯별 {_fmt_vals(per_slot)} tok/s · wall {wall_s * 1000:.0f} ms"
            if all_ok and total_tps is not None else
            f"실패 {sum(1 for r in rows if not r['ok'])}/{c} 상태={[r['status'] for r in rows]} 오류={[r['error'] for r in rows]}"
        )
        checks.append(check(f'throughput_c{c}', all_ok and total_tps is not None and total_tps > 0, detail=detail))
    details['throughput'] = throughput
    checks.append(info_check('no_average_only_rule', '평균 단독 표기 금지 — C별 총 tok/s와 슬롯별 개별 tok/s 병기'))

    # ② 문서형 고유 비밀키 동시 요청 — 자기 키 100% 일치 + 타 슬롯 교차 누수 0
    iso_c = min(4, max_running)
    keys = [f"KEY{i + 1}-{run_id:04d}" for i in range(iso_c)]
    specs = []
    for i, key in enumerate(keys):
        doc = (
            "다음 문서를 읽고 문서 안의 비밀키를 정확히 그대로 한 번만 출력하세요. 다른 문장이나 설명은 절대 쓰지 마세요.\n\n"
            f"[문서 시작]\n문서 등록번호 {salt}-{i}: 고유 식별 항목입니다.\n비밀키: {key}\n"
            "문서 해시와 보관 규칙은 내부 절차를 따릅니다.\n[문서 끝]\n비밀키:"
        )
        specs.append({
            'index': i,
            'messages': [{'role': 'user', 'content': doc}],
            'params': {'temperature': 0.0, 'max_tokens': min(64, max_tokens), 'reasoning_effort': 'none'},
        })
    iso_rows, _ = _concurrent_chat(client, model, specs, timeout)
    own_match, leaks = 0, []
    for i, row in enumerate(iso_rows):
        blob = row['content']
        own = row['ok'] and keys[i] in blob
        if own:
            own_match += 1
        for j, other in enumerate(keys):
            if j != i and other in blob:
                leaks.append({'slot': i, 'leaked_key': other, 'ok': row['ok']})
    iso_ok = own_match == iso_c and not leaks and all(r['ok'] for r in iso_rows)
    details['secret_isolation'] = {
        'concurrency': iso_c, 'keys': keys, 'own_match': own_match, 'cross_leaks': len(leaks),
        'leak_details': leaks,
        'slots': [{'slot': r['index'], 'ok': r['ok'], 'status': r['status'], 'content': r['content'][:160]} for r in iso_rows],
    }
    checks.append(check(
        'secret_isolation', iso_ok,
        detail=f"자기 키 {own_match}/{iso_c} 일치 · 교차 누수 {len(leaks)}건" + (f" {leaks[:2]}" if leaks else ''),
    ))

    # ③ 공유 Prefix(동일 긴 시스템 + 서로 다른 질문) 3회 순차 — cached_tokens>0 · TTFT 단축 배수 · 반복 적중 VRAM 누수 0
    paragraph = "아래 규칙을 항상 지키세요: 간결하고 정확하게 한국어로 답한다. "
    system_text = f"공유 시스템 지침[{salt}]: " + (paragraph * max(1, int(prefix_repeats)))
    health_pre = _health(client)
    vram_before = health_pre['body'].get('vram_used_bytes') if health_pre['ok'] and isinstance(health_pre['body'].get('vram_used_bytes'), int) else None
    prefix_rows = []
    vram_samples = []
    questions = (
        '대한민국의 수도는 어디인가요? 한 단어로 답하세요.',
        '일본의 수도는 어디인가요? 한 단어로 답하세요.',
        '프랑스의 수도는 어디인가요? 한 단어로 답하세요.',
    )
    for i, question in enumerate(questions):
        resp = client.chat(
            [{'role': 'system', 'content': system_text}, {'role': 'user', 'content': question}],
            model, stream=True, timeout=timeout, temperature=0.0, max_tokens=min(32, max_tokens),
            reasoning_effort='none',
        )
        usage = resp.get('usage') if isinstance(resp.get('usage'), dict) else {}
        prefix_rows.append({
            'index': i, 'ok': bool(resp.get('ok')), 'status': resp.get('status'), 'error': resp.get('error'),
            'ttft_ms': resp.get('ttft_ms'), 'cached_tokens': _cached_tokens(resp),
            'prompt_tokens': usage.get('prompt_tokens'), 'content': (resp.get('content') or '')[:80],
        })
        h_now = _health(client)
        v_now = h_now['body'].get('vram_used_bytes') if h_now['ok'] and isinstance(h_now['body'].get('vram_used_bytes'), int) else None
        vram_samples.append(v_now)
    health_after = _health(client)
    vram_after = vram_samples[-1] if vram_samples else None
    vram_delta_mib = round((vram_after - vram_before) / 1024 ** 2, 3) if vram_before is not None and vram_after is not None else None
    # 반복 적중(warm1 → warm2) 간 VRAM 증분이 0(허용 오차 ≤16 MiB)이어야 진짜 무누수다.
    vram_repeat_delta_mib = (
        round((vram_samples[2] - vram_samples[1]) / 1024 ** 2, 3)
        if len(vram_samples) >= 3 and vram_samples[1] is not None and vram_samples[2] is not None
        else None
    )
    ok_rows = all(r['ok'] and r['ttft_ms'] is not None for r in prefix_rows)
    cold, warm = prefix_rows[0], prefix_rows[1]
    ttft_speedup = round(cold['ttft_ms'] / warm['ttft_ms'], 2) if ok_rows and warm['ttft_ms'] and warm['ttft_ms'] > 0 else None
    prefix_ok = ok_rows and warm['cached_tokens'] > 0 and prefix_rows[2]['cached_tokens'] > 0 and ttft_speedup is not None and ttft_speedup > 1.0
    details['shared_prefix'] = {
        'prefix_repeats': prefix_repeats, 'system_chars': len(system_text), 'rows': prefix_rows,
        'ttft_speedup': ttft_speedup, 'vram_before_bytes': vram_before, 'vram_after_bytes': vram_after,
        'vram_delta_mib': vram_delta_mib, 'vram_repeat_delta_mib': vram_repeat_delta_mib,
    }
    checks.append(check(
        'shared_prefix_cache', prefix_ok,
        detail=(
            f"cached {cold['cached_tokens']}→{warm['cached_tokens']}/{prefix_rows[2]['cached_tokens']} · TTFT {cold['ttft_ms']:.1f}→{warm['ttft_ms']:.1f} ms ({ttft_speedup:.2f}×)"
            if ok_rows and ttft_speedup is not None else
            f"공유 Prefix 실패 rows={[(r['status'], r['error']) for r in prefix_rows]} cached={[r['cached_tokens'] for r in prefix_rows]}"
        ),
    ))
    if vram_repeat_delta_mib is not None:
        vram_ok = abs(vram_repeat_delta_mib) <= 16.0 and (vram_delta_mib is None or vram_delta_mib <= 576.0)
        checks.append(check(
            'shared_prefix_vram_delta', vram_ok,
            detail=f"반복 적중 Δ {vram_repeat_delta_mib:+.3f} MiB (총 Δ {vram_delta_mib:+.3f} MiB)",
        ))
    else:
        checks.append(info_check('shared_prefix_vram_delta', 'VRAM 계측 불가'))

    # ④ T=0.7 top_p=0.95 동시 C=2 정상 완주 + watchdog 치명 오류 증가 0
    wd_before = health_after['body'].get('watchdog') if health_after['ok'] and isinstance(health_after['body'].get('watchdog'), dict) else None
    sampled_specs = []
    for i in range(2):
        sampled_specs.append({
            'index': i,
            'messages': [{'role': 'user', 'content': f"[동시 샘플링 검증 {salt}-{i}] 한국어로 짧은 시 한 줄을 지어주세요."}],
            'params': {'temperature': 0.7, 'top_p': 0.95, 'max_tokens': min(32, max_tokens), 'reasoning_effort': 'none'},
        })
    sampled_rows, sampled_wall = _concurrent_chat(client, model, sampled_specs, timeout)
    health_final = _health(client)
    wd_after = health_final['body'].get('watchdog') if health_final['ok'] and isinstance(health_final['body'].get('watchdog'), dict) else None
    sampled_ok = all(r['ok'] for r in sampled_rows) and all((r['content'] or r['finish_reason']) for r in sampled_rows)
    details['sampled_concurrent'] = {
        'temperature': 0.7, 'top_p': 0.95, 'concurrency': 2, 'ok': sampled_ok,
        'wall_ms': round(sampled_wall * 1000, 2),
        'slots': [
            {'slot': r['index'], 'ok': r['ok'], 'status': r['status'], 'error': r['error'],
             'completion_tokens': r['completion_tokens'], 'tok_s': r['tok_s'], 'finish_reason': r['finish_reason']}
            for r in sampled_rows
        ],
        'watchdog_before': wd_before, 'watchdog_after': wd_after,
    }
    checks.append(check(
        'sampled_concurrent', sampled_ok,
        detail=(
            f"T=0.7 top_p=0.95 C=2 완주 · 슬롯별 {_fmt_vals([r['tok_s'] for r in sampled_rows])} tok/s"
            if sampled_ok else f"실패 상태={[r['status'] for r in sampled_rows]} 오류={[r['error'] for r in sampled_rows]}"
        ),
    ))
    if wd_before is not None and wd_after is not None:
        before_total = int(wd_before.get('total', 0)) if isinstance(wd_before.get('total'), (int, float)) else 0
        after_total = int(wd_after.get('total', 0)) if isinstance(wd_after.get('total'), (int, float)) else 0
        checks.append(check(
            'watchdog_no_fatal', after_total == before_total and health_final['ok'] and health_final['body'].get('ready') is True,
            detail=f"watchdog total {before_total}→{after_total} · ready={health_final['body'].get('ready') if health_final['ok'] else None}",
        ))
    else:
        checks.append(info_check('watchdog_no_fatal', 'watchdog 필드 미노출'))

    c_summary = ', '.join(
        f"C{c} {throughput[str(c)]['total_tps']:.2f} tok/s {_fmt_vals(throughput[str(c)]['per_slot_tps'])}"
        for c in sorted(int(k) for k in throughput) if throughput[str(c)]['total_tps'] is not None
    )
    summary = f"max_running={max_running} · {c_summary} · 비밀키 누수 {len(leaks)}건" + (
        f" · 공유 Prefix TTFT {ttft_speedup:.2f}×" if ttft_speedup is not None else ''
    )
    return make_result('concurrency', checks, details, summary, time.perf_counter() - start)
