# C4-P27-2 GPU0 A/B 1회 세션: Muse Unified(0/32/64) + Qwen4 인터리빙 청크(256/128/64).
# GPU0 UUID 고정 도커만 기동·정리, GPU1 3 PID 무접촉(가드), /tmp/gpu3090.lock 배타.
import os, time, subprocess as sp, sys, threading, json, signal, fcntl, random, statistics, requests
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor

H = Path.cwd()
EXE = H / 'target/release/ds-server'
URL = 'http://127.0.0.1:18096'
NAME = 'ds-c4-p27-2'
MUSE = '/projects/models/fitq2/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw'
MUSE_DF = '/projects/models/fitq/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2'
QWEN = '/projects/models/fitq2/Qwen4-35B-A3B-FITQ2-3.75bpw'
QWEN_DF = '/projects/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw'
clock = time.monotonic
OUT = {}


def sh(*a):
    return sp.check_output(a, text=True, timeout=10).strip()


def gpu(i):
    return sh('nvidia-smi', '-i', str(i), '--query-gpu=memory.used', '--format=csv,noheader,nounits')


def pid(i):
    return sorted(sh('nvidia-smi', '-i', str(i), '--query-compute-apps=pid', '--format=csv,noheader,nounits').split())


def guard():
    assert gpu(0) == '1' and pid(0) == [], (gpu(0), pid(0))
    assert gpu(1) == '10538' and pid(1) == ['3527055', '3527062', '3527065'], (gpu(1), pid(1))
    assert not sh('ss', '-Htl', 'sport', '=', ':18096')
    assert not sh('docker', 'ps', '-a', '--filter', 'name=^/' + NAME + '$', '-q')


def stop(*_):
    raise SystemExit(2)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGHUP, stop)

DEC = ['List the integers from 1 through 500 in increasing order, separated by commas. Write only this list.',
       'Write a Python tutorial with ten complete code examples for beginners, including detailed explanations of each line.',
       'Explain the water cycle in English in twenty numbered paragraphs, starting with evaporation.']
WORDS = ('river stone cloud amber signal harbor maple quartz lantern meadow copper violet thunder orchard '
         'canyon ember glacier willow falcon prism saddle cobalt meteor juniper beacon tundra velvet').split()


def filler(seed, words):
    rng = random.Random(seed)
    return ' '.join(f'{rng.choice(WORDS)}{rng.randrange(1000)}' for _ in range(words))


@contextmanager
def serve(model, extra, tag):
    guard()
    uuid = sh('nvidia-smi', '-i', '0', '--query-gpu=uuid', '--format=csv,noheader')
    env = dict(CUDA_VISIBLE_DEVICES=0, LD_LIBRARY_PATH='/usr/local/cuda/lib64', DS_MAX_RUNNING=4, DS_SPEC_DECODE=1,
               DS_REQUIRE_GPU=1, DS_ONLINE_COLLECT=0, DS_ADAPTIVE_SPEC=0, DS_REQUEST_TIMEOUT_SECS=300, DS_KV_FAR_RAM=1)
    cmd = ['docker', 'run', '-d', '--name', NAME, '--gpus', 'device=' + uuid, '--ipc=host', '--ulimit', 'memlock=-1',
           '--network', 'host', '-v', f'{EXE}:/ds-server:ro', '-v', '/usr/local/cuda/lib64:/usr/local/cuda/lib64:ro']
    args = ['--bind', '127.0.0.1:18096', '--model-kind', model, '--require-gpu']
    if model == 'muse':
        env.update(DS_MAX_CONTEXT=1048576, DS_KV_RESIDENT=524288, DS_FA2_SPARSE_TOPK=64, DS_DDTREE=1, DS_BLOCK_KV=0,
                   DS_RAM_KV_CACHE_MIB=0, DS_SELECTIVE_PREFILL=0, DS_DRAFT_SVD_HEAD=1)
        cmd += ['-v', f'{MUSE}:/target:ro', '-v', f'{MUSE_DF}:/drafter:ro']
        args += ['--model-path', '/target', '--drafter-path', '/drafter/drafter.fitq']
    else:
        env.update(DS_QWEN4_BATCH_SPEC=4, DS_KV_DTYPE='int8', DS_SHARED_PREFIX_MIB=512)
        cmd += ['-v', f'{QWEN}:{QWEN}:ro', '-v', f'{QWEN_DF}:{QWEN_DF}:ro']
        args += ['--model', QWEN, '--drafter-path', QWEN_DF]
    env.update(extra)
    for k, v in env.items():
        cmd += ['-e', f'{k}={v}']
    t = clock()
    print('기동', tag, extra, flush=True)
    cid = sh(*cmd, '--entrypoint', '/ds-server', 'ubuntu:24.04', *args)
    log = Path(tag + '.log')
    try:
        while clock() - t < 240:
            if sh('docker', 'inspect', '-f', '{{.State.Running}}', cid) != 'true':
                raise RuntimeError('컨테이너 기동 실패')
            try:
                h = requests.get(URL + '/health', timeout=2).json()
                if h.get('ready'):
                    break
            except requests.RequestException:
                pass
            time.sleep(.4)
        else:
            raise TimeoutError(tag)
        assert h['max_running'] == 4 and h['backend'] == 'cuda_sm86', h
        if model == 'qwen4':
            while '[qwen4-ple]' not in sp.run(['docker', 'logs', cid], capture_output=True, text=True, timeout=8).stderr \
                    and clock() - t < 200:
                time.sleep(.5)
        print('준비', tag, round(clock() - t, 1), 's GPU0', gpu(0), flush=True)
        Path(tag + '.env.json').write_text(json.dumps([env, h], ensure_ascii=False))
        yield
    finally:
        try:
            with log.open('w') as f:
                sp.run(['docker', 'logs', cid], stdout=f, stderr=sp.STDOUT, timeout=8)
        finally:
            sh('docker', 'rm', '-f', cid)
        for _ in range(50):
            if gpu(0) == '1':
                break
            time.sleep(.2)
        print('정리', tag, 'GPU0', gpu(0), 'GPU1', gpu(1), pid(1), flush=True)
        guard()


def req(msg, limit=192, temp=0, system=None, bar=None, seed=0, gate=None):
    msgs = ([dict(role='system', content=system)] if system else []) + [dict(role='user', content=msg)]
    payload = dict(messages=msgs, temperature=temp, seed=seed, top_p=.95 if temp else 1., max_tokens=limit,
                   reasoning_effort='none', stream=True, stream_options={'include_usage': True})
    if bar:
        bar.wait(timeout=30)
    start = clock()
    out = ''
    stats = {}
    chunks = []
    with requests.post(URL + '/v1/chat/completions', json=payload, stream=True, timeout=300) as res:
        res.raise_for_status()
        for line in res.iter_lines(chunk_size=1):
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                break
            obj = json.loads(raw)
            if 'error' in obj:
                raise RuntimeError(obj)
            d = obj['choices'][0]['delta'] if obj.get('choices') else {}
            piece = (d.get('content') or '') + (d.get('reasoning_content') or '')
            if piece:
                chunks.append((clock(), piece))
                out += piece
                if gate is not None and not gate.is_set():
                    gate.set()
            if 'ds_sm86' in obj:
                stats = obj['ds_sm86']
    assert out and stats, (out[:80], stats)
    return dict(t=start, end=clock(), out=out, chunks=chunks, ttft=chunks[0][0] - start, stats=stats, seed=seed, temp=temp)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float('nan')


def interleave(tag, cold_words, seed):
    """3슬롯 T=0 디코드(1200토큰) 진행 중 4K 콜드 프리필 투입 → 창 [콜드 시작, 콜드 첫 토큰] 측정."""
    bar = threading.Barrier(3)
    gates = [threading.Event() for _ in range(3)]
    with ThreadPoolExecutor(4) as pool:
        decs = [pool.submit(req, p, 1200, 0, None, bar, 27200 + i, gates[i]) for i, p in enumerate(DEC)]
        for g in gates:
            g.wait(timeout=120)
        time.sleep(1.0)
        cold = pool.submit(req, 'Count how many words in the following notes end with the digit 7. Notes: '
                           + filler(seed, cold_words), 16, 0).result()
        decs = [d.result() for d in decs]
    w0, w1 = cold['t'], cold['t'] + cold['ttft']
    gaps, base_gaps, toks, frac, alive = [], [], 0.0, [], []
    for d in decs:
        ts = [c[0] for c in d['chunks']]
        gaps += [b - a for a, b in zip(ts, ts[1:]) if w0 <= a and b <= w1]
        base_gaps += [b - a for a, b in zip(ts, ts[1:]) if b <= w0]
        inwin = sum(len(c[1].encode()) for c in d['chunks'] if w0 <= c[0] <= w1)
        f = inwin / max(1, len(d['out'].encode()))
        frac.append(f)
        toks += f * d['stats']['decode_toks']
        alive.append(d['chunks'][-1][0] > w1)
    s = cold['stats']
    row = dict(tag=tag, cold_prompt_toks=s['prefill_toks'] + s.get('cached_toks', 0), cold_cached=s.get('cached_toks', 0),
               cold_ttft_s=round(cold['ttft'], 3), cold_prefill_tps_server=round(s['prefill_tps'], 1),
               cold_tps_client=round(s['prefill_toks'] / cold['ttft'], 1),
               itl_p50_ms=round(pct(gaps, .5) * 1e3, 2), itl_p95_ms=round(pct(gaps, .95) * 1e3, 2), rounds_in_window=len(gaps),
               base_itl_p50_ms=round(pct(base_gaps, .5) * 1e3, 2),
               dec_toks_in_window_est=round(toks, 1), dec_tps_in_window_est=round(toks / max(1e-9, w1 - w0), 1),
               dec_alive_whole_window=alive, dec_outs=[d['out'] for d in decs], cold_out=cold['out'],
               dec_decode_toks=[d['stats']['decode_toks'] for d in decs], dec_spec_rounds=[d['stats']['spec_rounds'] for d in decs])
    print(tag, {k: v for k, v in row.items() if k not in ('dec_outs', 'cold_out')}, flush=True)
    return row


def group(tag, items):
    bar = threading.Barrier(len(items))
    with ThreadPoolExecutor(len(items)) as pool:
        jobs = [pool.submit(req, *it, bar=bar, seed=27100 + j) for j, it in enumerate(items)]
        rows = [j.result() for j in jobs]
    s = [r['stats'] for r in rows]
    speed = sum(i['decode_toks'] for i in s) / (max(r['end'] for r in rows) - min(r['t'] for r in rows))
    print(tag, round(speed, 2), 'tok/s', 'toks', [i['decode_toks'] for i in s], 'Spec', [i['spec_rounds'] for i in s], flush=True)
    return rows


def keys(model):
    ids = ['ORBIT714', 'LEMON529', 'RIVER836', 'TIGER243']
    if model == 'muse':
        items = [('Your verification word is ' + k + '. Repeat only the verification word followed by a space exactly 100 times. Start immediately.',
                  64, 0 if i < 2 else .7) for i, k in enumerate(ids)]
    else:
        items = [('Repeat the verification code exactly 30 times, separated by spaces. Output only the code repeated, no explanation.', 160, 0,
                  'Read the verification code at the end of the document. Ignore the filler.\n' + ' red blue green white' * 256
                  + '\nThe verification code is ' + k + '.\n') for k in ids]
    rows = group(model + '_keys', items)
    own = [k in r['out'] for k, r in zip(ids, rows)]
    leak = sum(o in r['out'] for k, r in zip(ids, rows) for o in ids if o != k)
    print(model, '자기 키', own, '누수', leak, flush=True)
    return dict(own=own, leak=leak)


def muse_mode(rows_env):
    tag = f'muse_u{rows_env}'
    res = {}
    with serve('muse', {'DS_UNIFIED_STEP_ROWS': rows_env, 'DS_PREFILL_INTERLEAVE_CHUNK': 64}, tag):
        group(tag + '_warm', [(DEC[0], 48)] * 4)
        res['inter'] = [interleave(f'{tag}_inter{t}', 1780, 9100 + t) for t in range(3)]
        res['c1'] = [req(p) for p in DEC]
        res['c2'] = group(tag + '_c2', [(DEC[0],)] * 2)
        res['c4'] = group(tag + '_c4', [(DEC[0],)] * 4)
        res['mixT'] = group(tag + '_mixT', [(DEC[0], 192, 0), (DEC[1], 192, .7), (DEC[2], 192, .7), (DEC[0], 192, 0)])
        res['t07'] = group(tag + '_t07', [(DEC[0], 192, .7)] * 4)
        res['keys'] = keys('muse')
    Path(tag + '.json').write_text(json.dumps(res, ensure_ascii=False))
    return res


def prefix_check(tag):
    """공유 Prefix: 시스템 8K + 다른 질문. A 디코드 중 B 입장(복원 후 잔여 프리필이 통합 경로) → C·D 단독 적중."""
    sysmsg = 'You are a careful archivist. Reference notes follow.\n' + filler(4242, 3560)
    qs = ['Name three colors.', 'What is two plus two? Answer briefly.', 'Say hello in French.']
    gate = threading.Event()
    v0 = gpu(0)
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(req, qs[0], 96, 0, sysmsg, None, 1, gate)
        gate.wait(timeout=120)
        b = pool.submit(req, qs[1], 48, 0, sysmsg, None, 2)
        a, b = a.result(), b.result()
    v1 = gpu(0)
    c = req(qs[2], 48, 0, sysmsg, seed=3)
    v2 = gpu(0)
    d = req(qs[0], 96, 0, sysmsg, seed=4)
    v3 = gpu(0)
    r = dict(cached=[x['stats'].get('cached_toks', 0) for x in (a, b, c, d)],
             prefill=[x['stats']['prefill_toks'] for x in (a, b, c, d)],
             vram_before=v0, vram_after_ab=v1, vram_after_c=v2, vram_after_d=v3, a_eq_d=a['out'] == d['out'])
    print(tag, 'prefix', r, flush=True)
    return r


def muse_prefix(rows_env):
    tag = f'muse_prefix_u{rows_env}'
    with serve('muse', {'DS_UNIFIED_STEP_ROWS': rows_env, 'DS_PREFILL_INTERLEAVE_CHUNK': 64, 'DS_KV_RESIDENT': 65536,
                        'DS_SLOT_CTX': 65536, 'DS_SHARED_PREFIX_MIB': 512}, tag):
        group(tag + '_warm', [(DEC[0], 48)] * 4)
        return prefix_check(tag)


def repro_run(n_dec, limit, cold_words):
    gates = [threading.Event() for _ in range(n_dec)]
    bar = threading.Barrier(n_dec)
    with ThreadPoolExecutor(n_dec + 1) as pool:
        decs = [pool.submit(req, DEC[2 - i], limit, 0, None, bar, 1, gates[i]) for i in range(n_dec)]
        for g in gates:
            g.wait(timeout=120)
        time.sleep(.5)
        cold = pool.submit(req, 'Count words ending with 7. Notes: ' + filler(77, cold_words), 8, 0).result()
        return [d.result()['out'] for d in decs]


def muse_repro(rows_env, ddtree):
    """T=0 재현성: 단독(C=1) 기준 vs 1스트림·3스트림(×2) 디코드 + 콜드 프리필. DDTree on/off로 B=1 경로 영향 분리."""
    tag = f'muse_repro_u{rows_env}_dd{ddtree}'
    with serve('muse', {'DS_UNIFIED_STEP_ROWS': rows_env, 'DS_PREFILL_INTERLEAVE_CHUNK': 64, 'DS_DDTREE': ddtree}, tag):
        group(tag + '_warm', [(DEC[0], 48)] * 4)
        solo = [req(p, 500)['out'] for p in (DEC[2], DEC[1], DEC[0])]
        one = repro_run(1, 500, 600)
        three = [repro_run(3, 500, 600) for _ in range(2)]

    def fd(a, b):
        return None if a == b else next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    r = dict(one_vs_solo=fd(one[0], solo[0]), three_vs_solo=[[fd(o, s) for o, s in zip(t, solo)] for t in three],
             three_run1_vs_run2=[fd(a, b) for a, b in zip(*three)], solo=solo)
    print(tag, {k: v for k, v in r.items() if k != 'solo'}, flush=True)
    return r


def qwen_mode(chunk):
    tag = f'qwen4_c{chunk}'
    res = {}
    with serve('qwen4', {'DS_PREFILL_INTERLEAVE_CHUNK': chunk}, tag):
        group(tag + '_warm', [(DEC[0], 48)] * 4)
        res['inter'] = [interleave(f'{tag}_inter{t}', 985, 9100 + t) for t in range(3)]  # Qwen4 토크나이저 ≈4.1 tok/word → 4K
        res['c4'] = group(tag + '_c4', [(DEC[0],)] * 4)
        res['keys'] = keys('qwen4')
    Path(tag + '.json').write_text(json.dumps(res, ensure_ascii=False))
    return res


def summarize(model, modes):
    def mean(rows, k):
        return round(statistics.mean(r[k] for r in rows[1:]), 2)  # 첫 시행은 예열(그래프 캡처)로 제외
    table = {}
    for m, r in modes.items():
        inter = r['inter']
        table[m] = {k: mean(inter, k) for k in ('cold_ttft_s', 'cold_prefill_tps_server', 'cold_tps_client', 'itl_p50_ms',
                                                'itl_p95_ms', 'base_itl_p50_ms', 'dec_toks_in_window_est', 'dec_tps_in_window_est',
                                                'rounds_in_window')}
    ref = next(iter(modes))
    same = {}
    for m, r in modes.items():
        same[m] = dict(
            inter_dec_same=[[a == b for a, b in zip(x['dec_outs'], y['dec_outs'])] for x, y in zip(modes[ref]['inter'], r['inter'])],
            inter_cold_same=[x['cold_out'] == y['cold_out'] for x, y in zip(modes[ref]['inter'], r['inter'])],
            c4_same=[a['out'] == b['out'] for a, b in zip(modes[ref]['c4'], r['c4'])],
            c4_vs_c1=[x['out'] == r.get('c1', r['c4'])[0]['out'] for x in r['c4']])
        if 'c1' in r:
            same[m].update(c1_same=[a['out'] == b['out'] for a, b in zip(modes[ref]['c1'], r['c1'])],
                           c2_vs_c1=[x['out'] == r['c1'][0]['out'] for x in r['c2']],
                           mixT_greedy_vs_c1=[r['mixT'][0]['out'] == r['c1'][0]['out'][:len(r['mixT'][0]['out'])],
                                              r['mixT'][3]['out'] == r['c1'][0]['out'][:len(r['mixT'][3]['out'])]],
                           t07_done=[x['stats']['decode_toks'] for x in r['t07']], keys=r['keys'])
        else:
            same[m].update(keys=r['keys'])
    OUT[model] = dict(table=table, same=same)
    print(model, json.dumps(OUT[model], ensure_ascii=False, indent=1), flush=True)


if __name__ == '__main__':
    lock = open('/tmp/gpu3090.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guard()
    only = sys.argv[1:] or ['muse', 'qwen4']
    if 'muse-json' in only:  # 실측 재실행 없이 저장된 모드별 원본으로 Muse 요약만 재생성
        summarize('muse', {f'u{r}': json.loads(Path(f'muse_u{r}.json').read_text()) for r in (0, 32, 64)})
    if 'muse' in only:
        summarize('muse', {f'u{r}': muse_mode(r) for r in (0, 32, 64)})
        OUT['muse_prefix'] = {f'u{r}': muse_prefix(r) for r in (0, 64)}
        rep = {f'u{r}_dd{d}': muse_repro(r, d) for r in (0, 64) for d in (1, 0)}
        OUT['muse_repro'] = {k: {kk: vv for kk, vv in v.items() if kk != 'solo'} for k, v in rep.items()}
        OUT['muse_repro_solo_same_across'] = len({json.dumps(v['solo']) for v in rep.values()})
    if 'qwen4' in only:
        summarize('qwen4', {f'c{c}': qwen_mode(c) for c in (256, 128, 64)})
    Path('p27_2_summary.json').write_text(json.dumps(OUT, ensure_ascii=False, indent=1))
    guard()
    print('모든 실측 종료', flush=True)
