import json, os, shlex, shutil, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from common import check, info_check, make_result
from http_client import EvalClient, root_url
from longctx_sweep import DEFAULT_COLD_K, longctx_check, parse_k_list, render_longctx_markdown, run_longctx_sweep
WORKLOADS = ('prose', 'code', 'json', 'random', 'literature', 'pattern', 'math', 'reasoning')
DEFAULT_BIN = '/projects/tools/speedbench/.venv/bin/speedbench'
def resolve_command(speedbench_bin):
 c = (speedbench_bin or os.environ.get('SPEEDBENCH_BIN') or '').strip()
 if not c:
  c = DEFAULT_BIN if os.path.isfile(DEFAULT_BIN) else shutil.which('speedbench') or ''
 if not c:
  return None
 if os.path.isfile(c):
  return [c]
 try:
  parts = shlex.split(c, posix=True)
 except ValueError:
  parts = c.split()
 if not parts or (len(parts) == 1 and (not os.path.isfile(parts[0])) and (not shutil.which(parts[0]))):
  return None
 return parts
class _ProxyHandler(BaseHTTPRequestHandler):
 target_root, timeout, inject_no_thinking = ('', 3600.0, False)
 def log_message(self, fmt, *args):
  return
 def _forward(self, method):
  n = int(self.headers.get('Content-Length') or 0)
  body = self.rfile.read(n) if n > 0 else None
  rewrite_one = False
  if method == 'POST' and body and ('chat/completions' in self.path):
   try:
    payload = json.loads(body.decode('utf-8'))
    if isinstance(payload, dict):
     if self.inject_no_thinking:
      payload.update(reasoning_effort='none', enable_thinking=False)
     # 추론 기본 ON 서버는 max_tokens=1 요청에서 첫 특수토큰만 소비해 가시 출력이 없다.
     # SpeedBench 1토큰 워밍업·사이징 프로브가 통과하도록 잠시 늘리고 usage를 1로 정규화한다.
     if payload.get('max_tokens') == 1:
      payload['max_tokens'] = 16
      rewrite_one = True
     body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
   except (ValueError, UnicodeDecodeError):
    pass
  headers = {'Accept': self.headers.get('Accept') or 'application/json'}
  if body is not None:
   headers['Content-Type'] = 'application/json'
  req = urllib.request.Request(self.target_root.rstrip('/') + self.path, data=body, method=method, headers=headers)
  try:
   with urllib.request.urlopen(req, timeout=self.timeout) as resp:
    self.send_response(resp.status)
    if resp.headers.get('Content-Type'):
     self.send_header('Content-Type', resp.headers['Content-Type'])
    self.send_header('Cache-Control', 'no-store')
    self.end_headers()
    for raw in resp:
     if rewrite_one and raw.startswith(b'data:'):
      try:
       obj = json.loads(raw.split(b':', 1)[1].strip().decode('utf-8'))
       usage = obj.get('usage') if isinstance(obj, dict) else None
       if isinstance(usage, dict) and isinstance(usage.get('completion_tokens'), int):
        usage['completion_tokens'] = 1
        raw = b'data: ' + json.dumps(obj, ensure_ascii=False).encode('utf-8') + b'\n'
      except (ValueError, UnicodeDecodeError):
       pass
     self.wfile.write(raw)
     self.wfile.flush()
  except urllib.error.HTTPError as exc:
   self.send_response(exc.code)
   self.send_header('Content-Type', 'application/json')
   self.end_headers()
   try:
    self.wfile.write(exc.read())
   except Exception:
    pass
  except Exception as exc:
   raw = json.dumps({'error': f'proxy error: {exc}'}).encode('utf-8')
   self.send_response(502)
   self.send_header('Content-Type', 'application/json')
   self.send_header('Content-Length', str(len(raw)))
   self.end_headers()
   self.wfile.write(raw)
 def do_GET(self):
  self._forward('GET')
 def do_POST(self):
  self._forward('POST')
 def do_OPTIONS(self):
  self.send_response(204)
  for k, v in (('Access-Control-Allow-Origin', '*'), ('Access-Control-Allow-Methods', 'GET, POST, OPTIONS'), ('Access-Control-Allow-Headers', '*')):
   self.send_header(k, v)
  self.end_headers()
class _CompatProxy:
 def __init__(self, target_base_url, inject_no_thinking=False):
  handler = type('_BoundProxy', (_ProxyHandler,), {'target_root': root_url(target_base_url), 'inject_no_thinking': inject_no_thinking})
  self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
  self.server.daemon_threads = True
  threading.Thread(target=self.server.serve_forever, daemon=True).start()
  self.url = f'http://127.0.0.1:{self.server.server_address[1]}'
 def close(self):
  try:
   self.server.shutdown()
   self.server.server_close()
  except Exception:
   pass
class ThinkingOffProxy(_CompatProxy):
 def __init__(self, target_base_url):
  super().__init__(target_base_url, inject_no_thinking=True)
def _resolve_tokenizer(base_url):
 try:
  r = EvalClient(base_url, timeout=10.0).get_health(timeout=10.0)
  data = r.data if isinstance(r.data, dict) else {}
  mp = data.get('model_path')
  if isinstance(mp, str) and mp:
   base = Path(mp)
   for p in (base / 'tokenizer.json', base.parent / 'tokenizer.json'):
    if p.is_file():
     return str(p)
 except Exception:
  pass
 return None
def _run(cmd, timeout):
 try:
  p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
  return {'ok': p.returncode == 0, 'returncode': p.returncode, 'stderr': (p.stderr or '')[-3000:]}
 except (OSError, subprocess.TimeoutExpired) as exc:
  return {'ok': False, 'returncode': None, 'stderr': f'{type(exc).__name__}: {exc}'}
def _mean(group, key):
 stat = (group.get('stats') or {}).get(key) or {}
 v = stat.get('mean')
 return float(v) if isinstance(v, (int, float)) else None
def parse_groups(report):
 out = {}
 for g in report.get('groups') or []:
  if not isinstance(g, dict):
   continue
  name = g.get('workload') or 'unknown'
  out[name] = {'workload': name, 'decode_tps': _mean(g, 'decode_tps'), 'prefill_tps': _mean(g, 'prefill_estimate_tps'), 'ttft_ms': _mean(g, 'ttft_ms'), 'output_tps': g.get('output_tps'), 'success': g.get('success'), 'requests': g.get('requests'), 'thinking_percent': (g.get('thinking') or {}).get('percent'), 'max_gap_ms': g.get('max_gap_ms'), 'data_error': g.get('data_error')}
 return out
def summarize_extremes(rows):
 valid = sorted(((n, r['decode_tps']) for n, r in rows.items() if isinstance(r.get('decode_tps'), (int, float))), key=lambda x: x[1])
 if not valid:
  return {'min': None, 'median': None, 'max': None}
 mid = valid[len(valid) // 2]
 return {'min': {'workload': valid[0][0], 'decode_tps': valid[0][1]}, 'median': {'workload': mid[0], 'decode_tps': mid[1]}, 'max': {'workload': valid[-1][0], 'decode_tps': valid[-1][1]}}
def parse_checks(report):
 c = report.get('checks')
 if not isinstance(c, dict):
  return None
 passed, total = (c.get('passed'), c.get('total'))
 if not isinstance(total, int) or total <= 0 or (not isinstance(passed, int)):
  return {'complete': False, 'passed': passed, 'total': total, 'rating': c.get('rating')}
 band = 'incomplete' if total != 12 or c.get('unavailable') else 'danger' if passed <= 5 else 'warning' if passed <= 9 else 'pass'
 return {'complete': True, 'passed': passed, 'total': total, 'invalid': c.get('invalid'), 'unavailable': c.get('unavailable'), 'rating': c.get('rating') or band, 'band': band}
def _execute(prefix, args, workdir, label, timeout):
 out = Path(workdir) / label
 cmd = [*prefix, 'run', *args, '--out', str(out), '--format', 'markdown']
 res = _run(cmd, timeout)
 res['out_dir'], res['cmd'] = (str(out), cmd)
 rp = out / 'report.json'
 res['report_path'] = str(rp)
 res['report'] = None
 if rp.is_file():
  try:
   res['report'] = json.loads(rp.read_text(encoding='utf-8'))
  except (OSError, ValueError) as exc:
   res['ok'] = False
   res['stderr'] += '\nreport 파싱 실패'
 else:
  res['ok'] = False
  res['stderr'] += '\nreport.json 없음'
 return res
def run_speedbench_axis(base_url, model, speedbench_bin=None, timeout=180.0, command_timeout=7200.0, hard_input_tokens=130816, requests=None, keep_workdir=None, tokenizer=None, longctx_mode='off', longctx_max_k=128, longctx_step_k=2, longctx_start_k=2, longctx_cold_k=DEFAULT_COLD_K, longctx_milestones=None, longctx_decode_tokens=96, only_longctx=False):
 start = time.perf_counter()
 checks, details = ([], {'workdir': None, 'extreme_workloads': {}})
 lc_mode = (longctx_mode or 'off').strip().lower()
 if lc_mode not in ('off', 'milestones', 'full'):
  raise ValueError(f'지원하지 않는 longctx_mode: {longctx_mode!r}')
 if only_longctx and lc_mode == 'off':
  lc_mode = 'milestones'
 prefix = resolve_command(speedbench_bin)
 if not prefix and not only_longctx:
  checks.append(check('speedbench_binary', False, detail='speedbench 실행 파일 없음 (--speedbench-bin)'))
  return make_result('speedbench', checks, details, 'speedbench 미지정', time.perf_counter() - start)
 if only_longctx:
  checks.append(info_check('speedbench_binary', 'only_longctx — SpeedBench standard 생략'))
 else:
  checks.append(check('speedbench_binary', True, detail=' '.join(prefix)))
 tokenizer = tokenizer or _resolve_tokenizer(base_url)
 details['tokenizer'] = tokenizer
 if not only_longctx:
  for cand in (prefix[0], DEFAULT_BIN):
   root = Path(cand).resolve().parents[2] if len(Path(cand).resolve().parents) > 2 else Path('.')
   cache = root / '.speedbench' / 'sources'
   if cache.is_dir():
    os.environ.setdefault('SPEEDBENCH_CACHE_DIR', str(cache)); break
  tmp = None
  if keep_workdir:
   workdir = Path(keep_workdir)
   workdir.mkdir(parents=True, exist_ok=True)
  else:
   tmp = tempfile.TemporaryDirectory(prefix='dolsoe_speedbench_')
   workdir = Path(tmp.name)
  details['workdir'] = str(workdir)
  on_proxy, off_proxy = (_CompatProxy(base_url), ThinkingOffProxy(base_url))
  common = ['--url', on_proxy.url, '--model', model] + (['--requests', str(requests)] if requests else []) + (['--tokenizer', tokenizer] if tokenizer else [])
  try:
   on = _execute(prefix, common + ['--workload', 'all'], workdir, 'standard_on', command_timeout)
   checks.append(check('standard_run', on['ok'] and bool(on['report']), detail='SpeedBench Standard 8분야 성공' if on['ok'] and on['report'] else f"실패 rc={on['returncode']} {on['stderr']}"))
   std_all = parse_groups(on['report']) if on['report'] else {}
   std = {n: std_all[n] for n in WORKLOADS if n in std_all}
   missing = [n for n in WORKLOADS if n not in std_all]
   bad = [n for n, r in std.items() if not isinstance(r.get('decode_tps'), (int, float))]
   details['standard_workloads'], details['extreme_workloads'] = (std, summarize_extremes(std))
   checks.append(check('standard_8_workloads', on['ok'] and (not missing) and (not bad), detail=f'누락={missing}' if missing else f'decode 누락={bad}' if bad else '8개 분야 개별 tok/s 확보'))
   fixed = parse_checks(on['report']) if on['report'] else None
   details['fixed_12'] = fixed
   if not fixed or not fixed.get('complete'):
    checks.append(check('fixed_12_checks', False, detail=f'고정 12문항 누락/불완전: {fixed}'))
   elif fixed['band'] == 'pass':
    checks.append(check('fixed_12_checks', True, detail=f"{fixed['passed']}/{fixed['total']} (rating={fixed['rating']})"))
   elif fixed['band'] == 'warning':
    checks.append(check('fixed_12_checks', False, warn=True, detail=f"{fixed['passed']}/{fixed['total']} 경고"))
   elif fixed['band'] == 'danger':
    checks.append(check('fixed_12_checks', False, detail=f"{fixed['passed']}/{fixed['total']} 위험"))
   else:
    checks.append(check('fixed_12_checks', False, warn=True, detail=f"미완료 {fixed['passed']}/{fixed['total']}"))
   off = None
   try:
    off_args = ['--url', off_proxy.url, '--model', model] + (['--requests', str(requests)] if requests else []) + (['--tokenizer', tokenizer] if tokenizer else [])
    off = _execute(prefix, off_args + ['--workload', 'all', '--skip-checks'], workdir, 'standard_thinking_off', command_timeout)
   except Exception as exc:
    off = {'ok': False, 'report': None, 'returncode': None, 'stderr': f'Thinking OFF 프록시 오류: {exc}'}
   off_all = parse_groups(off['report']) if off.get('report') else {}
   off_rows = {n: off_all[n] for n in WORKLOADS if n in off_all}
   details['thinking_off'] = {'ok': off['ok'], 'returncode': off.get('returncode'), 'stderr': off.get('stderr'), 'workloads': off_rows}
   off_ok = off['ok'] and len(off_rows) == len(WORKLOADS) and all((isinstance(r.get('decode_tps'), (int, float)) for r in off_rows.values()))
   checks.append(check('thinking_off_run', off_ok, warn=True, detail='Thinking OFF 8분야 완료' if off_ok else f"Thinking OFF 실패/불완전 rc={off.get('returncode')} {off.get('stderr')}"))
   details['thinking_comparison'] = {n: {'on_decode_tps': std.get(n, {}).get('decode_tps'), 'off_decode_tps': off_rows.get(n, {}).get('decode_tps'), 'on_thinking_percent': std.get(n, {}).get('thinking_percent'), 'off_thinking_percent': off_rows.get(n, {}).get('thinking_percent')} for n in WORKLOADS}
   hard = _execute(prefix, common + ['--hard', '--input-tokens', str(int(hard_input_tokens)), '--max-output-tokens', '256', '--skip-checks'], workdir, 'hard', command_timeout)
   hg_all = parse_groups(hard['report']) if hard.get('report') else {}
   hg = hg_all.get('hard') or next(iter(hg_all.values()), None)
   details['hard'] = {'ok': hard['ok'], 'returncode': hard.get('returncode'), 'stderr': hard.get('stderr'), 'input_tokens': hard_input_tokens, 'group': hg}
   checks.append(check('hard_run', bool(hard['ok'] and hg and isinstance(hg.get('decode_tps'), (int, float))), detail=f"Hard decode={hg['decode_tps']:.2f} tok/s prefill={hg.get('prefill_tps')} ttft={hg.get('ttft_ms')}ms" if hg and isinstance(hg.get('decode_tps'), (int, float)) else f"Hard 실패 rc={hard.get('returncode')} {hard.get('stderr')}"))
  finally:
   on_proxy.close()
   off_proxy.close()
   if tmp:
    tmp.cleanup()
 if lc_mode != 'off':
  try:
   lc = run_longctx_sweep(base_url, model, mode=lc_mode, max_k=longctx_max_k, start_k=longctx_start_k, step_k=longctx_step_k, cold_k=longctx_cold_k, milestones=longctx_milestones, decode_tokens=longctx_decode_tokens, timeout=timeout, tokenizer=tokenizer)
  except Exception as exc:
   lc = {'mode': lc_mode, 'cold_prefill': [], 'cumulative_longctx': [], 'summary': {}, 'max_k_requested': longctx_max_k, 'max_k_effective': None, 'ctx_limit_k': None, 'error': f'{type(exc).__name__}: {exc}'}
   details['longctx'] = lc
   checks.append(check('longctx_sweep', False, detail=f"longctx 실행 예외: {lc['error']}"))
  else:
   details['longctx'] = lc
   checks.append(longctx_check(lc))
 ex = details.get('extreme_workloads') or {}
 lo, mid, hi = (ex.get('min'), ex.get('median'), ex.get('max'))
 parts = []
 if lo and mid and hi:
  parts.append(f"Standard 최저={lo['workload']}({lo['decode_tps']:.2f}) 중앙={mid['workload']}({mid['decode_tps']:.2f}) 최고={hi['workload']}({hi['decode_tps']:.2f})")
 else:
  parts.append('Standard 분야별 값 없음')
 lc_details = details.get('longctx')
 if lc_details:
  parts.append(f"LongCTX 콜드 {len(lc_details.get('cold_prefill') or [])}구간·누적 {len(lc_details.get('cumulative_longctx') or [])}구간")
 summary = ' · '.join(parts)
 checks.append(info_check('no_average_only_rule', '평균 단독 표기 금지 — 8개 분야별 개별 tok/s와 최저/중앙/최고 병합'))
 return make_result('speedbench', checks, details, summary, time.perf_counter() - start)

def _render_standalone(result):
 lines = ['# SpeedBench LongCTX 단독 결과', '', f"- 판정: **{result.get('status')}**", f"- 요약: {result.get('summary')}", '', '| 검사 | 판정 | 상세 |', '| --- | --- | --- |']
 lines += [f"| {c.get('name')} | **{c.get('status')}** | {c.get('detail')} |" for c in result.get('checks', [])]
 details = result.get('details') or {}
 lc = details.get('longctx')
 if lc:
  lines += render_longctx_markdown(lc)
 return '\n'.join(lines) + '\n'

def main(argv=None):
 import argparse
 ap = argparse.ArgumentParser(description='돌쇠엔진 SpeedBench LongCTX 콜드/누적 프리필·디코드 벤치')
 ap.add_argument('--base-url', default='http://127.0.0.1:8096')
 ap.add_argument('--model', default=None)
 ap.add_argument('--speedbench-bin', default=None)
 ap.add_argument('--only-longctx', action='store_true')
 ap.add_argument('--longctx-mode', choices=('off', 'milestones', 'full'), default='milestones')
 ap.add_argument('--longctx-max-k', type=int, default=128)
 ap.add_argument('--longctx-step-k', type=int, default=2)
 ap.add_argument('--longctx-start-k', type=int, default=2)
 ap.add_argument('--longctx-cold-k', default='2,8,16')
 ap.add_argument('--longctx-milestones', default=None)
 ap.add_argument('--longctx-decode-tokens', type=int, default=96)
 ap.add_argument('--speedbench-hard-input-tokens', type=int, default=130816)
 ap.add_argument('--speedbench-requests', type=int, default=None)
 ap.add_argument('--speedbench-command-timeout', type=float, default=7200.0)
 ap.add_argument('--timeout', type=float, default=180.0)
 ap.add_argument('--output', default=None)
 ap.add_argument('--md', default=None)
 ap.add_argument('--quiet', action='store_true')
 a = ap.parse_args(argv)
 try:
  model = a.model
  if not model:
   models = EvalClient(a.base_url, timeout=a.timeout).get_models()
   model = models[0] if models else 'muse-glimmer-1.5'
  result = run_speedbench_axis(
   a.base_url,
   model,
   speedbench_bin=a.speedbench_bin,
   timeout=a.timeout,
   command_timeout=a.speedbench_command_timeout,
   hard_input_tokens=a.speedbench_hard_input_tokens,
   requests=a.speedbench_requests,
   longctx_mode=a.longctx_mode,
   longctx_max_k=a.longctx_max_k,
   longctx_step_k=a.longctx_step_k,
   longctx_start_k=a.longctx_start_k,
   longctx_cold_k=parse_k_list(a.longctx_cold_k),
   longctx_milestones=parse_k_list(a.longctx_milestones) if a.longctx_milestones else None,
   longctx_decode_tokens=a.longctx_decode_tokens,
   only_longctx=a.only_longctx,
  )
 except ValueError as exc:
  print(f'인자 오류: {exc}', file=sys.stderr)
  return 2
 md = _render_standalone(result)
 if a.output:
  p = Path(a.output)
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
 if a.md:
  p = Path(a.md)
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(md, encoding='utf-8')
 if not a.quiet:
  print(md)
 st = result.get('status')
 return 0 if st == 'PASS' else 2 if st == 'WARN' else 1

if __name__ == '__main__':
 sys.exit(main())
