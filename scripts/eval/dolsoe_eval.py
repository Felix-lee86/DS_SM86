import argparse, datetime, json, sys, time, traceback
from pathlib import Path
from axis_concurrency import run_concurrency_axis
from axis_health import run_health_axis
from axis_integrity import run_integrity_axis
from axis_niah import parse_lengths as parse_niah_lengths, run_niah_axis
from axis_quality import run_quality_axis
from axis_speedbench import WORKLOADS as SB_WORKLOADS, run_speedbench_axis
from axis_tokenizer import run_tokenizer_axis
from axis_tools import run_tools_axis
from common import check, make_result
from http_client import EvalClient
from longctx_sweep import DEFAULT_COLD_K, parse_k_list, render_longctx_markdown
AXES = ('health', 'integrity', 'quality', 'niah', 'tools', 'tokenizer', 'speedbench', 'concurrency')
def parse_axes(value):
 text = str(value if value is not None else 'all').strip()
 if text == 'all':
  return list(AXES)
 names = [p.strip() for p in text.split(',') if p.strip()]
 unknown = [n for n in names if n not in AXES]
 if unknown:
  raise ValueError(f"알 수 없는 축: {unknown} (가능: all, {', '.join(AXES)})")
 if not names:
  raise ValueError('평가할 축이 비어 있습니다')
 return names
def run_evaluation(base_url, model=None, axes='all', niah_lengths=(32768,), speedbench_bin=None, timeout=180.0, tokenizer_json=None, speedbench_hard_input_tokens=130816, speedbench_requests=None, speedbench_command_timeout=7200.0, reference_encoder=None, longctx_mode='milestones', longctx_max_k=128, longctx_step_k=2, longctx_start_k=2, longctx_cold_k=DEFAULT_COLD_K, longctx_milestones=None, longctx_decode_tokens=96):
 selected, lengths = (parse_axes(axes), parse_niah_lengths(niah_lengths))
 client = EvalClient(base_url, timeout=timeout)
 if not model:
  models = client.get_models()
  model = models[0] if models else 'muse-glimmer-1.5'
 results = {}
 for axis in selected:
  start = time.perf_counter()
  try:
   if axis == 'health':
    result = run_health_axis(base_url, model, timeout=timeout)
   elif axis == 'integrity':
    result = run_integrity_axis(base_url, model, timeout=timeout)
   elif axis == 'quality':
    result = run_quality_axis(base_url, model, timeout=timeout)
   elif axis == 'niah':
    result = run_niah_axis(base_url, model, lengths, timeout=timeout)
   elif axis == 'tools':
    result = run_tools_axis(base_url, model, timeout=timeout)
   elif axis == 'tokenizer':
    result = run_tokenizer_axis(base_url, model, timeout=timeout, tokenizer_json=tokenizer_json, reference_encoder=reference_encoder)
   elif axis == 'concurrency':
    result = run_concurrency_axis(base_url, model, timeout=timeout)
   else:
    result = run_speedbench_axis(base_url, model, speedbench_bin=speedbench_bin, timeout=timeout, command_timeout=speedbench_command_timeout, hard_input_tokens=speedbench_hard_input_tokens, requests=speedbench_requests, longctx_mode=longctx_mode, longctx_max_k=longctx_max_k, longctx_step_k=longctx_step_k, longctx_start_k=longctx_start_k, longctx_cold_k=longctx_cold_k, longctx_milestones=longctx_milestones, longctx_decode_tokens=longctx_decode_tokens)
  except Exception as exc:
   result = make_result(axis, [check('axis_exception', False, detail=f'{type(exc).__name__}: {exc}')], {'traceback': traceback.format_exc()[-2000:]}, f'축 실행 예외: {type(exc).__name__}: {exc}', time.perf_counter() - start)
  results[axis] = result
 counts = {'PASS': 0, 'WARN': 0, 'FAIL': 0}
 for r in results.values():
  counts[r['status']] = counts.get(r['status'], 0) + 1
 overall = 'FAIL' if counts.get('FAIL') else 'WARN' if counts.get('WARN') else 'PASS'
 return {'schema': 'dolsoe-eval-v1', 'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'base_url': base_url, 'model': model, 'axes_order': selected, 'summary': {'status': overall, 'counts': counts, 'axes': {a: r['status'] for a, r in results.items()}}, 'axes': results}
def _esc(v):
 return str(v if v is not None else '—').replace('\n', ' ').replace('|', '\\|')
def _table(headers, rows):
 out = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
 return out + ['| ' + ' | '.join((_esc(c) for c in row)) + ' |' for row in rows]
def _num(v, fmt='{:.2f}'):
 return fmt.format(v) if isinstance(v, (int, float)) else '—'
def _render_speedbench(d):
 lines = ['', '### SpeedBench Standard 8개 분야 (Thinking ON) — 분야별 개별 tok/s']
 rows = []
 for name in SB_WORKLOADS:
  r = d.get('standard_workloads', {}).get(name)
  rows.append([name, '누락', '—', '—', '—', '—'] if not r else [name, _num(r.get('decode_tps')), _num(r.get('prefill_tps')), _num(r.get('ttft_ms'), '{:.1f}'), _num(r.get('thinking_percent'), '{:.1f}%'), f"{r.get('success')}/{r.get('requests')}"])
 lines += _table(['분야', 'Decode tok/s', 'Prefill tok/s', 'TTFT ms', 'Thinking %', '성공/요청'], rows)
 ex = d.get('extreme_workloads', {})
 if ex.get('min') and ex.get('median') and ex.get('max'):
  lo, mid, hi = (ex['min'], ex['median'], ex['max'])
  lines.append(f"- **최저 분야:** {lo['workload']} (`{lo['decode_tps']:.2f} tok/s`) · **중앙 분야:** {mid['workload']} (`{mid['decode_tps']:.2f} tok/s`) · **최고 분야:** {hi['workload']} (`{hi['decode_tps']:.2f} tok/s`)")
 lines.append('- ※ 종합 평균 단독 표기 금지 — 분야별 개별 값·최저/중앙/최고 명시')
 lines += ['', '### Thinking ON / OFF 분야별 비교']
 comp = d.get('thinking_comparison', {})
 lines += _table(['분야', 'ON tok/s', 'OFF tok/s', 'ON Thinking %', 'OFF Thinking %'], [[n, _num(comp.get(n, {}).get('on_decode_tps')), _num(comp.get(n, {}).get('off_decode_tps')), _num(comp.get(n, {}).get('on_thinking_percent'), '{:.1f}%'), _num(comp.get(n, {}).get('off_thinking_percent'), '{:.1f}%')] for n in SB_WORKLOADS])
 lines += ['', '### Hard 장문']
 hard, g = (d.get('hard') or {}, (d.get('hard') or {}).get('group') or {})
 if g:
  lines.append(f"- 입력 목표 {hard.get('input_tokens')} tok · Decode `{g.get('decode_tps')}` tok/s · Prefill `{g.get('prefill_tps')}` tok/s · TTFT `{g.get('ttft_ms')}` ms · Thinking `{g.get('thinking_percent')}%` · 성공 {g.get('success')}/{g.get('requests')}")
 else:
  lines.append(f"- Hard 결과 없음: {hard.get('stderr') or hard.get('returncode')}")
 lines += ['', '### 고정 12문항 점수']
 fixed = d.get('fixed_12')
 lines.append(f"- **{fixed.get('passed')}/{fixed.get('total')}** · 구간 `{fixed.get('band')}` · rating `{fixed.get('rating')}` · invalid `{fixed.get('invalid')}` · unavailable `{fixed.get('unavailable')}`" if fixed else '- 고정 12문항 결과 누락')
 lc = d.get('longctx')
 if lc:
  lines += render_longctx_markdown(lc)
 return lines
def _render_concurrency(d):
 lines = ['', '### 동시성 평가 (DS_MAX_RUNNING ≥ 2)']
 if d.get('skipped'):
  lines.append(f"- **SKIP:** 단독 모드 `DS_MAX_RUNNING={d.get('max_running')}` — 동시성 평가는 `DS_MAX_RUNNING>=2` 기동 시 수행")
  return lines
 lines.append(f"- `max_running={d.get('max_running')}`")
 tp = d.get('throughput', {})
 lines += ['', '#### C별 동시 처리량 (총 tok/s + 슬롯별 개별 tok/s)', '']
 rows = []
 for key in sorted(tp, key=lambda k: int(k)):
  r = tp[key]
  slots = ', '.join(_num(v) for v in (r.get('per_slot_tps') or []))
  rows.append([f"C={r.get('concurrency')}", _num(r.get('total_tps')), f"[{slots}]", _num((r.get('wall_s') or 0) * 1000, '{:.0f}'), 'PASS' if r.get('ok') else 'FAIL'])
 lines += _table(['동시 C', '총 tok/s', '슬롯별 tok/s', 'wall ms', '판정'], rows)
 lines.append('- ※ 종합 평균 단독 표기 금지 — C별 총계와 슬롯별 개별 값을 함께 명시')
 iso = d.get('secret_isolation', {})
 lines += ['', '#### 문서형 고유 비밀키 동시 격리', f"- C={iso.get('concurrency')} · 자기 키 {iso.get('own_match')}/{iso.get('concurrency')} 일치 · 교차 누수 {iso.get('cross_leaks')}건"]
 sp = d.get('shared_prefix', {})
 lines += ['', '#### 공유 Prefix(동일 긴 시스템 + 서로 다른 질문)', '']
 rows = [[r.get('index', i), _num(r.get('ttft_ms'), '{:.1f}'), r.get('cached_tokens'), r.get('prompt_tokens'), 'PASS' if r.get('ok') else 'FAIL'] for i, r in enumerate(sp.get('rows', []))]
 lines += _table(['요청', 'TTFT ms', 'cached tok', 'prompt tok', '판정'], rows)
 lines.append(f"- **TTFT 단축:** {_num(sp.get('ttft_speedup'), '{:.2f}')}× · **VRAM 변화:** {_num(sp.get('vram_delta_mib'), '{:+.3f}')} MiB")
 sc = d.get('sampled_concurrent', {})
 lines += ['', '#### 샘플링 동시 완주 검증', f"- `T={sc.get('temperature')} top_p={sc.get('top_p')} C={sc.get('concurrency')}` 완주={'PASS' if sc.get('ok') else 'FAIL'} · wall {_num(sc.get('wall_ms'), '{:.1f}')} ms"]
 return lines

def _render_axis_extra(axis, d):
 lines = []
 if axis == 'quality':
  t = d.get('language_totals', {})
  lines += ['', '### 언어 품질 정량 지표', f"- 한자 {t.get('hanja_chars', 0)}자 ({100 * t.get('hanja_rate', 0):.2f}%) · 일본어 가나 {t.get('japanese_kana_chars', 0)}자 ({100 * t.get('japanese_kana_rate', 0):.2f}%) · 깨진 UTF-8 {t.get('replacement_chars', 0)}개 · 영단어 혼입률 {100 * t.get('english_mix_rate', 0):.2f}%", f"- 8-gram 반복 {len(d.get('repeat_hits', []))}건 · finish_reason=length {len(d.get('length_hits', []))}건 · JSON 스키마 {d.get('json_passed')}/{d.get('json_total')}"]
 elif axis == 'niah':
  lines += ['', '### 장문 다중 바늘 NIAH'] + _table(['길이', '판정', '실패 사유', '일치', '누락', '오답/근사', '소요'], [[r.get('length'), 'PASS' if r.get('ok') else 'FAIL', r.get('fail_reason') or '-', ', '.join(r.get('matched', {}).values()) or '-', ', '.join(r.get('missing', [])) or '-', ', '.join(r.get('extra_codes', [])) or '-', f"{r.get('elapsed_ms', 0):.0f}ms"] for r in d.get('lengths', [])])
 elif axis == 'tools':
  dn = d.get('tool_defects', {})
  lines += ['', '### 툴콜링 자동 카운트', f"- 조기종료 {dn.get('premature_stop', 0)} · JSON 인자 오류 {dn.get('bad_json_arguments', 0)} · 도구명 환각 {dn.get('hallucinated_tool', 0)} · 반영 실패 {dn.get('reflection_fail', 0)} · 턴 오류 {dn.get('turn_error', 0)} · 통과 {d.get('tool_passed')}/{d.get('tool_total')}"]
  lines += _table(['시나리오', '샘플링', '판정', '조기종료', 'JSON오류', '환각', '반영실패'], [[r.get('scenario'), r.get('sampling', {}).get('label'), r.get('verdict'), r.get('defects', {}).get('premature_stop', 0), r.get('defects', {}).get('bad_json_arguments', 0), r.get('defects', {}).get('hallucinated_tool', 0), r.get('defects', {}).get('reflection_fail', 0)] for r in d.get('tool_runs', [])])
 elif axis == 'tokenizer':
  lines += ['', '### 토크나이저 prompt_tokens'] + _table(['프롬프트', '서버', 'HF', '기대값', '차이', '판정'], [[r.get('id'), r.get('server_prompt_tokens'), r.get('hf_tokens'), r.get('expected_with_template_offset'), r.get('delta'), 'PASS' if r.get('match') is True else 'SKIP' if r.get('match') is None else 'FAIL'] for r in d.get('prompts', [])])
 elif axis == 'integrity':
  if d.get('determinism'):
   lines.append('- 결정론 응답: ' + _esc(str(d['determinism'].get('first'))[:160]))
  if d.get('state_isolation'):
   lines.append(f"- 상태 격리: secret={d['state_isolation'].get('secret')} leaked={d['state_isolation'].get('leaked')}")
  if d.get('mismatches'):
   lines.append(f"- 덤프 불일치 {len(d['mismatches'])}건: " + _esc(str(d['mismatches'][:2])[:400]))
 elif axis == 'speedbench':
  lines += _render_speedbench(d)
 elif axis == 'concurrency':
  lines += _render_concurrency(d)
 return lines
def render_markdown(report):
 s = report.get('summary', {})
 c = s.get('counts', {})
 lines = ['# 돌쇠엔진 종합 평가 성적표', '', f"- 생성 시각: {report.get('created_at')}", f"- 대상: `{report.get('base_url')}`", f"- 모델: `{report.get('model')}`", f"- **종합 판정: {s.get('status')}** (PASS {c.get('PASS', 0)} / WARN {c.get('WARN', 0)} / FAIL {c.get('FAIL', 0)})", '', '## 축별 요약', '']
 lines += _table(['축', '판정', '요약'], [[a, report['axes'].get(a, {}).get('status'), report['axes'].get(a, {}).get('summary')] for a in report.get('axes_order', [])])
 for axis in report.get('axes_order', []):
  r = report['axes'].get(axis, {})
  lines += ['', f"## {axis} — {r.get('status')}", '', _esc(r.get('summary')), '', '| 검사 | 판정 | 상세 |', '| --- | --- | --- |']
  lines += [f"| {_esc(x.get('name'))} | **{_esc(x.get('status'))}** | {_esc(x.get('detail'))} |" for x in r.get('checks', [])]
  lines += _render_axis_extra(axis, r.get('details', {}))
 return '\n'.join(lines) + '\n'
def main(argv=None):
 ap = argparse.ArgumentParser(description='돌쇠엔진 8대 축 종합 평가·버그 진단 스위트')
 ap.add_argument('--base-url', default='http://127.0.0.1:8096')
 ap.add_argument('--axes', default='all')
 ap.add_argument('--model', default=None)
 ap.add_argument('--niah-lengths', default='32768')
 ap.add_argument('--speedbench-bin', default=None)
 ap.add_argument('--speedbench-hard-input-tokens', type=int, default=130816)
 ap.add_argument('--speedbench-requests', type=int, default=None)
 ap.add_argument('--speedbench-command-timeout', type=float, default=7200.0)
 ap.add_argument('--tokenizer-json', default=None)
 ap.add_argument('--longctx-mode', choices=('off', 'milestones', 'full'), default='milestones')
 ap.add_argument('--longctx-max-k', type=int, default=128)
 ap.add_argument('--longctx-step-k', type=int, default=2)
 ap.add_argument('--longctx-start-k', type=int, default=2)
 ap.add_argument('--longctx-cold-k', default='2,8,16')
 ap.add_argument('--longctx-milestones', default=None)
 ap.add_argument('--longctx-decode-tokens', type=int, default=96)
 ap.add_argument('--timeout', type=float, default=180.0)
 ap.add_argument('--output', default=None)
 ap.add_argument('--md', default=None)
 ap.add_argument('--quiet', action='store_true')
 a = ap.parse_args(argv)
 try:
  cold_k = parse_k_list(a.longctx_cold_k)
  milestones = parse_k_list(a.longctx_milestones) if a.longctx_milestones else None
  report = run_evaluation(a.base_url, a.model, a.axes, a.niah_lengths, a.speedbench_bin, a.timeout, a.tokenizer_json, a.speedbench_hard_input_tokens, a.speedbench_requests, a.speedbench_command_timeout, longctx_mode=a.longctx_mode, longctx_max_k=a.longctx_max_k, longctx_step_k=a.longctx_step_k, longctx_start_k=a.longctx_start_k, longctx_cold_k=cold_k, longctx_milestones=milestones, longctx_decode_tokens=a.longctx_decode_tokens)
 except ValueError as exc:
  print(f'인자 오류: {exc}', file=sys.stderr)
  return 2
 md = render_markdown(report)
 if a.output:
  p = Path(a.output)
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
 if a.md:
  p = Path(a.md)
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(md, encoding='utf-8')
 if not a.quiet:
  print(md)
 st = report['summary']['status']
 return 0 if st == 'PASS' else 2 if st == 'WARN' else 1
if __name__ == '__main__':
 sys.exit(main())
