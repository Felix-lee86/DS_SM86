import json
import time
from common import check, make_result
from http_client import EvalClient
def _tool(name, desc, props):
 return {'type': 'function', 'function': {'name': name, 'description': desc, 'parameters': {'type': 'object', 'properties': {k: {'type': 'string', 'description': k + ' 값'} for k in props}, 'required': [props[0]]}}}
TOOLS = [_tool(n, d, ks) for n, d, ks in [('read_file', '파일 내용을 읽는다', ['path']), ('list_dir', '디렉터리 항목을 나열한다', ['path']), ('search', '프로젝트 전체에서 문자열을 검색한다', ['query']), ('write_file', '파일을 쓴다', ['path', 'content']), ('bash', '셸 명령을 실행한다', ['command', 'timeout']), ('glob', '글롭 패턴으로 파일을 찾는다', ['pattern', 'path']), ('grep', '정규식으로 파일 내용을 검색한다', ['pattern', 'path', 'include']), ('edit', '파일의 문자열을 치환한다', ['path', 'old', 'new']), ('run_tests', '테스트를 실행한다', ['target']), ('git_diff', '변경 사항을 보여준다', ['path'])]]
TOOL_NAMES = {tool['function']['name'] for tool in TOOLS}
FS = {'docs/notes.txt': '배포 담당자는 김하늘이다.', 'config.toml': 'name = "orbit"\nport = 8080\nworkers = 4\n', 'src/main.rs': 'mod store;\nfn main() { println!("orbit start"); }\n', 'src/store.rs': 'pub const CACHE_LIMIT: usize = 4096;\npub fn get() {}\n'}
SCENARIOS = [{'id': 'read_notes', 'prompt': 'docs/notes.txt 파일을 읽고 배포 담당자 이름을 알려줘.', 'required_tool': 'read_file', 'required_arg': 'notes.txt', 'keyword': '김하늘'}, {'id': 'search_cache_limit', 'prompt': '프로젝트에서 CACHE_LIMIT 상수가 정의된 파일을 검색해서 값과 함께 알려줘.', 'required_tool': 'search', 'required_arg': 'CACHE_LIMIT', 'keyword': '4096'}]
SAMPLINGS = [{'label': 'T0.7', 'temperature': 0.7}, {'label': 'T1.0_top_p0.95', 'temperature': 1.0, 'top_p': 0.95}]
SYSTEM = '너는 코드베이스를 다루는 에이전트다. 사실 확인은 반드시 도구를 호출해 수행하고, 도구 결과를 근거로 최종 답을 한국어로 간결히 말한다.'
def run_simulated_tool(name, args):
 if name == 'read_file':
  path = str(args.get('path', '')).lstrip('./')
  return FS.get(path, '오류: 파일 없음')
 if name == 'list_dir':
  path = str(args.get('path', '.')).strip('/') or '.'
  if path == '.':
   return 'config.toml\nCargo.toml\nREADME.md\nsrc/\ndocs/'
  if path == 'src':
   return 'main.rs\nstore.rs'
  if path == 'docs':
   return 'notes.txt'
  return '오류: 디렉터리 없음'
 if name == 'search':
  query = str(args.get('query', ''))
  hits = [f'{path}:{i + 1}: {line}' for path, text in FS.items() for i, line in enumerate(text.splitlines()) if query and query in line]
  return '\n'.join(hits) or '결과 없음'
 if name == 'write_file':
  return 'ok'
 return f'도구 {name} 실행 완료'
def _defect_counts():
 return {'premature_stop': 0, 'bad_json_arguments': 0, 'hallucinated_tool': 0, 'reflection_fail': 0, 'turn_error': 0}
def run_tool_scenario(client, model, scenario, sampling, timeout, max_tokens, reasoning_effort):
 msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': scenario['prompt']}]
 pending = {scenario['required_tool']: scenario['required_arg']}
 defects = _defect_counts()
 trace = []
 final = ''
 verdict = 'fail:max_turns'
 for turn in range(3):
  params = {'tools': TOOLS, 'tool_choice': 'auto', 'temperature': sampling['temperature'], 'max_tokens': max_tokens}
  if 'top_p' in sampling:
   params['top_p'] = sampling['top_p']
  if reasoning_effort:
   params['reasoning_effort'] = reasoning_effort
  resp = client.chat(msgs, model, timeout=timeout, **params)
  if not resp['ok']:
   defects['turn_error'] += 1
   verdict = f"fail:http_{resp.get('status')}_{resp.get('error')}"
   trace.append({'turn': turn, 'error': resp.get('error'), 'status': resp.get('status')})
   break
  calls = resp.get('tool_calls') or []
  content = resp.get('content') or ''
  trace.append({'turn': turn, 'finish_reason': resp.get('finish_reason'), 'content': content[:200], 'calls': [{'name': c['function']['name'], 'arguments': c['function']['arguments']} for c in calls]})
  if not calls:
   if pending:
    defects['premature_stop'] += 1
    verdict = 'fail:premature_stop'
   else:
    final = content
    if scenario['keyword'] in content:
     verdict = 'pass'
    else:
     defects['reflection_fail'] += 1
     verdict = 'fail:reflection_fail'
   break
  assistant_calls = []
  tool_messages = []
  for index, call in enumerate(calls):
   function = call.get('function') if isinstance(call.get('function'), dict) else {}
   name = function.get('name') or ''
   args_str = function.get('arguments') or ''
   call_id = call.get('id') or f'call_{turn}_{index}'
   valid_name = name in TOOL_NAMES
   if not valid_name:
    defects['hallucinated_tool'] += 1
   args = {}
   parse_ok = False
   try:
    parsed = json.loads(args_str or '{}')
    if isinstance(parsed, dict):
     args = parsed
     parse_ok = True
    else:
     defects['bad_json_arguments'] += 1
   except (ValueError, TypeError):
    defects['bad_json_arguments'] += 1
   if parse_ok and valid_name and (name in pending):
    arg_text = json.dumps(args, ensure_ascii=False)
    if pending[name] in arg_text:
     pending.pop(name)
   result = run_simulated_tool(name, args) if valid_name else '오류: 알 수 없는 도구'
   assistant_calls.append({'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': args_str}})
   tool_messages.append({'role': 'tool', 'tool_call_id': call_id, 'content': result})
  msgs.append({'role': 'assistant', 'content': resp.get('content') if resp.get('content') else None, 'tool_calls': assistant_calls})
  msgs.extend(tool_messages)
  if turn == 2 and pending:
   defects['turn_error'] += 1
   verdict = 'fail:max_turns'
 return {'scenario': scenario['id'], 'sampling': sampling, 'verdict': verdict, 'final': final[:200], 'trace': trace, 'defects': defects}
def run_tools_axis(base_url, model, timeout=180.0, max_tokens=512, reasoning_effort='low'):
 start = time.perf_counter()
 client = EvalClient(base_url, timeout=timeout)
 checks = []
 details = {}
 options = client.options('/v1/chat/completions')
 headers = options.headers
 acao = headers.get('access-control-allow-origin')
 acam = headers.get('access-control-allow-methods')
 acah = headers.get('access-control-allow-headers')
 options_info = {'status': options.status, 'error': options.error, 'access-control-allow-origin': acao, 'access-control-allow-methods': acam, 'access-control-allow-headers': acah}
 details['options'] = options_info
 checks.append(check('options_204', options.status == 204, detail=f'OPTIONS /v1/chat/completions status={options.status}'))
 checks.append(check('cors_headers', bool(acao), detail=f'Access-Control-Allow-Origin={acao!r}'))
 if not acam or not acah:
  checks.append(check('cors_methods_headers', False, warn=True, detail=f'Allow-Methods={acam!r} Allow-Headers={acah!r}'))
 else:
  checks.append(check('cors_methods_headers', True, detail='Allow-Methods/Headers 존재'))
 sse = client.chat([{'role': 'user', 'content': '1부터 5까지 숫자를 쉼표로 구분해 한 줄로 쓰세요.'}], model, stream=True, temperature=0.0, max_tokens=64, timeout=timeout, reasoning_effort='none')
 details['sse'] = {'ok': sse['ok'], 'status': sse.get('status'), 'error': sse.get('error'), 'has_event_lines': sse.get('has_event_lines'), 'done_seen': sse.get('done_seen'), 'finish_reason': sse.get('finish_reason'), 'event_count': sse.get('event_count')}
 sse_ok = bool(sse['ok'] and (not sse.get('has_event_lines')) and sse.get('done_seen'))
 checks.append(check('sse_standard', sse_ok, detail=f"event_lines={sse.get('has_event_lines')} done={sse.get('done_seen')} finish={sse.get('finish_reason')} status={sse.get('status')} error={sse.get('error')}"))
 stop_resp = client.chat([{'role': 'user', 'content': '1, 2, 3, 4, 5를 순서대로 적어줘'}], model, temperature=0.0, max_tokens=64, stop=['3'], timeout=timeout, reasoning_effort='none')
 stop_content = stop_resp.get('content') or ''
 stop_ok = stop_resp['ok'] and '3' not in stop_content and (stop_resp.get('finish_reason') == 'stop')
 details['stop'] = {'ok': stop_resp['ok'], 'status': stop_resp.get('status'), 'finish_reason': stop_resp.get('finish_reason'), 'content': stop_content[:120]}
 checks.append(check('stop_array', stop_ok, detail=f"stop=['3'] 응답에 3 미포함={'3' not in stop_content} finish_reason={stop_resp.get('finish_reason')}"))
 finish_resp = client.chat([{'role': 'user', 'content': '한국어로 짧게 인사해줘.'}], model, temperature=0.0, max_tokens=32, timeout=timeout, reasoning_effort='none')
 finish = finish_resp.get('finish_reason')
 checks.append(check('finish_reason', finish_resp['ok'] and finish in {'stop', 'length', 'tool_calls', 'content_filter'}, detail=f"finish_reason={finish!r} status={finish_resp.get('status')}"))
 dev_resp = client.chat([{'role': 'developer', 'content': '간결하게 한국어로 답하라.'}, {'role': 'user', 'content': '안녕이라고 말해줘.'}], model, temperature=0.0, max_tokens=32, timeout=timeout, reasoning_effort='none')
 dev_ok = dev_resp['ok'] and bool(dev_resp.get('content')) and (dev_resp.get('finish_reason') == 'stop')
 details['developer_role'] = {'ok': dev_resp['ok'], 'status': dev_resp.get('status'), 'finish_reason': dev_resp.get('finish_reason'), 'content': (dev_resp.get('content') or '')[:100]}
 checks.append(check('developer_role', dev_ok, detail=f"status={dev_resp.get('status')} finish={dev_resp.get('finish_reason')}"))
 tool_role_msgs = [{'role': 'user', 'content': '서울 오늘 날씨 알려줘'}, {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city":"서울"}'}}]}, {'role': 'tool', 'tool_call_id': 'call_1', 'content': '서울 맑음 22도'}, {'role': 'user', 'content': '그래서 기온이 몇 도라고?'}]
 tool_role_resp = client.chat(tool_role_msgs, model, temperature=0.0, max_tokens=64, timeout=timeout, reasoning_effort='none')
 tool_role_ok = tool_role_resp['ok'] and bool(tool_role_resp.get('content')) and (tool_role_resp.get('finish_reason') == 'stop')
 details['tool_role'] = {'ok': tool_role_resp['ok'], 'status': tool_role_resp.get('status'), 'finish_reason': tool_role_resp.get('finish_reason'), 'content': (tool_role_resp.get('content') or '')[:100]}
 checks.append(check('tool_role', tool_role_ok, detail=f"status={tool_role_resp.get('status')} finish={tool_role_resp.get('finish_reason')}"))
 totals = _defect_counts()
 runs = []
 for sampling in SAMPLINGS:
  for scenario in SCENARIOS:
   run = run_tool_scenario(client, model, scenario, sampling, timeout, max_tokens, reasoning_effort)
   runs.append(run)
   for key in totals:
    totals[key] += run['defects'][key]
 passed_runs = sum((1 for run in runs if run['verdict'] == 'pass'))
 details['tool_runs'] = runs
 details['tool_defects'] = totals
 details['tool_passed'] = passed_runs
 details['tool_total'] = len(runs)
 defects_total = sum(totals.values())
 checks.append(check('tool_calling_sampling', passed_runs == len(runs) and defects_total == 0, detail=f"통과 {passed_runs}/{len(runs)} · premature_stop={totals['premature_stop']} bad_json={totals['bad_json_arguments']} hallucinated={totals['hallucinated_tool']} reflection_fail={totals['reflection_fail']} turn_error={totals['turn_error']}"))
 elapsed = time.perf_counter() - start
 summary = f"OPTIONS+CORS {('OK' if options.status == 204 and acao else 'FAIL')} SSE {('OK' if sse_ok else 'FAIL')} 도구 {passed_runs}/{len(runs)} 결함 {defects_total}건"
 return make_result('tools', checks, details, summary, elapsed)
