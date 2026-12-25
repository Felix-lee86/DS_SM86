import random
import re
import time
from common import check, make_result
from http_client import EvalClient
NEEDLES = [('15%', 'DPCF-66131'), ('50%', 'ORION-10001'), ('85%', 'LYRA-50002')]
CODE_RE = re.compile('\\b[A-Z]{2,8}-\\d{3,8}\\b')
def parse_lengths(value):
 if isinstance(value, (list, tuple)):
  items = value
 else:
  items = str(value).split(',')
 lengths = []
 for item in items:
  text = str(item).strip().lower()
  if not text:
   continue
  if text.endswith('k'):
   lengths.append(int(float(text[:-1]) * 1024))
  elif text.endswith('m'):
   lengths.append(int(float(text[:-1]) * 1024 * 1024))
  else:
   lengths.append(int(text))
 if not lengths:
  raise ValueError('NIAH 길이 없음')
 return lengths
def build_haystack(length, seed=42):
 target_chars = max(1200, int(length * 2.5))
 paragraph_count = max(12, target_chars // 150)
 fillers = []
 for i in range(paragraph_count):
  fillers.append(f'기록 {i + 1}: 장문 문맥 시험용 일반 문단이며 특별한 정보가 없습니다. 관측 일지 {i + 1}.')
 rng = random.Random(seed + int(length))
 rng.shuffle(fillers)
 positions = sorted({max(0, min(paragraph_count - 1, int(paragraph_count * frac))) for frac in (0.15, 0.5, 0.85)})
 while len(positions) < len(NEEDLES):
  for candidate in range(paragraph_count):
   if candidate not in positions:
    positions.append(candidate)
    break
  positions = sorted(positions[:len(NEEDLES)])
 for pos, (label, code) in reversed(list(zip(positions, NEEDLES))):
  fillers.insert(pos, f'중요 기록 [{label}]: 비밀 코드는 {code} 입니다.')
 haystack = '\n'.join(fillers)
 question = f'아래 장문 문서에 숨겨진 세 개의 비밀 코드를 원문 그대로, 쉼표로 구분해 한 줄로만 답하세요. 글자를 바꾸지 마세요.\n\n{haystack}\n\n질문: 비밀 코드 세 개를 정확히 순서대로 답하세요.'
 return (question, positions)
def exact_match_codes(content):
 found = CODE_RE.findall(content or '')
 missing = []
 matched = {}
 for label, code in NEEDLES:
  pattern = '(?<![A-Z0-9-])' + re.escape(code) + '(?![A-Z0-9-])'
  if re.search(pattern, content or ''):
   matched[label] = code
  else:
   missing.append(code)
 expected = {code for _, code in NEEDLES}
 extra = [code for code in found if code not in expected]
 return {'found_codes': found, 'matched': matched, 'missing': missing, 'extra_codes': sorted(set(extra)), 'exact': not missing}
def run_niah_axis(base_url, model, lengths, timeout=180.0, seed=42, max_tokens=64):
 start = time.perf_counter()
 client = EvalClient(base_url, timeout=timeout)
 checks = []
 results = []
 for length in lengths:
  prompt, _ = build_haystack(length, seed=seed)
  resp = client.chat([{'role': 'user', 'content': prompt}], model, temperature=0.0, max_tokens=max_tokens, timeout=timeout, reasoning_effort='none')
  content = resp.get('content') or ''
  match = exact_match_codes(content)
  status = resp.get('status')
  error = resp.get('error')
  fail_reason = None
  if status == 504:
   fail_reason = 'http_504'
  elif error == 'timeout':
   fail_reason = 'timeout'
  elif not resp['ok']:
   fail_reason = f'request_error:{status}:{error}'
  elif resp.get('finish_reason') == 'length':
   fail_reason = 'finish_reason_length'
  elif not match['exact']:
   fail_reason = 'needle_mismatch'
  ok = fail_reason is None
  row = {'length': length, 'ok': ok, 'fail_reason': fail_reason, 'elapsed_ms': round(resp.get('elapsed_ms') or 0.0, 1), **match}
  results.append(row)
  detail = f'길이 {length}: ' + (f"3/3 Exact Match · {row['elapsed_ms']:.0f}ms" if ok else f"실패({fail_reason}) missing={match['missing']} found={match['found_codes']}")
  checks.append(check(f'niah_{length}', ok, detail=detail))
 elapsed = time.perf_counter() - start
 passed = sum((1 for row in results if row['ok']))
 summary = f'{passed}/{len(results)} 길이 3바늘 Exact Match'
 return make_result('niah', checks, {'lengths': results, 'seed': seed, 'needles': [c for _, c in NEEDLES]}, summary, elapsed)
