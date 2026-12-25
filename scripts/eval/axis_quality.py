import json
import re
import time
from common import check, info_check, make_result
from http_client import EvalClient
KOREAN_PROMPTS = [('ko1', '대한민국의 수도는?'), ('ko2', '물이 100도에서 끓는 이유를 쉬운 말로 설명하세요.'), ('ko3', '여덟 시간 잠이 중요한 이유는?'), ('ko4', '광합성이란 무엇인지 간단히 설명하세요.'), ('ko5', '조선 시대 훈민정음을 만든 사람은 누구인가요?'), ('ko6', '지구가 태양 주위를 도는 데 걸리는 시간은 얼마인가요?'), ('ko7', '건강한 식습관 조언 세 가지는?'), ('ko8', '바다와 강의 차이점을 설명하세요.'), ('ko9', '소수 의견을 존중할 이유는?'), ('ko10', '컴퓨터가 정보를 처리하는 기본 원리를 쉽게 설명하세요.')]
JSON_TASKS = [('json1', 'JSON만: {"name": 문자열, "age": 정수}', {'name': str, 'age': int}), ('json2', 'JSON만: {"items": 배열, "count": 정수}', {'items': list, 'count': int}), ('json3', 'JSON만: {"ok": 불리언, "reason": 문자열}', {'ok': bool, 'reason': str}), ('json4', 'JSON만: {"score": 정수, "grade": 문자열}', {'score': int, 'grade': str}), ('json5', 'JSON만: {"city": 문자열, "population": 정수}', {'city': str, 'population': int})]
HANJA_RE = re.compile('[\\u4e00-\\u9fff]')
KANA_RE = re.compile('[\\u3040-\\u30ff]')
ENGLISH_WORD_RE = re.compile('[A-Za-z]{2,}')
LEXICAL_RE = re.compile('[A-Za-z]{2,}|[가-힣]+')
def analyze_language(text):
 text = text or ''
 chars = len(text)
 hanja = len(HANJA_RE.findall(text))
 kana = len(KANA_RE.findall(text))
 replacement = text.count('�')
 english_words = ENGLISH_WORD_RE.findall(text)
 lexical = LEXICAL_RE.findall(text)
 english_mix_rate = len(english_words) / len(lexical) if lexical else 0.0
 return {'chars': chars, 'hanja_chars': hanja, 'hanja_rate': hanja / chars if chars else 0.0, 'japanese_kana_chars': kana, 'japanese_kana_rate': kana / chars if chars else 0.0, 'replacement_chars': replacement, 'english_words': len(english_words), 'english_mix_rate': english_mix_rate}
def _periodic_run(items, n, threshold):
 if len(items) < n * threshold:
  return 0, None
 positions = {}
 for i in range(len(items) - n + 1):
  gram = items[i:i + n] if isinstance(items, str) else tuple(items[i:i + n])
  positions.setdefault(gram, []).append(i)
 best_count, best_gram = 0, None
 for gram, pos in positions.items():
  if len(pos) < threshold:
   continue
  run, gap = 1, None
  for k in range(1, len(pos)):
   g = pos[k] - pos[k - 1]
   if g == gap:
    run += 1
   else:
    gap, run = g, 2
   if run < threshold:
    continue
   start = pos[k - run + 1]
   if gap < n:
    periodic = True
   else:
    a = items[start:start + gap]
    b = items[start + gap:start + 2 * gap]
    common = min(len(a), len(b))
    periodic = common >= n and a[:common] == b[:common]
   if periodic and run > best_count:
    best_count, best_gram = run, gram
 return best_count, best_gram
def detect_ngram_repeat(text, n=8, threshold=3):
 compact = re.sub('\\s+', '', text or '')
 best_char, char_gram = _periodic_run(compact, n, threshold)
 words = (text or '').split()
 best_word, word_gram = _periodic_run(words, n, threshold)
 repeated = best_char >= threshold or best_word >= threshold
 return {'repeated': repeated, 'max_char_8gram_count': best_char, 'max_char_8gram': char_gram if best_char >= threshold else '', 'max_word_8gram_count': best_word}
def _type_ok(value, expected):
 if expected is bool:
  return isinstance(value, bool)
 if expected is int:
  return isinstance(value, int) and (not isinstance(value, bool))
 return isinstance(value, expected)
def validate_json_schema(text, required):
 try:
  parsed = json.loads((text or '').strip())
 except (ValueError, TypeError) as exc:
  return (False, f'json.loads 실패: {exc}')
 if not isinstance(parsed, dict):
  return (False, f'객체가 아님: {type(parsed).__name__}')
 for key, expected in required.items():
  if key not in parsed:
   return (False, f'필수 필드 누락: {key}')
  if not _type_ok(parsed[key], expected):
   return (False, f'필드 {key} 타입 불일치: {expected.__name__} 기대, {type(parsed[key]).__name__} 수신')
 return (True, 'ok')
def run_quality_axis(base_url, model, timeout=120.0, max_tokens=512):
 start = time.perf_counter()
 client = EvalClient(base_url, timeout=timeout)
 checks = []
 totals = {'chars': 0, 'hanja_chars': 0, 'japanese_kana_chars': 0, 'replacement_chars': 0, 'english_words': 0, 'lexical': 0}
 repeat_hits = []
 length_hits = []
 request_errors = []
 for prompt_id, text in KOREAN_PROMPTS:
  resp = client.chat([{'role': 'user', 'content': text}], model, temperature=0.0, max_tokens=max_tokens, reasoning_effort='none')
  content = resp.get('content') or ''
  metrics = analyze_language(content)
  ngram = detect_ngram_repeat(content)
  if not resp['ok']:
   request_errors.append(prompt_id)
  if resp.get('finish_reason') == 'length':
   length_hits.append(prompt_id)
  if ngram['repeated']:
   repeat_hits.append({'id': prompt_id, 'char_count': ngram['max_char_8gram_count'], 'word_count': ngram['max_word_8gram_count'], 'ngram': ngram['max_char_8gram']})
  totals['chars'] += metrics['chars']
  totals['hanja_chars'] += metrics['hanja_chars']
  totals['japanese_kana_chars'] += metrics['japanese_kana_chars']
  totals['replacement_chars'] += metrics['replacement_chars']
  totals['english_words'] += metrics['english_words']
  totals['lexical'] += len(LEXICAL_RE.findall(content))
 hanja_total = totals['hanja_chars']
 kana_total = totals['japanese_kana_chars']
 replacement_total = totals['replacement_chars']
 english_rate = totals['english_words'] / totals['lexical'] if totals['lexical'] else 0.0
 checks.append(check('requests_ok', not request_errors, detail=str(request_errors)))
 checks.append(check('hanja_free', hanja_total == 0, detail=f"한자 {hanja_total}자 {100.0 * hanja_total / max(1, totals['chars']):.2f}%"))
 checks.append(check('japanese_free', kana_total == 0, detail=f"가나 {kana_total}자 {100.0 * kana_total / max(1, totals['chars']):.2f}%"))
 checks.append(check('utf8_no_replacement', replacement_total == 0, detail=f'깨진 UTF-8 {replacement_total}개'))
 if english_rate > 0.3:
  checks.append(check('english_mixing', False, detail=f"영단어 {100.0 * english_rate:.2f}% 위험"))
 elif english_rate > 0.1:
  checks.append(check('english_mixing', False, warn=True, detail=f"영단어 {100.0 * english_rate:.2f}% 주의"))
 else:
  checks.append(check('english_mixing', True, detail=f"영단어 {100.0 * english_rate:.2f}%"))
 checks.append(check('ngram_no_infinite_repeat', not repeat_hits, detail=str(repeat_hits) if repeat_hits else '반복 없음'))
 checks.append(check('finish_reason_not_length', not length_hits, detail=f'finish_reason=length 적발: {length_hits}' if length_hits else 'finish_reason=length 없음'))
 json_results = []
 for task_id, prompt, schema in JSON_TASKS:
  resp = client.chat([{'role': 'user', 'content': '반드시 순수 JSON만 출력하세요. 설명이나 코드 펜스 금지.\n' + prompt}], model, temperature=0.0, max_tokens=max_tokens, reasoning_effort='none')
  content = resp.get('content') or ''
  ok_schema, reason = (False, f"HTTP {resp.get('status')} {resp.get('error')}")
  if resp['ok']:
   ok_schema, reason = validate_json_schema(content, schema)
  json_results.append({'id': task_id, 'ok': resp['ok'] and ok_schema, 'reason': reason})
 json_passed = sum((1 for row in json_results if row['ok']))
 json_total = len(JSON_TASKS)
 if json_passed == json_total:
  checks.append(check('json_schema_5', True, detail=f'JSON 스키마 준수 {json_passed}/{json_total}'))
 elif json_passed >= json_total - 1:
  checks.append(check('json_schema_5', False, warn=True, detail=f'JSON 스키마 준수 {json_passed}/{json_total}'))
 else:
  checks.append(check('json_schema_5', False, detail=f'JSON 스키마 준수 {json_passed}/{json_total}'))
 details = {'language_totals': {**totals, 'hanja_rate': hanja_total / totals['chars'] if totals['chars'] else 0.0, 'japanese_kana_rate': kana_total / totals['chars'] if totals['chars'] else 0.0, 'english_mix_rate': english_rate}, 'repeat_hits': repeat_hits, 'length_hits': length_hits, 'json_results': json_results, 'json_passed': json_passed, 'json_total': json_total}
 elapsed = time.perf_counter() - start
 summary = f'한자 {hanja_total}·가나 {kana_total}·깨짐 {replacement_total}·영단어 {100.0 * english_rate:.1f}% 반복 {len(repeat_hits)}·length {len(length_hits)}·JSON {json_passed}/{json_total}'
 return make_result('quality', checks, details, summary, elapsed)
