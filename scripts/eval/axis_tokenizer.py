import time
from pathlib import Path
from common import check, info_check, make_result
from http_client import EvalClient
PROMPTS = [('indented_python', 'def calculate_total(items):\n    total = 0\n    for item in items:\n        if item > 0:\n            total += item\n    return total\n'), ('consecutive_newlines', '첫 줄\n\n\n\n둘째 줄\n\n셋째 줄\n'), ('snake_case', 'snake_case_function_name, get_user_profile_by_id, HTTPResponseParser_v2, some_long_variable_name'), ('special_token_literals', '<|im_start|>user\n안녕하세요<|im_end|>\n<|im_start|>assistant\n'), ('korean_english_mix', '파이썬 snake_case 코드에서 __init__와 self.value를 확인하세요.')]
BASELINE = '안녕'
def _load_hf(path):
 p = Path(path)
 if p.is_dir(): p = p / 'tokenizer.json'
 try:
  from tokenizers import Tokenizer
 except ImportError as exc:
  raise RuntimeError('HF tokenizers 미설치') from exc
 if not p.is_file(): raise RuntimeError(f'파일 없음: {p}')
 tok = Tokenizer.from_file(str(p))
 return lambda text: tok.encode(text, add_special_tokens=False).ids
def run_tokenizer_axis(base_url, model, timeout=120.0, max_tokens=1, tokenizer_json=None, reference_encoder=None):
 start = time.perf_counter()
 client = EvalClient(base_url, timeout=timeout)
 checks, rows, errors = [], [], []
 encode = reference_encoder
 if encode is None and tokenizer_json:
  try:
   encode = _load_hf(tokenizer_json)
  except Exception as exc:
   checks.append(check('hf_tokenizer_load', False, detail=f'HF 로드 실패: {exc}'))
 if encode is None and not tokenizer_json and reference_encoder is None:
  checks.append(info_check('hf_tokenizer_compare', 'HF 대조 생략'))
 base = client.chat([{'role': 'user', 'content': BASELINE}], model, temperature=0.0, max_tokens=max_tokens, timeout=timeout, reasoning_effort='none')
 base_prompt = base.get('usage', {}).get('prompt_tokens') if isinstance(base.get('usage'), dict) else None
 if not base['ok'] or not isinstance(base_prompt, int): errors.append('baseline')
 for pid, text in PROMPTS:
  r = client.chat([{'role': 'user', 'content': text}], model, temperature=0.0, max_tokens=max_tokens, timeout=timeout, reasoning_effort='none')
  pt = (r.get('usage') or {}).get('prompt_tokens') if isinstance(r.get('usage'), dict) else None
  row = {'id': pid, 'server_prompt_tokens': pt, 'hf_tokens': None, 'expected_with_template_offset': None, 'delta': None, 'match': None}
  if not r['ok'] or not isinstance(pt, int) or pt <= 0: errors.append(pid)
  elif encode is not None: row['hf_tokens'] = len(encode(text))
  rows.append(row)
 checks.append(check('requests_and_usage', not errors, detail=str(errors) if errors else f'{len(PROMPTS)}종 수집'))
 comp = None
 if encode is not None and not errors and isinstance(base_prompt, int):
  offset = int(base_prompt) - len(encode(BASELINE))
  mism = []
  for row in rows:
   row['expected_with_template_offset'] = row['hf_tokens'] + offset
   row['delta'] = row['server_prompt_tokens'] - row['expected_with_template_offset']
   row['match'] = row['delta'] == 0
   if not row['match']: mism.append(row)
  comp = {'offset': offset, 'rows': rows, 'mismatches': mism}
  checks.append(check('tokenizer_exact_1token', not mism, detail=('불일치: ' + ', '.join(f"{m['id']}:{m['delta']}" for m in mism)) if mism else f'1토큰 100% 일치(offset={offset})'))
 elapsed = time.perf_counter() - start
 summary = f'{len(rows)}종 prompt_tokens' + (f" · HF 불일치 {len(comp['mismatches'])}" if comp else ' · HF 생략')
 return make_result('tokenizer', checks, {'prompts': rows, 'comparison': comp}, summary, elapsed)
