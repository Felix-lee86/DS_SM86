import time
from common import check, info_check, make_result
from http_client import EvalClient
def run_health_axis(base_url, model, timeout=30.0, max_cold_ttft_ms=15000.0, min_decode_tps=30.0):
 start = time.perf_counter()
 client = EvalClient(base_url, timeout=timeout)
 checks = []
 details = {'health': None, 'cold': None}
 health = client.get_health(timeout=min(30.0, timeout))
 details['health'] = {'status': health.status, 'error': health.error, 'body': health.data if isinstance(health.data, dict) else health.text()[:500]}
 if not health.ok or not isinstance(health.data, dict):
  checks.append(check('health_endpoint', False, detail=f'/health 응답 오류: status={health.status} error={health.error}'))
  return make_result('health', checks, details, '헬스체크 실패', time.perf_counter() - start)
 data = health.data
 checks.append(check('health_endpoint', True, detail='GET /health HTTP 200'))
 checks.append(check('ready', data.get('ready') is True, detail=f"ready={data.get('ready')!r} status={data.get('status')!r}"))
 cublas = data.get('cublas')
 if cublas is True:
  checks.append(check('cublas', True, detail='cublas=true (프리필 가속 정상)'))
 elif cublas is False:
  checks.append(check('cublas', False, detail='cublas=false 프리필 저속 폴백 의심'))
 else:
  checks.append(check('cublas', False, warn=True, detail=f'cublas 비정상 {cublas!r}'))
 draft_svd = data.get('draft_svd')
 if draft_svd is True:
  checks.append(check('draft_svd', True, detail='draft_svd=true (SVD 드래프터 정상)'))
 elif draft_svd is False:
  checks.append(check('draft_svd', False, warn=True, detail='draft_svd=false 폴백'))
 else:
  checks.append(check('draft_svd', False, warn=True, detail=f'draft_svd 비정상 {draft_svd!r}'))
 vram = data.get('vram_used_bytes')
 if isinstance(vram, int) and vram >= 0:
  checks.append(info_check('vram_used_bytes', f'{vram} B ({vram / 1024 ** 3:.2f} GiB)'))
 else:
  checks.append(check('vram_used_bytes', False, warn=True, detail=f'VRAM 비정상 {vram!r}'))
 version = data.get('version')
 if isinstance(version, str) and version.strip():
  checks.append(info_check('version', version.strip()))
 else:
  checks.append(check('version', False, warn=True, detail=f'version 비정상 {version!r}'))
 cold = client.chat([{'role': 'user', 'content': '한국어로 짧게 인사하고 네 문장으로 자기소개를 해줘.'}], model, stream=True, temperature=0.0, max_tokens=64, timeout=timeout)
 cold_info = {'ok': cold['ok'], 'ttft_ms': cold.get('ttft_ms'), 'decode_tps': cold.get('decode_tps'), 'completion_tokens': cold.get('usage', {}).get('completion_tokens')}
 details['cold'] = cold_info
 if not cold['ok']:
  checks.append(check('cold_completion', False, detail=f"콜드 실패 status={cold.get('status')} error={cold.get('error')}"))
 else:
  checks.append(check('cold_completion', True, detail=f"TTFT={cold_info['ttft_ms'] or 0:.1f}ms decode={cold_info['decode_tps'] or 0:.1f}"))
  ttft = cold.get('ttft_ms')
  if ttft is not None and ttft > max_cold_ttft_ms:
   checks.append(check('cold_ttft', False, warn=True, detail=f'Cold TTFT {ttft:.1f}ms > {max_cold_ttft_ms:.0f}ms 폴백 의심'))
  else:
   checks.append(check('cold_ttft', True, detail=f'Cold TTFT {(0 if ttft is None else ttft):.1f}ms <= {max_cold_ttft_ms:.0f}ms'))
  tps = cold.get('decode_tps')
  if tps is None:
   checks.append(check('cold_decode_tps', True, warn=True, detail='디코드 측정 불가'))
  elif tps < min_decode_tps:
   checks.append(check('cold_decode_tps', False, warn=True, detail=f'디코드 {tps:.1f} < {min_decode_tps:.1f} tok/s 폴백 의심'))
  else:
   checks.append(check('cold_decode_tps', True, detail=f'디코드 {tps:.1f} tok/s >= {min_decode_tps:.1f} tok/s'))
 elapsed = time.perf_counter() - start
 summary = f"ready={data.get('ready')} cublas={cublas} draft_svd={draft_svd}"
 return make_result('health', checks, details, summary, elapsed)
