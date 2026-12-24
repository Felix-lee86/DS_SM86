import time
STATUS_RANK = {'INFO': 0, 'PASS': 0, 'WARN': 1, 'FAIL': 2}
def worst(statuses):
 result = 'PASS'
 for status in statuses:
  if STATUS_RANK.get(status, 0) > STATUS_RANK[result]:
   result = status
 return result
def check(name, ok, fail_status='FAIL', detail='', warn=False):
 if ok:
  status = 'PASS'
 else:
  status = 'WARN' if warn else fail_status or 'FAIL'
 return {'name': name, 'status': status, 'detail': detail}
def info_check(name, detail=''):
 return {'name': name, 'status': 'INFO', 'detail': detail}
def make_result(axis, checks, details=None, summary='', elapsed_s=0.0):
 checks = list(checks)
 status = worst((c['status'] for c in checks))
 return {'axis': axis, 'status': status, 'summary': summary or status, 'checks': checks, 'details': details or {}, 'elapsed_s': round(elapsed_s, 3)}
def timed(fn):
 start = time.perf_counter()
 value = fn()
 return (value, time.perf_counter() - start)
