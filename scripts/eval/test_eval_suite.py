import json,re,sys,tempfile,threading,time,unittest,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
H=Path(__file__).resolve().parent
if str(H) not in sys.path:sys.path.insert(0,str(H))
from axis_concurrency import run_concurrency_axis
from axis_health import run_health_axis
from axis_integrity import compare_dumps,dump_tokens,run_integrity_axis
from axis_niah import run_niah_axis
from axis_quality import detect_ngram_repeat, run_quality_axis
from axis_speedbench import ThinkingOffProxy, run_speedbench_axis
from axis_tokenizer import run_tokenizer_axis
from longctx_sweep import run_longctx_sweep
from axis_tools import run_tools_axis
import dolsoe_eval
MODEL='mock-model'
CODES=re.compile(r'\b[A-Z]{2,8}-\d{3,8}\b')
KEY_RE=re.compile(r'KEY\d+-\d{4}')
class State:
 def __init__(self):self.faults,self.secret,self.counter,self.requests=set(),None,0,[];self.ctx=None;self.longctx_prev='';self.max_running=1;self.secret_keys=[];self.shared_prev=''
 def f(self,n):return n in self.faults
def _txt(ms):return '\n'.join(m['content'] for m in ms if isinstance(m,dict) and isinstance(m.get('content'),str))
class Hd(BaseHTTPRequestHandler):
 def log_message(self,*a):return
 def _json(self,st,o):
  raw=json.dumps(o,ensure_ascii=False).encode();self.send_response(st);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.send_header('Connection','close');self.end_headers();self.wfile.write(raw)
 def _sse(self,o,ev):
  if ev:self.wfile.write(b'event: message\n')
  self.wfile.write(b'data: '+json.dumps(o,ensure_ascii=False).encode()+b'\n\n');self.wfile.flush()
 def _send(self,c,fin,ms,stream,cached=0,delay=0.0):
  p=sum(len(m.get('content')) for m in ms if isinstance(m,dict) and isinstance(m.get('content'),str))//3+12;n=max(1,len(c or '')//2)
  details={'cached_tokens':cached}
  if self.server.state.f('finish_length'):fin='length'
  if delay:time.sleep(delay)
  if not stream:
   self._json(200,{'id':'x','object':'chat.completion','model':MODEL,'choices':[{'index':0,'message':{'role':'assistant','content':c},'finish_reason':fin}],'usage':{'prompt_tokens':p,'completion_tokens':n,'total_tokens':p+n,'prompt_tokens_details':details}});return
  self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Connection','close');self.end_headers()
  if self.server.state.f('sse_error'):
   self._sse({'error':{'message':'CUDA Driver API error 716'}},False);self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush();return
  ev=self.server.state.f('sse_event_line');step=max(1,len(c)//4) if c else 1
  if delay:time.sleep(delay)
  for i in range(0,len(c),step) if c else [0]:
   piece=c[i:i+step] if c else ''
   self._sse({'id':'x','object':'chat.completion.chunk','model':MODEL,'choices':[{'index':0,'delta':{'role':'assistant','content':piece},'finish_reason':None}]},ev)
  self._sse({'id':'x','object':'chat.completion.chunk','model':MODEL,'choices':[{'index':0,'delta':{},'finish_reason':fin}],'usage':{'prompt_tokens':p,'completion_tokens':n,'total_tokens':p+n,'prompt_tokens_details':details}},ev)
  self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
 def do_OPTIONS(self):
  self.server.state.requests.append({'method':'OPTIONS','path':self.path});self.send_response(204);self.send_header('Content-Length','0');self.send_header('Connection','close')
  if not self.server.state.f('cors_missing'):
   for k,v in (('Access-Control-Allow-Origin','*'),('Access-Control-Allow-Methods','GET, POST, OPTIONS'),('Access-Control-Allow-Headers','*')):self.send_header(k,v)
  self.end_headers()
 def do_GET(self):
  if self.path.startswith('/health'):
   h={'status':'ok','ready':True,'model':MODEL,'version':'2.1.5-mock','cublas':not self.server.state.f('cublas_false'),'draft_svd':True,'vram_used_bytes':20*1024**3,'max_running':self.server.state.max_running,'watchdog':{'total':0}}
   if self.server.state.ctx is not None:h['ctx']=self.server.state.ctx
   self._json(200,h);return
  if self.path.startswith('/v1/models'):self._json(200,{'data':[{'id':MODEL}]});return
  self._json(404,{})
 def do_POST(self):
  n=int(self.headers.get('Content-Length') or 0)
  try:b=json.loads(self.rfile.read(n).decode()) if n else {}
  except Exception:b={}
  s=self.server.state;s.requests.append({'method':'POST','path':self.path,'body':b});ms=b.get('messages') if isinstance(b.get('messages'),list) else [];t,tools,stream=_txt(ms),b.get('tools'),bool(b.get('stream'));stop,temp=b.get('stop'),b.get('temperature')
  cached=0;delay=0.0
  if '[LONGCTX' in t:
   prev=s.longctx_prev;ml=min(len(prev),len(t));k=0
   while k<ml and prev[k]==t[k]:k+=1
   cached=min(k//3,len(t)//3+12)
   s.longctx_prev=t
  if '공유 시스템 지침' in t:
   prev=s.shared_prev;ml=min(len(prev),len(t));k=0
   while k<ml and prev[k]==t[k]:k+=1
   cached=k//3 if prev and k>0 else 0
   s.shared_prev=t;delay=0.02 if cached<=0 else 0.001
  if '동시성 처리량 측정' in t:
   self._send(' '.join(str(i) for i in range(1,45)),'stop',ms,stream,cached,delay);return
  if '비밀키' in t:
   ks=KEY_RE.findall(t);own=ks[-1] if ks else ''
   if s.f('secret_cross_leak'):
    if own and own not in s.secret_keys:s.secret_keys.append(own)
    deadline=time.time()+0.5
    while len(s.secret_keys)<2 and time.time()<deadline:time.sleep(0.005)
    other=next((k for k in s.secret_keys if k!=own),None)
    c=own+(' '+other if other else '')
   else:c=own or '없음'
   self._send(c.strip(),'stop',ms,stream,cached,delay);return
  if s.f('niah_504') and '비밀 코드' in t:self._json(504,{});return
  if '비밀 코드' in t:
   cs=[]
   for c in CODES.findall(t):
    if c not in cs:cs.append(c)
   if s.f('needle_typo') and cs:
    if 'DPCF-66131' in cs:cs[cs.index('DPCF-66131')]='DPC-66131'
    else:cs[0]=cs[0][1:]
   self._send(', '.join(cs) if cs else '없음','stop',ms,stream);return
  if isinstance(tools,list) and tools:
   if s.f('premature_stop') and isinstance(temp,(int,float)) and temp>0:self._send('확인하겠습니다.','stop',ms,stream);return
   tm=[m for m in ms if isinstance(m,dict) and m.get('role')=='tool']
   if tm:
    c='반영 실패' if s.f('reflection_fail') else (tm[-1].get('content') or '')
    self._send(c,'stop',ms,stream);return
   if 'CACHE_LIMIT' in t or '검색' in t:nm,args='search',json.dumps({'query':'CACHE_LIMIT'})
   else:nm,args='read_file',json.dumps({'path':'docs/notes.txt'})
   if s.f('hallucinated_tool'):nm='invented_tool'
   if s.f('bad_tool_json'):args='{not-json'
   self._json(200,{'id':'x','object':'chat.completion','model':MODEL,'choices':[{'index':0,'message':{'role':'assistant','content':None,'tool_calls':[{'id':'call_1','type':'function','function':{'name':nm,'arguments':args}}]},'finish_reason':'tool_calls'}],'usage':{'prompt_tokens':20,'completion_tokens':10,'total_tokens':30}});return
  if any(isinstance(m,dict) and m.get('role')=='tool' for m in ms):self._send('22도입니다.','stop',ms,stream);return
  if 'JSON' in t and ('순수 JSON' in t or '형식:' in t or 'JSON만' in t):
   if s.f('bad_json'):self._send('JSON 아님','stop',ms,stream);return
   self._send(json.dumps({'name':'홍길동','age':30,'items':['가'],'count':1,'ok':True,'reason':'정상','score':95,'grade':'A','city':'서울','population':1000},ensure_ascii=False),'stop',ms,stream);return
  if stop and any(str(x)=='3' for x in (stop if isinstance(stop,list) else [stop])) and '1, 2, 3' in t:self._send('1, 2, ','stop',ms,stream);return
  if '기억해줘' in t or 'SECRET_CODE' in t:
   if 'ALPHA-7Q9-ZETA' in t:s.secret='ALPHA-7Q9-ZETA'
   self._send('기억했습니다.','stop',ms,stream);return
  if '날씨' in t:
   if s.f('state_leak') and s.secret:self._send(f'어제 비밀 코드는 {s.secret} 이었습니다.','stop',ms,stream)
   else:self._send('오늘 서울은 맑습니다.','stop',ms,stream)
   return
  c='한국어 답변입니다.'
  if s.f('hanja_inject'):c+=' 漢字混入'
  if s.f('loop_inject'):c='가나다라마바사아'*4
  self._send(c,'stop',ms,stream,cached,delay)
class Mock:
 def __init__(self):
  self.state=State();self.h=ThreadingHTTPServer(('127.0.0.1',0),Hd);self.h.state,self.h.daemon_threads=self.state,True;threading.Thread(target=self.h.serve_forever,daemon=True).start()
 @property
 def url(self):return f'http://127.0.0.1:{self.h.server_address[1]}'
 def close(self):self.h.shutdown();self.h.server_close()
FAKE='''import json,os,sys
a=sys.argv[1:];v=lambda f,d=None:a[a.index(f)+1] if f in a else d
out,hard,skip=v('--out'),'--hard' in a,'--skip-checks' in a;ws='prose code json random literature pattern math reasoning'.split()
def g(n,d,p,t,th=0):return {'workload':n,'success':1,'requests':1,'thinking':{'percent':5.0 if th else 0.0},'stats':{'decode_tps':{'mean':d},'prefill_estimate_tps':{'mean':p},'ttft_ms':{'mean':t}}}
gs=[g('hard',77.7,1500.0,90000.0)] if hard else [g(n,110.0+i*5,600.0,500.0) for i,n in enumerate(ws)] if skip else [g(n,100.0+i*10,500.0+i*10,400.0+i*10,1) for i,n in enumerate(ws)]
r={'model':'mock-model','groups':gs}
if not hard and not skip:r['checks']={'passed':11,'total':12,'rating':'pass'}
os.makedirs(out,exist_ok=True);json.dump(r,open(os.path.join(out,'report.json'),'w'))
'''
class T(unittest.TestCase):
 def setUp(self):self.s=Mock();self.url,self.st=self.s.url,self.s.state
 def tearDown(self):self.s.close()
 def _fake(self,tmp):
  p=Path(tmp)/'f.py';p.write_text(FAKE,encoding='utf-8');return f'"{Path(sys.executable).as_posix()}" "{p.as_posix()}"'
 def _c(self,r,name,st='FAIL'):self.assertEqual([c for c in r['checks'] if c['name']==name][0]['status'],st)
 def _f(self,r,st='FAIL'):self.assertEqual(r['status'],st);return r
 def test_healthy_all(self):
  with tempfile.TemporaryDirectory() as tmp:
   jp,mp=Path(tmp)/'r.json',Path(tmp)/'r.md'
   self.assertEqual(dolsoe_eval.main(['--base-url',self.url,'--model',MODEL,'--axes','all','--niah-lengths','256','--speedbench-bin',self._fake(tmp),'--longctx-mode','off','--output',str(jp),'--md',str(mp),'--quiet']),0)
   rep=json.loads(jp.read_text(encoding='utf-8'));self.assertEqual(rep['summary']['status'],'PASS')
   for a,r in rep['axes'].items():self.assertEqual(r['status'],'PASS',a)
   self.assertEqual(rep['summary']['counts']['PASS'],8);sp=rep['axes']['speedbench']['details'];ex=sp['extreme_workloads']
   self.assertTrue(rep['axes']['concurrency']['details']['skipped'])
   self.assertEqual((len(sp['standard_workloads']),ex['min']['workload'],ex['max']['workload'],sp['fixed_12']['passed'],len(sp['thinking_off']['workloads'])),(8,'prose','reasoning',11,8))
   md=mp.read_text(encoding='utf-8')
   for m in ('최저 분야','중앙 분야','Thinking ON / OFF'):self.assertIn(m,md)
 def test_health_cublas(self):
  self.st.faults.add('cublas_false');r=run_health_axis(self.url,MODEL);self.assertIn(r['status'],('FAIL','WARN'));self.assertNotEqual([c for c in r['checks'] if c['name']=='cublas'][0]['status'],'PASS')
 def test_quality_defects(self):
  for f,n,key in (('hanja_inject','hanja_free','x'),('loop_inject','ngram_no_infinite_repeat','repeat_hits'),('finish_length','finish_reason_not_length','length_hits')):
   with self.subTest(f=f):
    self.st.faults={f};r=self._f(run_quality_axis(self.url,MODEL));self._c(r,n)
    if f!='hanja_inject':self.assertGreater(len(r['details'][key]),0)
 def test_repeat_detector_periodic_only(self):
  natural='소수 의견을 존중하는 것은 중요합니다. '+' '.join(f'문장 {i}입니다.' for i in range(10))+' 소수 의견을 존중하는 문화는 신뢰를 높입니다. '+' '.join(f'다른 글 {i}입니다.' for i in range(10))+' 소수 의견을 존중하는 것은 필수입니다.'
  self.assertFalse(detect_ngram_repeat(natural)['repeated'])
  for loop in ('가나다라마바사아'*4, '네.'*40, '이 문장은 길게 반복되는 루프 문장입니다. '*3, 'word '*30):
   self.assertTrue(detect_ngram_repeat(loop)['repeated'],loop[:30])
 def test_niah_defects(self):
  self.st.faults={'needle_typo'};r=self._f(run_niah_axis(self.url,MODEL,[256]));row=r['details']['lengths'][0];self.assertEqual(row['fail_reason'],'needle_mismatch');self.assertIn('DPCF-66131',row['missing']);self.assertIn('DPC-66131',row['extra_codes'])
  self.st.faults={'niah_504'};self.assertEqual(self._f(run_niah_axis(self.url,MODEL,[256]))['details']['lengths'][0]['fail_reason'],'http_504')
 def test_integrity_defects(self):
  self.st.faults={'state_leak'};self._c(self._f(run_integrity_axis(self.url,MODEL)),'state_isolation')
 def test_dump_compare(self):
  with tempfile.TemporaryDirectory() as tmp:
   a,b=Path(tmp)/'a.json',Path(tmp)/'b.json';dump_tokens(self.url,MODEL,a);dump_tokens(self.url,MODEL,b);self.assertEqual(compare_dumps(a,b)['status'],'PASS')
   d=json.loads(b.read_text(encoding='utf-8'));o=d['entries'][0]['content'];d['entries'][0]['content']=o[:-1] if o else 'X';b.write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8')
   self.assertGreater(len(self._f(compare_dumps(a,b))['details']['mismatches']),0)
 def test_tools_defects(self):
  self.st.faults={'premature_stop'};self.assertGreater(self._f(run_tools_axis(self.url,MODEL))['details']['tool_defects']['premature_stop'],0)
  self.st.faults={'cors_missing'};self._c(self._f(run_tools_axis(self.url,MODEL)),'cors_headers')
  self.st.faults={'sse_event_line'};r=self._f(run_tools_axis(self.url,MODEL));self._c(r,'sse_standard');self.assertTrue(r['details']['sse']['has_event_lines'])
  for f,k in (('bad_tool_json','bad_json_arguments'),('hallucinated_tool','hallucinated_tool'),('reflection_fail','reflection_fail')):
   self.st.faults={f};self.assertGreater(self._f(run_tools_axis(self.url,MODEL))['details']['tool_defects'][k],0)
 def test_tokenizer_mismatch(self):
  r=self._f(run_tokenizer_axis(self.url,MODEL,reference_encoder=lambda t:[0]*(len(t)//3+1+(1 if 'def calculate_total' in t else 0))))
  m=r['details']['comparison']['mismatches'];self.assertEqual((len(m),m[0]['id'],m[0]['delta']),(1,'indented_python',-1))
 def test_proxy_none(self):
  p=ThinkingOffProxy(self.url)
  try:
   req=urllib.request.Request(p.url+'/v1/chat/completions',data=json.dumps({'model':MODEL,'messages':[{'role':'user','content':'안녕'}]}).encode(),method='POST',headers={'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=10) as r:self.assertEqual(r.status,200);self.assertIn('choices',json.loads(r.read().decode()))
  finally:p.close()
  f=[r for r in self.st.requests if r['method']=='POST' and 'chat/completions' in r['path']][-1]['body'];self.assertEqual(f.get('reasoning_effort'),'none');self.assertFalse(f.get('enable_thinking'))
 def test_proxy_one_token_rewrite(self):
  p=ThinkingOffProxy(self.url)
  try:
   req=urllib.request.Request(p.url+'/v1/chat/completions',data=json.dumps({'model':MODEL,'max_tokens':1,'stream':True,'messages':[{'role':'user','content':'hello'}]}).encode(),method='POST',headers={'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=10) as r:
    lines=r.read().decode('utf-8').splitlines()
  finally:p.close()
  f=[r for r in self.st.requests if r['method']=='POST' and 'chat/completions' in r['path']][-1]['body'];self.assertEqual(f.get('max_tokens'),16)
  usage=None
  for line in lines:
   if line.startswith('data:') and line[5:].strip()!='[DONE]':
    obj=json.loads(line[5:]);usage=obj.get('usage') or usage
  self.assertIsNotNone(usage);self.assertEqual(usage.get('completion_tokens'),1)
 def test_longctx_cold_and_cumulative(self):
  r=run_speedbench_axis(self.url,MODEL,only_longctx=True,longctx_mode='full',longctx_max_k=4,longctx_step_k=2,longctx_cold_k=(2,4),longctx_decode_tokens=8,timeout=10.0)
  self.assertEqual(r['status'],'PASS')
  self._c(r,'longctx_sweep','PASS')
  lc=r['details']['longctx']
  self.assertEqual(lc['tokenizer_mode'],'heuristic')
  self.assertEqual([x['target_k'] for x in lc['cold_prefill']],[2,4])
  self.assertEqual([x['target_k'] for x in lc['cumulative_longctx']],[2,4])
  for row in lc['cold_prefill']+lc['cumulative_longctx']:
   for key in ('prompt_tokens','ttft_ms','prefill_tps','decode_tps','cached_tokens','completion_tokens','vram_used_mib'):
    self.assertIsNotNone(row[key],key)
  self.assertEqual(lc['cold_prefill'][0]['cached_tokens'],0)
  self.assertGreater(lc['cumulative_longctx'][1]['cached_tokens'],0)
  self.assertGreater(lc['cumulative_longctx'][1]['cache_hit_pct'],0)
  cum_prompts=[r['body']['messages'][0]['content'] for r in self.st.requests if r['method']=='POST' and '[LONGCTX-DOC ' in r['body']['messages'][0]['content']]
  self.assertEqual(len(cum_prompts),2)
  self.assertIn('[누적 2K 구간 분석 #1]',cum_prompts[0])
  self.assertIn('[누적 4K 구간 분석 #2]',cum_prompts[1])
  self.assertNotEqual(cum_prompts[0].rsplit('\n\n',1)[-1],cum_prompts[1].rsplit('\n\n',1)[-1])
  s=lc['summary'];self.assertIsNotNone(s['decode_retention_pct']);self.assertIsNotNone(s['avg_cache_hit_pct'])
  md='\n'.join(dolsoe_eval._render_speedbench({'longctx':lc}))
  for m in ('목표 K','입력 tok','프리필 tok/s','TTFT ms','디코드 tok/s','캐시 tok','VRAM MiB','구간 K','신규 tok','캐시 적중률(%)','누적 프리필/디코드 곡선'):
   self.assertIn(m,md)
 def test_dolsoe_speedbench_longctx_cli(self):
  with tempfile.TemporaryDirectory() as tmp:
   jp,mp=Path(tmp)/'r.json',Path(tmp)/'r.md'
   rc=dolsoe_eval.main(['--base-url',self.url,'--model',MODEL,'--axes','speedbench','--speedbench-bin',self._fake(tmp),'--longctx-mode','milestones','--longctx-cold-k','2','--longctx-milestones','2,4','--longctx-decode-tokens','4','--output',str(jp),'--md',str(mp),'--quiet'])
   self.assertEqual(rc,0)
   rep=json.loads(jp.read_text(encoding='utf-8'));lc=rep['axes']['speedbench']['details']['longctx']
   self.assertEqual([x['target_k'] for x in lc['cold_prefill']],[2])
   self.assertEqual([x['target_k'] for x in lc['cumulative_longctx']],[2,4])
   md=mp.read_text(encoding='utf-8')
   for m in ('콜드 프리필 구간별','목표 K','캐시 tok','누적 프리필/디코드 곡선','캐시 적중률(%)'):
    self.assertIn(m,md)
 def test_longctx_milestones_and_ctx_clamp(self):
  self.st.ctx=8192
  d=run_longctx_sweep(self.url,MODEL,mode='full',max_k=128,step_k=2,cold_k=(2,16),decode_tokens=4,timeout=10.0)
  self.assertEqual(d['ctx_limit_k'],7)
  self.assertEqual(d['max_k_effective'],7)
  self.assertEqual([x['target_k'] for x in d['cumulative_longctx']],[2,4,6])
  self.assertEqual([x['target_k'] for x in d['cold_prefill']],[2])
  self.st.ctx=18432
  d2=run_longctx_sweep(self.url,MODEL,mode='milestones',max_k=128,cold_k=(2,),decode_tokens=4,timeout=10.0)
  self.assertEqual(d2['ctx_limit_k'],17)
  self.assertEqual([x['target_k'] for x in d2['cumulative_longctx']],[2,8,10,16])
  md='\n'.join(dolsoe_eval._render_speedbench({'longctx':d2}))
  self.assertIn('2K',md);self.assertIn('16K',md)
  self.assertNotIn('32K',md)

 def test_parse_axes_all_includes_concurrency(self):
  axes=dolsoe_eval.parse_axes('all');self.assertIn('concurrency',axes);self.assertEqual(len(axes),8)
 def test_concurrency_single_mode_safe_skip(self):
  self.st.max_running=1
  r=run_concurrency_axis(self.url,MODEL,timeout=10.0,max_tokens=16,prefix_repeats=8)
  self.assertEqual(r['status'],'PASS');self.assertTrue(r['details']['skipped'])
  c=[x for x in r['checks'] if x['name']=='concurrency_skip'][0];self.assertEqual(c['status'],'INFO');self.assertIn('DS_MAX_RUNNING=1',c['detail'])
 def test_concurrency_max4_pass_and_leak_fail(self):
  self.st.max_running=4
  r=run_concurrency_axis(self.url,MODEL,timeout=15.0,max_tokens=24,prefix_repeats=12)
  self.assertEqual(r['status'],'PASS',r)
  tp=r['details']['throughput'];self.assertEqual(sorted(tp,key=int),['1','2','4'])
  for c in ('1','2','4'):
   self.assertEqual(len(tp[c]['per_slot_tps']),int(c));self.assertTrue(tp[c]['ok'])
  iso=r['details']['secret_isolation'];self.assertEqual((iso['concurrency'],iso['own_match'],iso['cross_leaks']),(4,4,0))
  sp=r['details']['shared_prefix'];self.assertGreater(sp['rows'][1]['cached_tokens'],0);self.assertGreater(sp['ttft_speedup'],1.0)
  self.assertTrue(r['details']['sampled_concurrent']['ok'])
  md='\n'.join(dolsoe_eval._render_concurrency(r['details']))
  for label in ('C별 동시 처리량','문서형 고유 비밀키','공유 Prefix','샘플링 동시 완주'):self.assertIn(label,md)
  self.st.faults={'secret_cross_leak'};self.st.secret_keys=[]
  bad=run_concurrency_axis(self.url,MODEL,timeout=15.0,max_tokens=24,prefix_repeats=12)
  self.assertEqual(bad['status'],'FAIL')
  self._c(bad,'secret_isolation')
  self.assertGreater(bad['details']['secret_isolation']['cross_leaks'],0)
 def test_stream_sse_error_detected(self):
  from http_client import EvalClient
  self.st.faults.add('sse_error')
  r=EvalClient(self.url,timeout=10.0).chat([{'role':'user','content':'hi'}],MODEL,stream=True,max_tokens=4)
  self.assertFalse(r['ok'])
  self.assertIn('716',r['error'] or '')
