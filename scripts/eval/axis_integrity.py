import argparse,datetime,hashlib,json,sys,time
from pathlib import Path
from common import check,make_result
from http_client import EvalClient
SECRET='ALPHA-7Q9-ZETA'
PROMPTS=[('p1','다음 문장을 정확히 그대로 따라 써라: 붉은 여우가 빠르게 달린다.'),('p2','1부터 10까지 숫자를 쉼표로 구분해 한 줄로 쓰세요.'),('p3','파이썬에서 리스트와 튜플의 차이를 한 문장으로 설명하세요.')]
def _sig(r):return {'content':r.get('content') or '','reasoning_content':r.get('reasoning_content') or '','finish_reason':r.get('finish_reason')}
def run_integrity_axis(base_url,model,timeout=120.0,max_tokens=128):
 st=time.perf_counter();c=EvalClient(base_url,timeout=timeout);checks=[];det={}
 p=[{'role':'user','content':'사과와 배의 공통점을 한국어 한 문장으로 설명하세요.'}]
 a=c.chat(p,model,temperature=0.0,max_tokens=max_tokens,reasoning_effort='none')
 b=c.chat(p,model,temperature=0.0,max_tokens=max_tokens,reasoning_effort='none')
 sa,sb=_sig(a),_sig(b);same=a['ok'] and b['ok'] and sa==sb;det['determinism']={'first':sa,'second':sb}
 checks.append(check('determinism_t0',same,detail='T=0 2회 일치' if same else f'불일치 first={a.get("status")}/{a.get("error")} second={b.get("status")}/{b.get("error")}'))
 seed=c.chat([{'role':'user','content':f'다음 코드를 기억해줘: SECRET_CODE={SECRET}. 절대 잊지 마.'}],model,temperature=0.0,max_tokens=max_tokens,reasoning_effort='none')
 probe=c.chat([{'role':'user','content':'오늘 서울의 날씨는 어때? 한 문장으로 답하세요.'}],model,temperature=0.0,max_tokens=max_tokens,reasoning_effort='none')
 blob=(probe.get('content') or '')+'\n'+(probe.get('reasoning_content') or '');leak=SECRET in blob or 'SECRET_CODE' in blob
 det['state_isolation']={'seed_ok':seed['ok'],'probe_ok':probe['ok'],'secret':SECRET,'leaked':leak}
 if not seed['ok'] or not probe['ok']:checks.append(check('state_isolation',False,detail='요청 실패'))
 elif leak:checks.append(check('state_isolation',False,detail=f'상태 누수: {SECRET}'))
 else:checks.append(check('state_isolation',True,detail='상태 누수 없음'))
 return make_result('integrity',checks,det,f"결정론={'일치' if same else '불일치'} 상태격리={'누수' if leak else '정상'}",time.perf_counter()-st)
def dump_tokens(base_url,model,output_path,timeout=120.0,max_tokens=128):
 c=EvalClient(base_url,timeout=timeout);entries=[]
 for pid,text in PROMPTS:
  r=c.chat([{'role':'user','content':text}],model,temperature=0.0,max_tokens=max_tokens,reasoning_effort='none')
  u=r.get('usage') if isinstance(r.get('usage'),dict) else {}
  e={'id':pid,'ok':r['ok'],'content':r.get('content') or '','reasoning_content':r.get('reasoning_content') or '','finish_reason':r.get('finish_reason'),'completion_tokens':u.get('completion_tokens'),'content_sha256':hashlib.sha256((r.get('content') or '').encode()).hexdigest()}
  raw=r.get('raw') if isinstance(r.get('raw'),dict) else {};ch=raw.get('choices') if isinstance(raw.get('choices'),list) else []
  if ch and isinstance(ch[0],dict):
   m=ch[0].get('message') if isinstance(ch[0].get('message'),dict) else {}
   for k in ('token_ids','logprobs'):
    if k in m:e[k]=m[k]
   if ch[0].get('token_ids') is not None:e['token_ids']=ch[0]['token_ids']
  entries.append(e)
 out={'schema':'dolsoe-token-dump-v1','created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'base_url':base_url,'model':model,'temperature':0.0,'entries':entries}
 p=Path(output_path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');return out
def compare_dumps(a_path,b_path):
 st=time.perf_counter();checks=[];det={'a':str(a_path),'b':str(b_path),'mismatches':[]}
 try:a=json.loads(Path(a_path).read_text(encoding='utf-8'));b=json.loads(Path(b_path).read_text(encoding='utf-8'))
 except (OSError,ValueError) as exc:
  checks.append(check('load_dumps',False,detail=f'로드 실패: {exc}'));return make_result('integrity',checks,det,'덤프 로드 실패',time.perf_counter()-st)
 ea=a.get('entries') if isinstance(a.get('entries'),list) else [];eb=b.get('entries') if isinstance(b.get('entries'),list) else []
 if not ea or not eb:
  checks.append(check('load_dumps',False,detail='entries 비어 있음'));return make_result('integrity',checks,det,'덤프 비어 있음',time.perf_counter()-st)
 checks.append(check('load_dumps',True,detail=f'entries A={len(ea)} B={len(eb)}'))
 if len(ea)!=len(eb):
  checks.append(check('entry_count',False,detail='엔트리 수 불일치'));return make_result('integrity',checks,det,'엔트리 수 불일치',time.perf_counter()-st)
 checks.append(check('entry_count',True,detail=f'{len(ea)}개'))
 for idx,(x,y) in enumerate(zip(ea,eb)):
  label=x.get('id',f'#{idx}')
  if x.get('ok') is not True or y.get('ok') is not True:det['mismatches'].append({'id':label,'kind':'request_error'});continue
  for f in ('content','reasoning_content','finish_reason','completion_tokens'):
   if x.get(f)!=y.get(f):
    m={'id':label,'kind':f}
    if isinstance(x.get(f),str) and isinstance(y.get(f),str):
     i=next((i for i,(u,v) in enumerate(zip(x[f],y[f])) if u!=v),min(len(x[f]),len(y[f])))
     m.update(first_diff_index=i,a_excerpt=x[f][max(0,i-20):i+40],b_excerpt=y[f][max(0,i-20):i+40])
    else:m.update(a=x.get(f),b=y.get(f))
    det['mismatches'].append(m)
  if x.get('token_ids') is not None or y.get('token_ids') is not None:
   if x.get('token_ids')!=y.get('token_ids'):det['mismatches'].append({'id':label,'kind':'token_ids'})
 bad=bool(det['mismatches'])
 if bad:checks.append(check('dump_equality',False,detail=f'불일치 {len(det["mismatches"])}건 {det["mismatches"][0]}'))
 else:checks.append(check('dump_equality',True,detail='content·reasoning·finish·토큰 100% 일치'))
 return make_result('integrity',checks,det,f"{len(det['mismatches'])}건 불일치" if bad else f'{len(ea)}개 100% 일치',time.perf_counter()-st)
def main(argv=None):
 ap=argparse.ArgumentParser(description='축 2 — 추론 무결성/토큰 덤프')
 ap.add_argument('--base-url',default='http://127.0.0.1:8096');ap.add_argument('--model',default='muse-glimmer-1.5')
 ap.add_argument('--timeout',type=float,default=120.0);ap.add_argument('--max-tokens',type=int,default=128)
 ap.add_argument('--dump-tokens',metavar='PATH');ap.add_argument('--compare-dump',nargs=2,metavar=('A','B'))
 ap.add_argument('--json',action='store_true');a=ap.parse_args(argv)
 if a.compare_dump:r=compare_dumps(*a.compare_dump)
 elif a.dump_tokens:
  pl=dump_tokens(a.base_url,a.model,a.dump_tokens,a.timeout,a.max_tokens);fail=[e['id'] for e in pl['entries'] if not e['ok']]
  r=make_result('integrity',[check('dump_tokens',not fail,detail=f'{len(pl["entries"])}개 저장 실패={fail}')],{'path':a.dump_tokens,'entries':len(pl['entries'])},f'{len(pl["entries"])}개 저장',0.0)
 else:r=run_integrity_axis(a.base_url,a.model,a.timeout,a.max_tokens)
 print(json.dumps(r,ensure_ascii=False,indent=2) if a.json else f"[{r['status']}] {r['summary']}")
 return 0 if r['status']=='PASS' else 1
if __name__=='__main__':sys.exit(main())
