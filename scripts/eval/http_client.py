import json,socket,time,urllib.error,urllib.request
def root_url(base):
 u=base.rstrip('/');return u[:-3] if u.endswith('/v1') else u
class HTTPResult:
 def __init__(self,status=None,headers=None,body=b'',data=None,error=None,elapsed_ms=0.0):
  self.status,self.body,self.data,self.error,self.elapsed_ms=status,body,data,error,elapsed_ms
  self.headers={k.lower():v for k,v in dict(headers or {}).items()}
 @property
 def ok(self):return self.status is not None and 200<=self.status<300 and not self.error
 def text(self):return self.body.decode('utf-8',errors='replace') if isinstance(self.body,bytes) else str(self.body or '')
class EvalClient:
 def __init__(self,base_url,timeout=180.0):
  self.base_url=base_url.rstrip('/');self.root=root_url(base_url);self.timeout=float(timeout)
 def url(self,path):
  path=path if path.startswith('/') else '/'+path
  if path.startswith('/v1/') and self.root!=self.base_url:return self.root+path
  return self.base_url if path=='/' else self.base_url+path
 def root_endpoint(self,path):return self.root+'/'+path.lstrip('/')
 def request(self,method,path,body=None,headers=None,timeout=None,url=None):
  h={'Accept':'application/json'};h.update(headers or {});data=None
  if body is not None:
   data=bytes(body) if isinstance(body,(bytes,bytearray)) else body.encode() if isinstance(body,str) else json.dumps(body,ensure_ascii=False).encode()
   h.setdefault('Content-Type','application/json')
  req=urllib.request.Request(url or self.url(path),data=data,headers=h,method=method);t=time.perf_counter()
  try:
   with urllib.request.urlopen(req,timeout=timeout or self.timeout) as r:
    raw=r.read();ms=(time.perf_counter()-t)*1000
    try:parsed=json.loads(raw.decode()) if raw else None
    except ValueError:parsed=None
    return HTTPResult(r.status,r.headers,raw,parsed,None,ms)
  except urllib.error.HTTPError as e:
   try:raw=e.read()
   except Exception:raw=b''
   ms=(time.perf_counter()-t)*1000;parsed=None
   if raw:
    try:parsed=json.loads(raw.decode(errors='replace'))
    except ValueError:parsed=None
   return HTTPResult(e.code,getattr(e,'headers',None),raw,parsed,f'HTTP {e.code}',ms)
  except (urllib.error.URLError,socket.timeout,TimeoutError,OSError) as e:
   ms=(time.perf_counter()-t)*1000;reason=getattr(e,'reason',e)
   err='timeout' if isinstance(e,(socket.timeout,TimeoutError)) or 'timed out' in str(reason).lower() else f'{type(e).__name__}: {reason}'
   return HTTPResult(None,None,b'',None,err,ms)
 def options(self,path='/v1/chat/completions',timeout=30.0):return self.request('OPTIONS',path,timeout=timeout)
 def get_health(self,timeout=30.0):return self.request('GET','/health',timeout=timeout,url=self.root_endpoint('/health'))
 def post_json(self,path,body,timeout=None):return self.request('POST',path,body=body,timeout=timeout)
 def get_models(self,timeout=30.0):
  r=self.request('GET','/v1/models',timeout=timeout);e=r.data.get('data') if r.ok and isinstance(r.data,dict) else None
  return [x.get('id') for x in e if isinstance(x,dict) and isinstance(x.get('id'),str)] if isinstance(e,list) else []
 def chat(self,messages,model,stream=False,timeout=None,**params):
  body={'model':model,'messages':messages,**params}
  return self.stream_chat(body,timeout=timeout) if stream else self._chat(body,timeout=timeout)
 def _chat(self,body,timeout=None):
  r=self.post_json('/v1/chat/completions',body,timeout=timeout)
  o={'ok':r.ok,'status':r.status,'error':r.error,'content':'','reasoning_content':'','tool_calls':[],'finish_reason':None,'usage':{},'elapsed_ms':r.elapsed_ms,'ttft_ms':r.elapsed_ms if r.ok else None,'decode_tps':None,'has_event_lines':False,'done_seen':False,'raw':r.data,'text':r.text(),'ds_sm86':r.data.get('ds_sm86') if isinstance(r.data,dict) and isinstance(r.data.get('ds_sm86'),dict) else {}}
  if not r.ok or not isinstance(r.data,dict):return o
  u=r.data.get('usage') if isinstance(r.data.get('usage'),dict) else {};o['usage']=u;ch=r.data.get('choices')
  if isinstance(ch,list) and ch:
   c=ch[0] or {};o['finish_reason']=c.get('finish_reason');m=c.get('message') if isinstance(c.get('message'),dict) else {}
   o['content'],o['reasoning_content']=m.get('content') or '',m.get('reasoning_content') or ''
   for i,call in enumerate(m.get('tool_calls') or []):
    if not isinstance(call,dict):continue
    fn=call.get('function') if isinstance(call.get('function'),dict) else {}
    o['tool_calls'].append({'index':call.get('index',i),'id':call.get('id') or f'call_{i}','type':call.get('type') or 'function','function':{'name':fn.get('name') or '','arguments':fn.get('arguments') or ''}})
  tok=u.get('completion_tokens')
  if isinstance(tok,int) and tok>0 and r.elapsed_ms>0:o['decode_tps']=tok/(r.elapsed_ms/1000)
  return o
 def stream_chat(self,body,timeout=None):
  body=dict(body,stream=True);body.setdefault('stream_options',{'include_usage':True})
  req=urllib.request.Request(self.url('/v1/chat/completions'),data=json.dumps(body,ensure_ascii=False).encode(),method='POST',headers={'Content-Type':'application/json','Accept':'text/event-stream'})
  t=time.perf_counter();first=last=None;content,reasoning,usage,finish,calls,ev,done,status,error,raw_err,server_stats=[], [], {}, None, {}, False, False, None, None, '', {}
  try:
   with urllib.request.urlopen(req,timeout=timeout or self.timeout) as r:
    status=r.status
    for raw in r:
     line=raw.decode('utf-8',errors='replace').rstrip('\r\n')
     if not line:continue
     if line.startswith('event:'):ev=True;continue
     if not line.startswith('data:'):continue
     p=line[5:].strip()
     if p=='[DONE]':done=True;break
     try:chunk=json.loads(p)
     except ValueError:continue
     now=time.perf_counter()
     if chunk.get('error') is not None:
      err_obj=chunk.get('error')
      error=str(err_obj.get('message') or err_obj) if isinstance(err_obj,dict) else str(err_obj)
      raw_err=p
      continue
     if isinstance(chunk.get('usage'),dict):usage=chunk['usage']
     if isinstance(chunk.get('ds_sm86'),dict):server_stats=chunk['ds_sm86']
     ch=chunk.get('choices')
     if not isinstance(ch,list) or not ch:continue
     c=ch[0] or {}
     if c.get('finish_reason'):finish=c['finish_reason']
     d=c.get('delta') if isinstance(c.get('delta'),dict) else {};piece=''
     if d.get('reasoning_content'):piece+=d['reasoning_content'];reasoning.append(d['reasoning_content'])
     if d.get('content'):piece+=d['content'];content.append(d['content'])
     if piece:
      if first is None:first=now
      last=now
     for call in d.get('tool_calls') or []:
      if not isinstance(call,dict):continue
      idx=call.get('index',0);e=calls.setdefault(idx,{'index':idx,'id':'','type':'function','function':{'name':'','arguments':''}})
      if call.get('id'):e['id']=call['id']
      if call.get('type'):e['type']=call['type']
      fn=call.get('function') if isinstance(call.get('function'),dict) else {}
      if fn.get('name'):e['function']['name']+=fn['name']
      if fn.get('arguments'):e['function']['arguments']+=fn['arguments']
      if first is None:first=now
      last=now
  except urllib.error.HTTPError as e:
   status,error=e.code,f'HTTP {e.code}'
   try:raw_err=e.read().decode(errors='replace')
   except Exception:raw_err=''
  except (urllib.error.URLError,socket.timeout,TimeoutError,OSError) as e:
   reason=getattr(e,'reason',e);error='timeout' if isinstance(e,(socket.timeout,TimeoutError)) or 'timed out' in str(reason).lower() else f'{type(e).__name__}: {reason}'
  total=(time.perf_counter()-t)*1000;ttft=(first-t)*1000 if first is not None else None;dms=(last-first)*1000 if first is not None and last is not None and last>first else None
  comp=usage.get('completion_tokens') if isinstance(usage,dict) else None
  if not isinstance(comp,int):comp=len(content)+len(reasoning)
  tps=None
  if dms and dms>0 and comp and comp>1:tps=(comp-1)/(dms/1000)
  elif comp and total>0:tps=comp/(total/1000)
  return {'ok':status is not None and 200<=status<300 and not error,'status':status,'error':error,'content':''.join(content),'reasoning_content':''.join(reasoning),'tool_calls':[calls[i] for i in sorted(calls)],'finish_reason':finish,'usage':usage,'elapsed_ms':total,'ttft_ms':ttft,'decode_tps':tps,'has_event_lines':ev,'done_seen':done,'raw_error':raw_err,'ds_sm86':server_stats}
