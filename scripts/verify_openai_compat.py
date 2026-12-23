import json
import urllib.request
import urllib.error
import traceback

URL = 'http://127.0.0.1:18096/v1/chat/completions'
TOOLS = [{"type":"function","function":{"name":"get_weather","description":"도시의 오늘 날씨 조회","parameters":{"type":"object","properties":{"city":{"type":"string","description":"도시 이름"}},"required":["city"]}}}]
FAILURES = []

def req(body):
    request = urllib.request.Request(URL, data=json.dumps(body, ensure_ascii=False).encode(), headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=330) as response:
            return response.read().decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: {e.read().decode()}') from e

def chat(messages, **kwargs):
    return json.loads(req({'model':'muse-glimmer-1.5','messages':messages, **kwargs}))

def run(name, fn):
    print('\n###', name, flush=True)
    try:
        fn()
        print('PASS', name, flush=True)
    except Exception:
        traceback.print_exc()
        FAILURES.append(name)
        print('FAIL', name, flush=True)

def options():
    with urllib.request.urlopen(urllib.request.Request(URL, method='OPTIONS'), timeout=10) as r:
        print('status', r.status, 'headers', dict(r.headers), flush=True)
        assert r.status == 204 and r.headers.get('Access-Control-Allow-Origin') == '*'

def limit():
    a = chat([{'role':'user','content':'파이썬의 GIL을 3문단으로 자세히 설명해줘'}], reasoning_effort='none')
    print('기본:', json.dumps(a, ensure_ascii=False), flush=True)
    assert a['usage']['completion_tokens'] > 100 and a['choices'][0]['finish_reason'] == 'stop'
    b = chat([{'role':'user','content':'파이썬의 GIL을 자세히 설명해줘'}], reasoning_effort='none', max_tokens=10)
    print('제한:', json.dumps(b, ensure_ascii=False), flush=True)
    assert b['choices'][0]['finish_reason'] == 'length'

def stop():
    a = chat([{'role':'user','content':'1, 2, 3, 4, 5를 순서대로 적어줘'}], reasoning_effort='none', stop=['3'])
    print(json.dumps(a, ensure_ascii=False), flush=True)
    assert '3' not in a['choices'][0]['message']['content'] and a['choices'][0]['finish_reason'] == 'stop'
    raw = req({'messages':[{'role':'user','content':'1, 2, 3, 4, 5를 순서대로 적어줘'}], 'reasoning_effort':'none', 'stop':['3'], 'stream':True})
    print('스트리밍:', raw, flush=True)
    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: ') and line[6:] != '[DONE]']
    text = ''.join(c['choices'][0]['delta'].get('content','') for c in chunks if c['choices'])
    assert '3' not in text and chunks[-1]['choices'][0]['finish_reason'] == 'stop'

def tools(stream):
    messages = [{'role':'user','content':'서울 오늘 날씨 알려줘'}]
    raw = req({'model':'muse-glimmer-1.5','messages':messages,'tools':TOOLS,'tool_choice':'auto','reasoning_effort':'low','max_tokens':800,'stream':stream,'stream_options':{'include_usage':True}})
    print('1턴 원문:', raw, flush=True)
    if stream:
        chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: ') and line[6:] != '[DONE]']
        assert not any(line.startswith('event:') for line in raw.splitlines())
        calls = {}
        msg = {'role':'assistant','content':None}
        finish = None
        for chunk in chunks:
            if chunk['choices']:
                choice = chunk['choices'][0]
                finish = choice.get('finish_reason') or finish
                delta = choice.get('delta', {})
                if delta.get('reasoning_content'): msg['reasoning_content'] = msg.get('reasoning_content','') + delta['reasoning_content']
                if delta.get('content'): msg['content'] = (msg['content'] or '') + delta['content']
                for call in delta.get('tool_calls', []): calls[call['index']] = {k:v for k,v in call.items() if k != 'index'}
        msg['tool_calls'] = [calls[i] for i in sorted(calls)]
    else:
        response = json.loads(raw)
        msg = response['choices'][0]['message']
        finish = response['choices'][0]['finish_reason']
    assert finish == 'tool_calls', (finish, msg)
    call = msg['tool_calls'][0]
    assert call['function']['name'] == 'get_weather'
    assert '서울' in json.dumps(json.loads(call['function']['arguments']), ensure_ascii=False)
    messages.extend([msg, {'role':'tool','tool_call_id':call['id'],'content':'서울 맑음 22도'}])
    raw2 = req({'model':'muse-glimmer-1.5','messages':messages,'tools':TOOLS,'reasoning_effort':'low','max_tokens':800,'stream':stream})
    print('2턴 원문:', raw2, flush=True)
    if stream:
        chunks = [json.loads(line[6:]) for line in raw2.splitlines() if line.startswith('data: ') and line[6:] != '[DONE]']
        answer = ''.join(c['choices'][0]['delta'].get('content','') for c in chunks if c['choices'])
        finish = next((c['choices'][0]['finish_reason'] for c in reversed(chunks) if c['choices'] and c['choices'][0]['finish_reason']), None)
    else:
        result = json.loads(raw2); answer = result['choices'][0]['message']['content']; finish = result['choices'][0]['finish_reason']
    assert '22' in answer and finish == 'stop', (answer, finish)

def developer():
    a = chat([{'role':'developer','content':'간결하게 답하라.'},{'role':'user','content':'안녕이라고 말해줘'}], reasoning_effort='xhigh', max_tokens=-1)
    print(json.dumps(a, ensure_ascii=False), flush=True)
    assert a['choices'][0]['message']['content'] and a['choices'][0]['finish_reason'] == 'stop'

run('OPTIONS', options)
run('기본 토큰과 길이', limit)
run('중단 문자열', stop)
run('도구 비스트리밍', lambda: tools(False))
run('도구 스트리밍', lambda: tools(True))
run('developer xhigh -1', developer)
if FAILURES:
    raise SystemExit('실패 항목: ' + ', '.join(FAILURES))
