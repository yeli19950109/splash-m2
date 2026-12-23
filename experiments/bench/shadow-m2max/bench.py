import os,time,sys,subprocess,json,http.client,socket,hashlib
from pathlib import Path
root=Path.cwd()
a=root/'build/shadow-m2max/before'
model=next(Path('/Users/USER/mac/splash-m2/install/models/.resolved').iterdir())
name='OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF'
code=''.join(Path('dev/benchmarks/chat_prompts.py').read_text().splitlines(True)[99:148])
snippet=''.join(Path('dev/benchmarks/chat_prompts.py').read_text().splitlines(True)[99:132])
prompts=[
 ('json','Return a JSON object with a single key "content" containing this code exactly. JSON only, no markdown.\n\n'+code,512),
 ('diff','Rename every tokenizer parameter and its uses to encoder. Output only a unified diff with at least 8 lines of context around each change.\n\n'+code,512),
 ('copy','Repeat this Python code exactly, without any explanation.\n\n'+code,512),
 ('explain','Explain in English what this code does, function by function. Do not copy the code.\n\n'+code,192),
 ('prose','Write a detailed, multi-paragraph essay about the history of the Roman Empire.',192),
 ('edit','Give a unified diff renaming the function render_text to format_chat, include the whole file as context. No explanation.\n\n'+snippet,512),
 ('short','Output JSON only, one object with key "source" and value the following code including line breaks. No markdown.\n\n'+snippet,512),
]
def run(seq,arm,mode):
 seq += 1
 tree=a if arm=='A' else root
 with socket.socket() as s:
    s.bind(('127.0.0.1',0));port=s.getsockname()[1]
 log=Path('/Users/USER/mac/splash-m2/build/shadow-m2max/%s-%s%s.log'%(mode,seq,arm))
 cmd=[sys.executable,'-m','server.server',str(model),'--host','127.0.0.1','--no-webui','--model',name,'--port',str(port),'--binary','build/splash','--max-concurrent-requests','1','--max-context','4096','--kv-format','int8','--weights','auto','--max-cache-disk','0','--ple-memory','233M','--verify-rows',mode]
 def query(msg=None,limit=0):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=100)
    try:
        if msg:
            body={'model':name,'messages':[{'role':'user','content':msg}],'reasoning_effort':'none','temperature':0,'seed':42,'max_tokens':limit}
            c.request('POST','/v1/chat/completions',json.dumps(body),{'Content-Type':'application/json'})
        else:c.request('GET','/ready')
        r=c.getresponse(); data=r.read()
        if r.status!=200:raise RuntimeError(data[:512])
        return json.loads(data)
    finally:c.close()
 with log.open('w') as out:
    p=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=tree,env={**os.environ,'HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'})
    try:
        for _ in range(180):
            if p.poll()!=None: raise RuntimeError(log.read_text()[-1300:])
            try:query();break
            except Exception:time.sleep(1)
        else:raise RuntimeError('not ready')
        query('Say hi.',8)
        for task,msg,limit in [prompts[i] for i in (0,1,6,4)] if mode=='auto' else prompts[:2]:
            start=time.perf_counter();reply=query(msg,limit);wall=time.perf_counter()-start
            text=reply['choices'][0]['message']['content']
            record=dict(mode=mode,seq=seq,arm=arm,task=task,wall=wall,sha=hashlib.sha256(text.encode()).hexdigest()[:12],**reply['timings'])
            if task in ['json','short']:
                try:record['correct']=next(iter(json.loads(text).values())).strip()==(code if task=='json' else snippet).strip()
                except:record['correct']=False
            print(json.dumps(record),flush=True)
            Path('/Users/USER/mac/splash-m2/build/shadow-m2max/%s-%s%s-%s.txt'%(mode,seq,arm,task)).write_text(text)
    finally:
        if p.poll()==None:p.terminate()
        p.wait(timeout=60)
for mode,order in [('auto','ABBA'),('all','AB')]:
    for i,arm in enumerate(order):
        for _ in range(90):
            if subprocess.run(['pgrep','-x','decode-profile|gguf-moe|splash|splash-engine'],stdout=subprocess.DEVNULL).returncode==1:break
            time.sleep(2)
        else: raise RuntimeError('GPU occupied')
        run(i,arm,mode)
