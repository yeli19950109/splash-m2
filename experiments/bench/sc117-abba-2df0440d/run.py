from pathlib import Path
import os,sys,json,hashlib,time,signal,socket,secrets,subprocess,http.client,shutil
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parents[1]))
from dev.benchmarks.serving import clients
model="SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
hub=Path.home()/'.cache/huggingface/hub'
target=hub/'models--SC117--Qwen4-35B-A3B-abliterated-UD-GGUF/snapshots/4506910f25535c114bb2139213518677e6c1335e/UD-Q4_K_XL'
draft=hub/'models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe'
assert len(list(target.glob('*.gguf')))==2 and (draft/'model.safetensors').exists()
support=Path.home()/'Library/Application Support'
paths={'m1':support/'Splash-M1/current','m2':support/'Splash-M2/current','up':d/'up-release'}
ids={'m1':'4d7c15be','m2':'2df0440d','up':'8f16763d'}
args=['serve','--model',model,'--model-dir',str(target),'--draft-model',str(draft),'--language-only','--offline','--host','127.0.0.1','--no-webui','--max-context','32768','--max-concurrent-requests','1','--max-cache-disk','0','--kv-format','int8','--weights','auto','--verify-rows','auto','--activations','bf16','--state-format','fp32']
def stamp(*s):print(time.strftime('%T'),*s,flush=True)
def status(port):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=8)
    try:
        c.request('GET','/status',headers=clients.HEADERS)
        r=c.getresponse()
        return json.loads(r.read()) if r.status==200 else {}
    finally:c.close()
def case(size,task):
    msg=clients.serve1_messages(size,{'warm':4,'series':1,'code':2}[task])
    if task=='code':
        msg[0]['content']=msg[0]['content'].split('Ignore the log.')[0]+'Ignore the log. Implement a production-quality LRU cache in Python with type hints, docstrings, complexity analysis, unit tests, and usage examples. Include the complete code and tests.'
    return dict(model=model,messages=msg,max_tokens=64 if task=='warm' else 256,temperature=0,seed=42,stream=True,stream_options={'include_usage':True},chat_template_kwargs={'enable_thinking':False})
def measure(label,port,size,task):
    data=json.dumps(case(size,task))
    before=clients.wait_idle(port,0.45)
    st=clients.Stream(port,data,timeout=180)
    if not st.ok or not st.began:raise RuntimeError((st.status,st.error_body))
    after=clients.wait_idle(port,0)
    (d/f'{label}-{size}-{task}.json').write_text(json.dumps(dict(before=before,after=after,usage=st.usage,metrics=st.metrics),indent=2))
    n=st.usage['completion_tokens']
    def delta(k,group='metrics'):return after[group][k]-before[group][k]
    def gpu(k):return after['model_timing'][k]['total_gpu_ms']-before['model_timing'][k]['total_gpu_ms']
    steps=delta('decode_batches','scheduler')
    drafted=delta('drafted_tokens')
    pref=delta('prefill_input_tokens')
    pw=delta('prefill_wall_ms')
    dw=delta('decode_wall_ms')
    r=dict(label=label,size=size,task=task,prompt=st.usage['prompt_tokens'],cached=st.usage.get('prompt_tokens_details',{}).get('cached_tokens'),output=n,
        wall=(st.ended-st.sent)*1000,ttft=(st.began-st.sent)*1000,decode_tps=(n-1)/(st.ended-st.began),prefill_tps=pref*1000/pw,prefill_tokens=pref,prefill_ms=pw,decode_ms=dw,
        prefill_gpu=gpu('prefill'),decode_gpu=gpu('decode'),step_ms=gpu('decode')/steps,steps=steps,drafted=drafted,accepted=delta('accepted_draft_tokens'),tokens_step=(n-1)/steps,
        thermal=after['thermal_state'],pressure=after['memory_pressure'],prompt_hash=hashlib.sha256(data.encode()).hexdigest()[:16],sha=hashlib.sha256(''.join(st.reasoning+st.text).encode()).hexdigest()[:16])
    stamp(label,task,size,'tokens',r['prompt'],n,'cache',r['cached'],'prefill %.1f decode %.1f wall %.2fs'%(r['prefill_tps'],r['decode_tps'],r['wall']/1000),r['thermal'])
    with (d/(label+'.jsonl')).open('a') as out:print(json.dumps(r),file=out)
    if n!=case(size,task)['max_tokens'] or r['cached'] or abs(pref-r['prompt'])>1: raise ValueError(r)
def serve(label):
    v=label.split('-')[1]
    path=paths[v]
    release=json.loads((path/'release.json').read_text())
    assert release['commit'].startswith(ids[v])
    cmd=[str(path/'python/bin/python3'),'-s','-u',str(path/'install/launcher.py')] if v=='up' else [shutil.which('splash-'+v)]
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    env={k:x for k,x in os.environ.items() if not k.startswith(('SPLASH_','MTL_','PYTHON','HF_'))}
    env.update(SPLASH_DATA_DIR=str(d/'data'),SPLASH_API_KEY=secrets.token_hex(16),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',PYTHONNOUSERSITE='1')
    clients.HEADERS['Authorization']='Bearer '+env['SPLASH_API_KEY']
    log=d/f'{label}.server.log'
    assert not (d/(label+'.jsonl')).exists()
    stamp(label,'starting',release)
    with log.open('w') as out:
        start=time.monotonic()
        p=subprocess.Popen(cmd+args+['--port',str(port)],cwd=d,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while time.monotonic()-start<420:
                if p.poll()!=None:raise RuntimeError(log.read_text()[-1300:])
                try:
                    if status(port).get('ready'):break
                except (OSError,ValueError,http.client.HTTPException):pass
                time.sleep(.4)
            else:raise RuntimeError(log.read_text()[-1300:])
            stamp(label,'ready after',round(time.monotonic()-start,1),'s')
            measure(label,port,1024,'warm')
            for size,task in [(512,'series'),(4096,'code'),(16384,'series'),(512,'code'),(4096,'series'),(16384,'code')]:
                measure(label,port,size,task)
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:p.wait(45)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    p.wait(20)
            stamp(label,'stopped',p.returncode)
for label in sys.argv[1:]:serve(label)
