from pathlib import Path
import json,os,sys,signal,hashlib,socket,subprocess,time,secrets,http.client
root=Path(__file__).resolve().parents[2]
d=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from dev.benchmarks.serving import clients
installed=Path.home()/'.local/bin/splash-m2'
stage=d/'splash-1.8.1-m2max-arm64-macos26'
model=json.loads(next((Path.home()/'Library/Application Support/Splash/models/.resolved').glob('d59f*/model.json')).read_text())['sources']
name='local/qwen4'
def status(port):
 c=http.client.HTTPConnection('127.0.0.1',port,timeout=5)
 try:
  c.request('GET','/status',headers=clients.HEADERS)
  r=c.getresponse()
  doc=json.loads(r.read())
  return doc if r.status==200 else {}
 finally:c.close()
def serve(label):
 with socket.socket() as s:
  s.bind(('127.0.0.1',0))
  port=s.getsockname()[1]
 variant=label.split('-')[0]
 client=[str(installed)] if variant in ['old','installed'] else [str(stage/'python/bin/python3'),'-s','-u',str(stage/'install/launcher.py')]
 log=d/f'{label}.server.log'
 env=dict(os.environ,SPLASH_DATA_DIR=str(d/('data-'+variant)),PYTHONDONTWRITEBYTECODE='1',SPLASH_API_KEY=secrets.token_hex(16))
 env.pop('PYTHONPATH',None)
 clients.HEADERS['Authorization']='Bearer '+env['SPLASH_API_KEY']
 args=client+['serve','--model',name,'--model-dir',model['target']['repo'],'--draft-model',model['draft']['repo'],'--language-only','--offline','--host','127.0.0.1','--port',str(port),'--no-webui','--max-context','8192','--max-cache-disk','0','--kv-format','int8','--weights','auto','--verify-rows','auto']
 print(label,'starting',time.strftime('%H:%M:%S'),flush=True)
 with log.open('w') as out:
  p=subprocess.Popen(args,cwd=d,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   deadline=time.monotonic()+180
   while time.monotonic()<deadline:
    if p.poll() is not None: raise RuntimeError(log.read_text()[-1700:])
    try:
     if status(port).get('ready'):break
    except (OSError,ValueError,http.client.HTTPException):pass
    time.sleep(0.35)
   else: raise RuntimeError(log.read_text()[-1300:])
   print(label,'ready',time.strftime('%H:%M:%S'),flush=True)
   sizes=[(128,24),(512,192),(2048,192),(4096,192)] if variant!='installed' else [(256,48)]
   for i,(size,limit) in enumerate(sizes):
    before=status(port)
    msg=clients.serve1_messages(size,i)
    if i==1: msg=[dict(role='user',content='Coding exercise. Write complete Python code for an iterative merge sort with unit tests, comments, and examples.\n'+'# Include edge case tests and an explanation.\n'*43)]
    if i==2: msg[0]['content']=msg[0]['content'].split('Ignore the log.')[0]+'Ignore the log. Write a detailed tutorial on implementing a B-tree and its balancing rules.'
    body=dict(model=name,messages=msg,max_tokens=limit,temperature=0,seed=42,reasoning_effort='low',stream=True,stream_options={'include_usage':True})
    st=clients.Stream(port,json.dumps(body),timeout=120)
    if not st.ok or not st.began:raise RuntimeError((st.status,st.error_body))
    after=status(port)
    def delta(k):
     return after['model_timing'][k]['total_gpu_ms']-before['model_timing'][k]['total_gpu_ms']
    n=st.usage['completion_tokens']
    steps=after['scheduler']['decode_batches']-before['scheduler']['decode_batches']
    r=dict(label=label,case=i,prompt=st.usage['prompt_tokens'],cached=st.usage.get('prompt_tokens_details',{}).get('cached_tokens'),output=n,wall=round(st.ended-st.sent,4),ttft=round(st.began-st.sent,4),decode_tps=round((n-1)/(st.ended-st.began),3),prefill_ms=round(delta('prefill'),3),decode_ms=round(delta('decode'),3),steps=steps,sha=hashlib.sha256(''.join(st.reasoning+st.text).encode()).hexdigest()[:16])
    print(json.dumps(r),flush=True)
    if n!=limit:raise ValueError(r)
  finally:
   if p.poll() is None:
    p.send_signal(signal.SIGINT)
    try:p.wait(45)
    except subprocess.TimeoutExpired:
     p.terminate()
     p.wait(20)
   print(label,'stopped',p.returncode,flush=True)
for label in sys.argv[1:]:serve(label)
