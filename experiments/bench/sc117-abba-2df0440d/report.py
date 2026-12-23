from results import *
import shutil,zipfile
out=base.parents[1]/'dist'/('sc117-'+base.name.rsplit('-',1)[1])
out.mkdir(exist_ok=True)
assert len(samples)==36
def gain(v,measure,s=None,t=None):
    return compare(agg(select(v,s,t)),agg(select('m2',s,t)))[measure]
def save(v,s=None,t=None):
    return (agg(select(v,s,t))['wall']-agg(select('m2',s,t))['wall'])/1000
def direction(value,plus,minus):return (plus if value>=0 else minus)+f' {abs(value):.1f}%'
finding=f"""跑完同一组 6 个请求，m2max 相对已安装的 m1 发布版{direction(-gain('m1','wall'),'节省','多用')} 时间，相对已合入 #198 的上游{direction(-gain('up','wall'),'节省','多用')} 时间。与合并基线 8f16763d 相比，预填充吞吐{direction(gain('up','prefill_tps'),'提高','降低')}，解码吞吐{direction(gain('up','decode_tps'),'提高','降低')}。"""
notes=(base/'observations.txt').read_text() if (base/'observations.txt').exists() else ''
text=(base/'template.html').read_text().replace('__FINDING__',finding+'</p><p>'+notes).replace('__DATA__',json.dumps(samples,separators=(',',':')))
(out/'index.html').write_text(text)
shutil.copyfile(base/'samples.csv',out/'samples.csv')
with zipfile.ZipFile(out/'records.zip','w',zipfile.ZIP_DEFLATED) as z:
    for fn in ['run.py','results.py','check.py','bench.log','samples.csv','report.py','template.html','check-view.js','observations.txt','upstream-build.log']:
        if (base/fn).exists():z.write(base/fn,fn)
    for f in [*base.glob('*.jsonl'),*base.glob('*.server.log'),*base.glob('[1-6]-*.json')]:
        z.write(f,f.name)
    z.write(next((base/'data/models/.resolved').glob('*/model.json')),'model.json')
print(out,finding)
