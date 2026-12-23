from analyze import *
import zipfile
def joined(mode):
    recs=[]
    for name in sorted({p['kernel'] for p in pipes if p['mode']==mode}):
        cols={}
        for m in 'OS':
            hits=[p for p in pipes if p['mode']==mode and p['model']==m and p['kernel']==name]
            cols[m]=[mean(p[k] for p in hits) if hits else None for k in ['count','fused_us','fused_ms']]+[len(hits)]
        a,b=cols['O'][2],cols['S'][2]
        recs.append((name,*cols['O'],*cols['S'],(b-a if a!=None and b!=None else None)))
    return sorted(recs,key=lambda x:-max(x[3] or 0,x[7] or 0))
modes=[('long','32K · Python · 自适应'),('draft','2K · 聊天 · 固定 8 行'),('plain','2K · 聊天 · 单行')]
modes=[(k,v) for k,v in modes if all(subset(k,m) for m in 'OS')]
def compare(mode):
    a,b=[agg(mode,m) for m in 'OS']
    def pair(label,x,y,dec=2):
        return f'<tr><td>{label}</td><td>{x:,.{dec}f}</td><td>{y:,.{dec}f}</td><td>{(y/x-1)*100:+.2f}%</td></tr>'
    def metric(k,t,dec=2):return pair(t,a[k],b[k],dec)
    ls=[]
    if mode=='long' and 'first_tpc' in a and 'first_tpc' in b:
        for r in (a,b):r['first_rate']=128000/r['first_inner_wall_ms'];r['firstmean']=r['first_inner_wall_ms']/r['first_answer_cycles'];r['first_tpc']=128/r['first_answer_cycles'];r['first_rows']=sum(x['first_rows']*x['first_answer_cycles'] for x in subset(mode,'O' if r is a else 'S'))/sum(x['first_answer_cycles'] for x in subset(mode,'O' if r is a else 'S'))
        ls+=[metric('first_rate','首条 128 token · 内部解码 tok/s'),metric('first_answer_cycles','首条 · 周期数'),metric('first_tpc','首条 · 输出 token/周期',3),metric('firstmean','首条 · 内部耗时 ms/周期'),metric('first_rows','首条 · 验证行数/周期'),metric('first_inner_wall_ms','首条 · 解码合计 ms')]
    for k,t in [('prefill_ms','预填充 GPU 时间 ms'),('prefill_tps','预填充 GPU tok/s'),('wall_tps','全程 · 解码墙钟 tok/s'),('median_gpu_ms','全程 · GPU 周期中位数 ms'),('mean_gpu_ms','全程 · GPU 周期均值 ms'),('tokens_per_cycle','全程 · 输出 token/周期'),('output_tokens','全程 · 每次运行输出 token'),('census_rows','Census · 每轮验证行数'),('distinct_experts','Census · 每层不同路由专家数')]:
        ls.append(metric(k,t,3 if k=='tokens_per_cycle' else 2))
    return ''.join(ls)
def report(mode,title):
    rows=''
    for r in sorted([r for r in runs if r['mode']==mode], key=lambda r:r['run']):
        x=r.get('first_inner_tps')
        rows+=f"<tr><td>{r['run']} · {r['model']}</td><td>{r['prefill_ms']/1000:.3f}</td><td>{r['median_gpu_ms']:.2f}</td><td>{r['output_tokens']}</td><td>{r['wall_tps']:.2f}</td><td>{'—' if not x else f'{x:.2f}'}</td><td><code>{r['digest']}</code></td></tr>"
    top=max(max(r[3] or 0,r[7] or 0) for r in joined(mode))
    tbl=''
    for n,oc,ou,ot,on,sc,su,st,sn,delta in joined(mode):
        def amount(x,cls):
            if x==None:return '<td>—</td>'
            return f'<td class="{cls}" style="--w:{x/top*100:.2f}%">{x:.3f}</td>'
        def ew(c,u,n):
            if not n:return '<td>—</td><td>—</td>'
            return f'<td>{c:g}{" *" if n==1 else ""}</td><td>{u:.2f}</td>'
        diff='—' if delta==None else f'{delta:+.3f}'
        tbl+=f'<tr data-dist="{abs(delta or 0):.5f}" data-cost="{max(ot or 0,st or 0):.5f}"><td><code>{n}</code></td>'+ew(oc,ou,on)+amount(ot,'o')+ew(sc,su,sn)+amount(st,'s')+f'<td>{diff}</td></tr>'
    subtitle='32,822 个输入 token · 自适应验证 · 每次 48 周期 · 输出上限 128，达到上限后重启同一提示。' if mode=='long' else '2,048 个输入 token · 每次 64 周期 · 内置 chat 提示 · 输出上限 2,048。'
    notes={
    'plain':'OpenUncensored 的 40 层 Gate/Up 使用 paired 内核，SC117 全部走通用内核。SC117 的 Down 投影略慢，而 HyperLow 与上投影较快。两套权重差异不只在 MoE。',
    'draft':'固定 8 行验证时，两边都走通用 Gate/Up。两个模型的 GPU 周期中位数几乎相同，SC117 在 64 轮中输出 180 个 token，OpenUncensored 输出 141 个。此处的 token/周期含锚点，不能直接当作草稿接受率。',
    'long':'首条 128 token 与全程 48 轮分开统计。census 使用计时完成后额外捕获的 8 轮，采样位置和树宽随模型而变。比较单个内核时，可切到固定 8 行的 2K 对照。'}
    return f"""<section id="{mode}"><h2>{title}</h2><p>{subtitle}{notes[mode]}</p>
<div class="box"><table><thead><tr><th>指标</th><th class="o">O · OpenUncensored</th><th class="s">S · SC117</th><th>S 相对 O</th></tr></thead><tbody>{compare(mode)}</tbody></table></div>
<h3>分次结果</h3><div class="box"><table><thead><tr><th>顺序</th><th>预填充 s</th><th>GPU 中位 ms</th><th>输出 token</th><th>墙钟 tok/s</th><th>首条 tok/s</th><th>输出摘要</th></tr></thead><tbody>{rows}</tbody></table></div>
<h3>内核对比</h3><p>各列为两次运行中位统计的均值。条形表示每周期毫秒数。差值为 S 减 O，负值代表 SC117 用时较少。星号表示只有一次运行列出此内核。缺项表示报告未列出，不能按零耗时解读。</p>
<div class="controls"><input type="search" placeholder="按内核名筛选，如 moe 或 q8" aria-label="内核名称"><select aria-label="排序方式"><option value="cost">按耗时排序</option><option value="dist">按差值绝对值排序</option></select></div>
<div class="box kernels"><table><thead><tr><th>Pipeline</th><th>O 次数</th><th>O μs/次</th><th class="o">O ms/周期</th><th>S 次数</th><th>S μs/次</th><th class="s">S ms/周期</th><th>差值 ms</th></tr></thead><tbody>{tbl}</tbody></table></div></section>"""
def html():
    intro="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4-35B-A3B · M2 Max 实测</title>
<style>
*{box-sizing:border-box}body{font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;background:#f4f6f6;color:#192837;margin:0}
main{max-width:1190px;padding:32px 24px 50px;margin:auto}header{border-top:4px solid #182d40;padding:24px 0 10px}
.eyebrow{font:600 12px/1.5 ui-monospace,monospace;letter-spacing:.07em;color:#496074}h1{font-size:clamp(25px,4vw,39px);line-height:1.25;letter-spacing:-.035em;margin:.35em 0}
p{color:#475967;margin:.55em 0 1em}h2{font-size:23px;margin:1em 0 .2em}h3{margin:24px 0 9px;font-size:17px}
nav,.controls{display:flex;flex-wrap:wrap;gap:8px}nav{border-bottom:1px solid #c9d5d9;padding-bottom:13px}
button,select,input{font:inherit;color:inherit;background:white;border:1px solid #b6c6cd;border-radius:7px;padding:7px 13px}
button,select{cursor:pointer}button[aria-pressed=true]{background:#182d40;color:white;border-color:#182d40}input{width:min(345px,100%)}.controls{margin-bottom:12px}
.box{overflow:auto;border:1px solid #d7dfe3;border-radius:10px;background:white}.kernels{max-height:73vh}
table{font-size:14px;white-space:nowrap;width:100%;text-align:right;font-variant-numeric:tabular-nums;border-collapse:separate;border-spacing:0}
td,th{padding:8px 14px;border-bottom:1px solid #ebeff1}td:first-child,th:first-child{text-align:left}
th{background:#e7edf0;position:sticky;top:0;z-index:1;font-size:13px}tr:last-child td{border-bottom:none}
code{font:12px ui-monospace,monospace}tr:hover{background:#f5f9fb}.o{color:#1f559b;--bg:#dce9fc}.s{color:#066558;--bg:#d2f1e8}
td.o,td.s{background:linear-gradient(to right,var(--bg) var(--w),transparent var(--w));font-weight:600}
details{margin:18px 0;padding:12px 16px;border:1px solid #d7dfe3;border-radius:9px;background:white}summary{cursor:pointer;font-weight:600}
ul{margin:8px 0;padding-left:20px}li{margin-top:6px}a{color:#1f559b}.note{padding:12px 16px;background:#e7f3ef;border-left:3px solid #147466;margin:17px 0}
@media(max-width:660px){main{padding:15px 12px}td,th{padding:7px 9px}.kernels code{white-space:normal;overflow-wrap:anywhere}.kernels td:first-child{min-width:192px}}
@media print{.controls,nav{display:none}section[hidden]{display:block}main{max-width:none;padding:0}table,td,th,code{font-size:9px;padding:4px}.box{overflow:visible;max-height:none}tr{break-inside:avoid}}
</style><main><header><div class="eyebrow">SPLASH &nbsp; / &nbsp; M2 MAX · 38 GPU CORES · 64 GiB &nbsp; / &nbsp; 2026-12-17</div>
<h1>Qwen4-35B-A3B 解码实测</h1><strong class="o">O &nbsp; OpenUncensored Q4_K_M</strong>　对比　<strong class="s">S &nbsp; SC117 UD-Q4_K_XL</strong>
<p>macOS 27.4 · m2max / cacc85a7 · 单请求 · 原始权重 · INT8 KV · FP32 状态 · BF16 激活 · 贪心解码</p></header>"""
    if all(len(subset('long',m))==2 for m in 'OS'):
        a,b=[agg('long',m) for m in 'OS']
        if 'first_tpc' in a and 'first_tpc' in b:
            intro+=f"""<div class="note"><strong>32K 代码提示下，生成 128 个 token，OpenUncensored 平均用 {a['first_answer_cycles']:g} 轮，SC117 用 {b['first_answer_cycles']:g} 轮。</strong> 按逐轮内部耗时汇总，两者吞吐分别为 {128000/a['first_inner_wall_ms']:.2f} 和 {128000/b['first_inner_wall_ms']:.2f} tok/s。两套权重生成的内容不同，结果只代表该输入。</div>"""
    intro+="""<details><summary>计时方法与解读</summary><ul>
<li>每种模式各跑两次，按 OSSO 或 SOOS 顺序，独立进程串行执行。两套权重均使用 oMLX 对应的本机安装目录、相同的分词器和 DFlash2 草稿。单行测试关闭草稿。</li>
<li>32K 输入取自 oMLX 默认 Python 测试语料，固定 BENCH 前缀并按关闭思考的模板编码。两模型共用同一份 32,822 个 ID。原有随机前缀未知。旧版 1.8.1 服务日志记录的是首批输出之后的流式速度，本次 1.8.2 直接调用 decode-profile，未经过 HTTP、服务端提示变换与排队。</li>
<li>32K 开启 B1 成本预热。首条以 step-log 的第一条完整回答为准，用 128 除以逐轮内部 wall 耗时之和，包含首个解码周期，剔除再次预填充和下一条回答。若已保留 127 个 token，运行时可直接发出最后一个已选中的 token。</li>
<li>全程以所有计时轮次计算，跨回答时不含重新预填充。墙钟速度由报告中的 wall ms/token 还原，按总 token 除以总耗时。GPU 周期中位数取两次程序报告的均值。2K 用默认预热，保留首轮慢周期。预填充速度只计融合 GPU 时间。</li>
<li>每次计时后捕获另 8 个周期做 census。每个内核在同一周期内的 dispatch 串行独立回放 3 次取中位数，再跨周期取中位数。间接调度会读取最后一次写入的路由，不能把各项相加当作真实周期。只列出程序打印的内核，即每个捕获周期都出现的项目。</li>
<li>完整逐次数据见同目录 runs.csv、census.csv、routing.csv、cycles.csv，O 和 S 沿用页首标识。解压后可用 python3 report.py 重新汇总，prompt.py 用同版本的 oMLX 本机语料和分词器恢复固定输入。2K 两个模式使用相同内置 chat 提示，不能从 2K 与 32K 的差异单独推断上下文长度影响。</li></ul></details>"""
    intro+='<nav>'+''.join(f'<button type="button" data-mode="{mode}">{title}</button>' for mode,title in modes)+'</nav>'
    sections=''.join(report(k,t) for k,t in modes)
    js="""<script>
const sections=[...document.querySelectorAll('section')],buttons=[...document.querySelectorAll('nav button')];
function show(id){sections.forEach(el=>el.hidden=el.id!==id);buttons.forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.mode===id)))}
buttons.forEach(el=>el.onclick=()=>show(el.dataset.mode));show(buttons[0].dataset.mode);
sections.forEach(el=>{const body=el.querySelector('.kernels tbody'),items=[...body.rows],input=el.querySelector('input'),sel=el.querySelector('select');
 input.oninput=()=>items.forEach(tr=>tr.hidden=!tr.cells[0].textContent.toLowerCase().includes(input.value.trim().toLowerCase()));
 sel.onchange=()=>items.sort((a,b)=>Number(b.dataset[sel.value])-Number(a.dataset[sel.value])).forEach(tr=>body.append(tr));
});
</script></main></html>"""
    (d/'report.html').write_text(intro+sections+js)
html()
if len(runs)==12:
    with zipfile.ZipFile(d/'raw-data.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in [*sorted(d.glob('*-?-?.log')),*sorted(d.glob('*.csv')),d/'report.html',d/'analyze.py',d/'report.py',d/'run.py',d/'prompt.py']:
            z.write(p,p.name)
        config={f.stem:json.loads(f.read_text())[3:] for f in sorted(d.glob('*-?-?.json'))}
        z.writestr('options.json',json.dumps(config,indent=2).replace(str(d)+'/',''))
