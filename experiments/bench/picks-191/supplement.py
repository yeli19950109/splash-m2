def abba_summary(folder):
 a=[json.loads(x.read_text()) for x in sorted((d/folder).glob('*.json'))]
 x=[r['med'] for r in a]
 b=(x[0]+x[3])/2;c=(x[1]+x[2])/2
 return f"四次中位数依次为 "+'、'.join(f'{v:.3f}' for v in x)+f' ms/步。上游均值 {b:.3f}，候选均值 {c:.3f}，相对变化 {(c/b-1)*100:+.2f}%。两组内最大相对波动为 {100*max(abs(x[0]-x[3])/b,abs(x[1]-x[2])/c):.2f}%。'
emit('','## 两组独立 ABBA 复测','','顺序均为上游、候选、候选、上游。两组单列，不与第一组混算。','','- 单行，完整组合。'+abba_summary('repeat'),'- 两行，仅列投影。'+abba_summary('twocol'),'')
