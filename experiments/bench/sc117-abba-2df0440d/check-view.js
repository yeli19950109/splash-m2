const fs=require('fs'), vm=require('node:vm')
const html=fs.readFileSync(process.argv[2],'utf8'), body=html.split('<script>')[1].split('</script>')[0];
const widgets={}; for(const id of ['baseline','size','task','summary','tasks','rounds','delta','bars','count']) widgets[id]={value:id=='baseline'?'m1':''};
const ctx={document:{getElementById:id=>widgets[id]}}
vm.runInNewContext(body,ctx)
for(const base of ['m1','up'])for(const size of ['0','512','4096','16384'])for(const task of ['','code','series']){
  widgets.baseline.value=base; widgets.size.value=size; widgets.task.value=task;widgets.task.onchange()
  const rendered=Object.values(widgets).map(o=>o.innerHTML).join('')
  if(/NaN|Infinity|undefined/.test(rendered)||!widgets.tasks.innerHTML.includes('→')) throw new Error([base,size,task])
  if(size==0&&!task)console.log(widgets.delta.innerHTML)
}
console.log('24 filter states OK')
