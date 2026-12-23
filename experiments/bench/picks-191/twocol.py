import bench
bench.runs=bench.d/'twocol'
bench.runs.mkdir(exist_ok=True)
for i,v in enumerate(['base','col','col','base'],1):bench.bench('two',v,i)
