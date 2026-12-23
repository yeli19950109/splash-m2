import bench
bench.runs=bench.d/'repeat'
bench.runs.mkdir(exist_ok=True)
for i,v in enumerate(['base','all','all','base'],1):
 bench.bench('plain',v,i)
