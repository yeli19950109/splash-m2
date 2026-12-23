import sys
# All six orders. The three orders in either half put each path in each slot once.
orders=['012','120','201','210','102','021']
if sys.argv[1]=='OU':
    orders=orders[::-1]
pairs=[(v,4096) for v in '012']
for i,order in enumerate(orders):
    for n in ([512,2048,4096] if i%2==0 else [4096,2048,512]):
        pairs.extend((v,n) for v in order)
    if i in (0,1,2):
        pairs.extend((v,8192) for v in order)
print(' '.join(f'{v} {n}' for v,n in pairs))
