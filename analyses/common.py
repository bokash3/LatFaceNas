import json, hashlib, numpy as np, pandas as pd
import os
D=os.environ.get('LATFACENAS_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAGES=[(64,64,2,5),(64,128,2,2),(128,128,1,6),(128,128,2,2),(128,128,1,2)]
def arch_id(a): return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
def macs(a,img=112,emb=512):
    m=0.0; h=img//2; m+=3*64*9*h*h+64*9*h*h
    for si,(ic,oc,s,_) in enumerate(STAGES):
        for bi in range(a['depths'][si]):
            bc=ic if bi==0 else oc; bs=s if bi==0 else 1; t=a['t'][si][bi]; k=a['k'][si][bi]; hid=bc*t
            ho=h//bs if bi==0 else h
            m+=bc*hid*h*h+hid*k*k*ho*ho+hid*oc*ho*ho; h=ho
    m+=128*512*h*h+512*h*h+512*emb
    return m/1e6
def rich(a):
    d=a['depths']; ks=[k for st in a['k'] for k in st]; ts=[t for st in a['t'] for t in st]
    nb=sum(d); res=112; act=0.0; mem=0.0
    for si,(ic,oc,s,_) in enumerate(STAGES):
        res=res//s if s>1 else res
        for j in range(d[si]):
            t=a['t'][si][j] if j<len(a['t'][si]) else 2; hid=oc*t
            act+=hid*res*res; mem+=2*hid*res*res+oc*ic
    sk=sum(k*k for k in ks)
    return np.array([macs(a),nb,sk,sum(ts),max(d),act/1e6,mem/1e6,nb*(sk/max(len(ks),1)),res,sum(ts)/max(nb,1)],float)
def phys(a):
    h=56; b=np.zeros(5); ms=np.zeros(5)
    for si,(ic,oc,s,_) in enumerate(STAGES):
        b[si]=a['depths'][si]
        for bi in range(a['depths'][si]):
            bc=ic if bi==0 else oc; bs=s if bi==0 else 1; t=a['t'][si][bi]; k=a['k'][si][bi]; hid=bc*t
            ho=h//bs if bi==0 else h
            ms[si]+=bc*hid*h*h+hid*k*k*ho*ho+hid*oc*ho*ho; h=ho
    return np.concatenate([b,ms/1e6])
def ktau(x,y):  # project's tau: (C-D)/(C+D)
    x=np.asarray(x); y=np.asarray(y); c=d=0
    n=len(x)
    for i in range(n):
        v=(x[i]-x[i+1:])*(y[i]-y[i+1:]); c+=(v>0).sum(); d+=(v<0).sum()
    return (c-d)/(c+d)
COLS={'Phone-GPU':'phone_gpu_ms','Phone-CPU':'phone_cpu_ms','PC-CPU':'pc_torch_cpu_ms','PC-CUDA':'pc_torch_cuda_ms'}
def pool():
    P=json.load(open(D+'/frozen/diverse_archs.json',encoding='utf-8-sig'))['pareto']
    L=pd.read_csv(D+'/results/latency_table.csv',encoding='utf-8-sig').set_index('arch_id')
    rows=[]
    for p in P:
        a=p['arch']; i=arch_id(a); rows.append(dict(name=p['name'],id=i,arch=a,**{c:L.loc[i,c] for c in L.columns}))
    df=pd.DataFrame(rows)
    R=np.stack([rich(a) for a in df.arch]); Ph=np.stack([phys(a) for a in df.arch])
    return df,R,Ph
