import sys, json; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
def front(lat,acc):
    o=np.lexsort((-acc,lat)); best=-1e9; keep=np.zeros(len(lat),bool)
    for i in o:
        if acc[i]>best+1e-12: keep[i]=True; best=acc[i]
    return keep
def struct(rows):
    tot_b=sum(sum(r['arch']['depths']) for r in rows); tot_m=sum(r['macs_m'] for r in rows)
    ks=[k for r in rows for st in r['arch']['k'] for k in st]; ts=[t for r in rows for st in r['arch']['t'] for t in st]
    bpm=np.mean([sum(r['arch']['depths'])/r['macs_m']*100 for r in rows])
    return bpm, np.mean(np.array(ks)==7)*100, np.mean(ts)
for tgt in ['phone_gpu','phone_cpu','pc_cpu','pc_cuda']:
    L=[json.loads(l) for l in open(D+f'/results/stage03/{tgt}_ledger.jsonl',encoding='utf-8-sig')]
    U={r['arch_id']:r for r in L}; rows=list(U.values())
    lat=np.array([r['predicted_latency_ms'] for r in rows]); acc=np.array([r['acc_search_pct'] for r in rows])
    f0=front(lat,acc); F0=set(np.where(f0)[0])
    s0=struct([rows[i] for i in F0])
    rng=np.random.default_rng(2025); jac=[]; keepc=np.zeros(len(rows)); S=[]
    for _ in range(2000):
        f=front(lat,acc+rng.normal(0,0.31,len(acc))); F=set(np.where(f)[0])
        jac.append(len(F&F0)/len(F|F0)); keepc+=f; S.append(struct([rows[i] for i in F]))
    S=np.array(S)
    print(f'{tgt:9s} evaluated {len(rows)} front {len(F0)} | Jaccard median {np.median(jac):.2f} [{np.percentile(jac,5):.2f},{np.percentile(jac,95):.2f}] | orig members kept: median {np.median(keepc[list(F0)]/2000):.2f}')
    print(f'          blocks/100M MACs orig {s0[0]:.2f} noise 90% [{np.percentile(S[:,0],5):.2f},{np.percentile(S[:,0],95):.2f}] | k7% orig {s0[1]:.0f} [{np.percentile(S[:,1],5):.0f},{np.percentile(S[:,1],95):.0f}] | mean t orig {s0[2]:.2f} [{np.percentile(S[:,2],5):.2f},{np.percentile(S[:,2],95):.2f}]')
