import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import kendalltau
from scipy.optimize import nnls
df,R,Ph=pool(); m=R[:,0]; b=R[:,1]; N=len(df)
print('MACs-blocks tau-b in pool %.3f'%kendalltau(m,b)[0])
import re, collections
print('pool composition', dict(collections.Counter(re.sub(r'_\d.*','',n) for n in df.name)))
# 1 between-target paired bootstrap (tau-b, 5000, seed 2025)
rng=np.random.default_rng(2025); Tm={k:[] for k in COLS}; Tb={k:[] for k in COLS}
for _ in range(5000):
    ii=rng.integers(0,N,N)
    for k,c in COLS.items():
        y=df[c].values[ii]; Tm[k].append(kendalltau(m[ii],y)[0]); Tb[k].append(kendalltau(b[ii],y)[0])
Tm={k:np.array(v) for k,v in Tm.items()}; Tb={k:np.array(v) for k,v in Tb.items()}
q=lambda v: np.round(np.nanpercentile(v,[2.5,97.5]),3)
for k in ['Phone-GPU','Phone-CPU','PC-CPU']:
    d=Tm[k]-Tm['PC-CUDA']; did=(Tb['PC-CUDA']-Tm['PC-CUDA'])-(Tb[k]-Tm[k])
    p1=np.mean(d<=0); p2=np.mean(did<=0)
    print(f'MACs tau {k} - PC-CUDA: {np.nanmean(d):+.3f} {q(d)} (frac<=0 {p1:.3f}) | DiD blk-MACs PC-CUDA - {k}: {np.nanmean(did):+.3f} {q(did)} (frac<=0 {p2:.4f})')
# 2 per-round PC-CUDA profiling
S=pd.read_csv(D+'/data/profiling/pc_cuda/summary.csv',encoding='utf-8-sig')
for r in range(1,6):
    y=S[f'exec_r{r}_ms'].values
    print(f'PC-CUDA profiling round {r}: tau-b MACs {kendalltau(S.macs_m,y)[0]:.3f} blocks {kendalltau(S.blocks,y)[0]:.3f}')
# 3 two-feature model
def loo2(X,y,kind):
    p=np.zeros(len(y))
    for i in range(len(y)):
        k=np.arange(len(y))!=i; A=np.c_[X[k],np.ones(k.sum())]
        w=np.linalg.lstsq(A,y[k],rcond=None)[0] if kind=='ols' else nnls(A,y[k])[0]
        p[i]=np.r_[X[i],1]@w
    return p
X=np.c_[m,b]
for k,c in COLS.items():
    y=df[c].values.astype(float); fl=0.8*y.min()
    for kind in ('ols','nnls'):
        p=loo2(X,y,kind); print(f'{k:9s} MACs+blocks {kind}: LOO tau {ktau(np.maximum(p,fl),y):.3f}  min raw pred {p.min():.2f}')
