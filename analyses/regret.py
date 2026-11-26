import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
R5=D+'/results/stage05/'
M=pd.read_csv(D+'/results/stage06/measured_all.csv')
files={'Phone-GPU':('phone_gpu/final.csv','r{}_ms'),'Phone-CPU':('phone_cpu/final.csv','r{}_ms'),'PC-CPU':('pc_cpu/summary.csv','exec_r{}_ms'),'PC-CUDA':('pc_cuda/summary.csv','exec_r{}_ms')}
for accname in ('lfw_pct','cfp_fp_pct','agedb_30_pct'):
    print('== thresholds on',accname)
    for d,(f,pat) in files.items():
        S=pd.read_csv(R5+f,encoding='utf-8-sig'); g=M[M.device==d].set_index('arch_id'); S=S[S.arch_id.isin(g.index)].reset_index(drop=True)
        X=S[[pat.format(i) for i in range(1,16)]].astype(float).values
        acc=g.loc[S.arch_id,accname].values; med=np.median(X,1)
        assert np.allclose(med,g.loc[S.arch_id,'measured_latency_ms'].values,rtol=1e-4)
        mac=g.loc[S.arch_id,'macs_m'].values; pred=g.loc[S.arch_id,'predicted_latency_ms'].values
        rng=np.random.default_rng(2025); BM=np.stack([np.median(X[:,rng.integers(0,15,15)],1) for _ in range(5000)])
        th=np.linspace(acc.min(),acc.max(),60); res=[]
        for key in (mac,pred):
            tie=[]
            for t in th:
                el=np.where(acc>=t-1e-9)[0]; pick=el[np.argmin(key[el])]; best=med[el].min(); r=(med[pick]-best)/best*100
                tie.append(r if (BM[:,pick]>BM[:,el].min(1)+1e-12).mean()>=0.95 else 0.0)
            tie=np.array(tie); res.append((tie.mean(),tie.max(),int((tie>0).sum())))
        print(f'  {d:9s} MACs {res[0][0]:5.2f}% (max {res[0][1]:4.1f}, {res[0][2]}/60) | model {res[1][0]:5.2f}% (max {res[1][1]:4.1f}, {res[1][2]}/60)  n={len(acc)}')
