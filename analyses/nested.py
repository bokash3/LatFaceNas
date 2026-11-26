import sys, time; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'loo_check.py')).read().split("for t,c in COLS.items()")[0])
def RF(): return RandomForestRegressor(n_estimators=300,max_depth=8,random_state=0,n_jobs=2)
cands={'ridge':(Ridge,R),'rf':(RF,R),'nnls':(NN,X20)}
out={}
for t,c in COLS.items():
    y=df[c].values.astype(float); n=len(y); outer=np.zeros(n); chosen=[]
    t0=time.time()
    for i in range(n):
        k=np.arange(n)!=i; yk=y[k]; fl=0.8*yk.min(); best=None
        for nm,(mk,X) in cands.items():
            Xk=X[k]; p=loo(mk,Xk,yk); tau=ktau(np.maximum(p,fl),yk)
            if best is None or tau>best[1]: best=(nm,tau)
        mk,X=cands[best[0]]; outer[i]=max(mk().fit(X[k],yk).predict(X[i:i+1])[0],fl); chosen.append(best[0])
    import collections
    out[t]=(ktau(outer,y), collections.Counter(chosen))
    print(t,'nested tau %.3f'%out[t][0], dict(out[t][1]), '%.0fs'%(time.time()-t0), flush=True)
