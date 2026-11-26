import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.optimize import nnls
from sklearn.ensemble import RandomForestRegressor
df,R,Ph=pool(); X20=np.hstack([Ph,R])
print(len(df), 'macs range', R[:,0].min(), R[:,0].max(), 'min_res unique', np.unique(R[:,8]))
class Ridge:
    def fit(s,X,y):
        s.m=X.mean(0); s.sd=X.std(0)+1e-8; Xs=np.hstack([(X-s.m)/s.sd,np.ones((len(X),1))])
        A=Xs.T@Xs+np.eye(Xs.shape[1]); A[-1,-1]-=1; s.w=np.linalg.solve(A,Xs.T@y); return s
    def predict(s,X): return np.hstack([(X-s.m)/s.sd,np.ones((len(X),1))])@s.w
class NN:
    def fit(s,X,y): s.w=nnls(np.hstack([X,np.ones((len(X),1))]),y)[0]; return s
    def predict(s,X): return np.hstack([X,np.ones((len(X),1))])@s.w
def loo(make,X,y):
    p=np.zeros(len(y))
    for i in range(len(y)):
        k=np.arange(len(y))!=i; p[i]=make().fit(X[k],y[k]).predict(X[i:i+1])[0]
    return p
for t,c in COLS.items():
    y=df[c].values.astype(float); fl=0.8*y.min()
    r=ktau(np.maximum(loo(Ridge,R,y),fl),y); n=ktau(np.maximum(loo(NN,X20,y),fl),y)
    print(t,'MACs',round(ktau(R[:,0],y),3),'ridge',round(r,3),'nnls',round(n,3))
