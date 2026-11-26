"""Second-stage diagnostics: endpoint ranges, inter-endpoint tau, search-vs-endpoint tau, re-run vs stage04,
HV(model)-HV(MACs) on PREDICTED latency x endpoint accuracy. Not the pre-specified test (needs measured latency)."""
import json, numpy as np, pandas as pd
from scipy.stats import kendalltau
import os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results")+os.sep
E=pd.read_csv(R+"stage2/endpoint_accuracy.csv").set_index("arch_id")
EPS=["lfw_full","lfw_heldout","cfp_fp","agedb_30","xqlfw","calfw","cplfw"]
PRIM=["lfw_heldout","cfp_fp","agedb_30","xqlfw","calfw","cplfw"]
print("== A. endpoint ranges over",len(E),"architectures")
print(E[EPS].describe().loc[["min","50%","max","std"]].round(2).to_string())
TG={"pc_cuda":"PC-torch-cuda","pc_cpu":"PC-torch-cpu","phone_gpu":"Phone-GPU","phone_cpu":"Phone-CPU"}
def jl(p): return json.load(open(p,encoding="utf-8-sig"))
F={}; sacc={}
for t in TG:
    d=jl(R+f"stage03/{t}.json"); F[("model",1337,t)]={e["arch_id"]:e["predicted_latency_ms"] for e in d["pareto"]}
    for e in d["pareto"]: sacc[e["arch_id"]]=e["acc_search_pct"]
    for s in (2027,3141):
        d=jl(R+f"stage2/search/model_{t}_s{s}.json"); F[("model",s,t)]={e["arch_id"]:e["predicted_latency_ms_by_target"][TG[t]] for e in d["pareto"]}
        for e in d["pareto"]: sacc[e["arch_id"]]=e["acc_search_pct"]
    for s in (1337,2027,3141):
        d=jl(R+f"stage2/search/macs_s{s}.json"); F[("macs",s,t)]={e["arch_id"]:e["predicted_latency_ms_by_target"][TG[t]] for e in d["pareto"]}
        for e in d["pareto"]: sacc[e["arch_id"]]=e["acc_search_pct"]
allids=set().union(*[set(v) for v in F.values()])
print("\nfront ids found in CSV:",len(allids & set(E.index)),"of",len(allids),"| CSV rows not in fronts:",sorted(set(E.index)-allids)[:3])
print("\n== B. Kendall tau between endpoints (137 archs)")
print(E[EPS].corr(method="kendall").round(2).to_string())
ids=[i for i in E.index if i in sacc]; s=np.array([sacc[i] for i in ids])
print("\n== C. tau(search acc on first 2,000 LFW pairs, endpoint), n=",len(ids))
print("  "+"  ".join(f"{e}={kendalltau(s,E.loc[ids,e]).statistic:.2f}" for e in EPS))
# B2 reproducibility vs original stage04
O=pd.read_csv(R+"stage04/full_accuracy.csv")
print("\nstage04 cols:",list(O.columns)[:14])
O=O.set_index("arch_id"); com=[i for i in O.index if i in E.index]
print(f"\n== B2. re-run vs original stage04 values (n={len(com)})")
for a,b in (("lfw_pct","lfw_full"),("cfp_fp_pct","cfp_fp"),("agedb_30_pct","agedb_30")):
    d=E.loc[com,b]-O.loc[com,a]; print(f"  {b:9s} mean={d.mean():+.3f} sd={d.std():.3f} max|d|={d.abs().max():.2f} share|d|>0.1={np.mean(d.abs()>0.1):.2f}  tau={kendalltau(E.loc[com,b],O.loc[com,a]).statistic:.2f}")
print("\nMobileFaceNet (inherited weights):",E.loc["da66a5062a17c313e8c43955c36bb0635b157718dee58de8d64dca6a0a8eb3b4",EPS].round(2).to_dict())
# D. HV: predicted latency x held-out endpoint accuracy
def nd(p):
    p=sorted(p,key=lambda x:(x[0],-x[1])); o=[]; b=-1e9
    for l,a in p:
        if a>b+1e-12: o.append((l,a)); b=a
    return o
def hv(p,ref):
    p=[x for x in nd(p) if x[0]<ref[0] and x[1]>ref[1]]; s=0
    for i,(l,a) in enumerate(p): s+=((p[i+1][0] if i+1<len(p) else ref[0])-l)*(a-ref[1])
    return s
print("\n== D. DIAGNOSTIC HV(model)-HV(MACs) in % of HV(MACs): PREDICTED latency x endpoint accuracy (fronts as selected by the search)")
summary={}
for t in TG:
    print(f" target {t}")
    for e in PRIM+["lfw_full"]:
        pts={k:[(l,E.loc[i,e]) for i,l in v.items()] for k,v in F.items() if k[2]==t}
        allp=[x for v in pts.values() for x in v]; ref=(1.1*max(x[0] for x in allp), min(x[1] for x in allp)-0.1)
        r=[100*(hv(pts[("model",s,t)],ref)-hv(pts[("macs",s,t)],ref))/hv(pts[("macs",s,t)],ref) for s in (1337,2027,3141)]
        allpos=all(x>0 for x in r); allneg=all(x<0 for x in r)
        if e in PRIM: summary.setdefault(t,[]).append("+" if allpos else ("-" if allneg else "mixed"))
        print(f"   {e:12s} " + " ".join(f"{x:+7.1f}" for x in r) + ("   all 3 seeds +" if allpos else ("   all 3 seeds -" if allneg else "")))
print("\nprimary endpoints with consistent sign (model>MACs '+', MACs>model '-'):",{t:v for t,v in summary.items()})
