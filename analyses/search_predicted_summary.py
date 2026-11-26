"""Diagnostic summary of the 11 matched searches + seed-1337 stage03 runs on PREDICTED latency
and SEARCH accuracy (first 2,000 LFW pairs). Not the pre-specified test (that needs measured latency
and held-out endpoints). Output: analyses/out_search_predicted_summary.txt"""
import json, numpy as np, os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results")
TG={"pc_cuda":"PC-torch-cuda","pc_cpu":"PC-torch-cpu","phone_gpu":"Phone-GPU","phone_cpu":"Phone-CPU"}
SEEDS=(1337,2027,3141)
def jl(p): return json.load(open(p,encoding="utf-8-sig"))
def ledger(p): return [json.loads(l) for l in open(p,encoding="utf-8")]
def front(kind,seed,t):
    if kind=="model" and seed==1337:
        d=jl(f"{D}/stage03/{t}.json"); return d, [(e["predicted_latency_ms"],e["acc_search_pct"],e) for e in d["pareto"]]
    n=f"macs_s{seed}" if kind=="macs" else f"model_{t}_s{seed}"
    d=jl(f"{D}/stage2/search/{n}.json"); return d,[(e["predicted_latency_ms_by_target"][TG[t]],e["acc_search_pct"],e) for e in d["pareto"]]
def led(kind,seed,t):
    if kind=="model" and seed==1337:
        return [(r["predicted_latency_ms"],r["acc_search_pct"]) for r in ledger(f"{D}/stage03/{t}_ledger.jsonl")]
    n=f"macs_s{seed}" if kind=="macs" else f"model_{t}_s{seed}"
    return [(r["predicted_latency_ms_by_target"][TG[t]],r["acc_search_pct"]) for r in ledger(f"{D}/stage2/search/{n}_ledger.jsonl")]
def nd(p):
    p=sorted(p,key=lambda x:(x[0],-x[1])); out=[]; b=-1e9
    for l,a in p:
        if a>b+1e-12: out.append((l,a)); b=a
    return out
def hv(p,ref):
    p=[x for x in nd(p) if x[0]<ref[0] and x[1]>ref[1]]; s=0.0
    for i,(l,a) in enumerate(p):
        s+=((p[i+1][0] if i+1<len(p) else ref[0])-l)*(a-ref[1])
    return s
def struct(e):
    a=e["arch"]; ks=[k for s in a["k"] for k in s]; ts=[x for s in a["t"] for x in s]
    return sum(a["depths"])/e["macs_m"]*100, np.mean([k==7 for k in ks]), np.mean(ts)
for t in TG:
    print(f"\n######## target {t}")
    F={(k,s):front(k,s,t) for k in ("macs","model") for s in SEEDS}
    allp=[(l,a) for (_,f) in F.values() for (l,a,_) in f]
    ref=(1.1*max(x[0] for x in allp), min(x[1] for x in allp)-0.1)
    print(f"ref point = ({ref[0]:.3f}, {ref[1]:.2f})")
    print("seed   HV_MACs   HV_model   diff(model-MACs)  rel%   | front sizes | blocks/100M  k7  exp (MACs ; model)")
    for s in SEEDS:
        hm=hv([(l,a) for l,a,_ in F[("macs",s)][1]],ref); ho=hv([(l,a) for l,a,_ in F[("model",s)][1]],ref)
        sm=np.mean([struct(e) for *_,e in F[("macs",s)][1]],0); so=np.mean([struct(e) for *_,e in F[("model",s)][1]],0)
        print(f"{s}  {hm:9.3f} {ho:9.3f}  {ho-hm:+9.3f}      {100*(ho-hm)/hm:+6.1f} | {len(F[('macs',s)][1]):2d} ; {len(F[('model',s)][1]):2d} | "
              f"{sm[0]:.2f} {sm[1]:.2f} {sm[2]:.2f} ; {so[0]:.2f} {so[1]:.2f} {so[2]:.2f}")
    print("fastest predicted latency among all evaluated with search-acc >= thr (MACs s1337/s2027/s3141 | model s1337/s2027/s3141)")
    L={(k,s):led(k,s,t) for k in ("macs","model") for s in SEEDS}
    for thr in (99.0,99.2,99.4):
        m=[min(l for l,a in L[("macs",s)] if a>=thr-1e-9) for s in SEEDS]
        o=[min(l for l,a in L[("model",s)] if a>=thr-1e-9) for s in SEEDS]
        print(f"  acc>={thr}: " + " ".join(f"{x:8.3f}" for x in m) + " | " + " ".join(f"{x:8.3f}" for x in o)
              + f"   mean gain {100*(np.mean(m)-np.mean(o))/np.mean(m):+5.1f}%")
