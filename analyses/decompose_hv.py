"""
Exploratory (not pre-specified) decomposition of the measured-HV differences between the latency-model and MACs searches.
For each target and seed: HV(model front)/HV(MACs front) - 1 using
  (a) mean of the six primary endpoints with measured latency (as in the pre-specified comparison, simplified: point medians),
  (b) the same with the latency the model PREDICTED for its own front (what the search believed),
  (c) the search's own accuracy signal (2,000 LFW pairs) with measured and predicted latency.
Also the signed error of the latency model, (measured - predicted)/predicted, on archs chosen only by the model vs only by MACs
(optimizer's / winner's curse check). Reference point as in protocol section 4 (1.1 x max measured latency, min accuracy - 0.1).
"""
import json,csv,statistics as st,os
B=os.environ.get('LATFACENAS_ROOT',os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P=["lfw_heldout","cfp_fp","agedb_30","xqlfw","calfw","cplfw"]
acc={r['arch_id']:r for r in csv.DictReader(open(f'{B}/results/stage2/endpoint_accuracy.csv',encoding='utf-8-sig'))}
m6=lambda a: st.mean(float(acc[a][e]) for e in P)
cfg={'pc_cuda':('summary.csv','exec_median_ms','PC-torch-cuda'),'pc_cpu':('summary.csv','exec_median_ms','PC-torch-cpu'),
     'phone_cpu':('final.csv','median_ms','Phone-CPU'),'phone_gpu':('final.csv','median_ms','Phone-GPU')}
for t,(fn,col,key) in cfg.items():
    pool=json.load(open(f'{B}/results/stage2/latency/pools/{t}.json',encoding='utf-8-sig'))
    meas={r['arch_id']:float(r[col]) for r in csv.DictReader(open(f'{B}/results/stage2/latency/{t}/{fn}',encoding='utf-8-sig'))}
    fr={}
    for s,path in pool['fronts'].items():
        d=json.load(open(f'{B}/{path}',encoding='utf-8-sig'))
        fr[s]=[dict(id=e['arch_id'],pred=e.get('predicted_latency_ms_by_target',{}).get(key,e.get('predicted_latency_ms')),meas=meas[e['arch_id']],sacc=e['acc_search_pct'],m6=m6(e['arch_id'])) for e in d['pareto']]
    reflat=1.1*max(meas.values()); ref6=min(m6(a) for a in meas)-0.1; refs=min(p['sacc'] for v in fr.values() for p in v)-0.1
    def hv(pts,k,lk,ra):
        pts=sorted((p[lk],p[k]) for p in pts); nd=[];b=-1e9
        for l,a in pts:
            if a>b: nd.append((l,a)); b=a
        return sum(((nd[i+1][0] if i+1<len(nd) else reflat)-l)*(a-ra) for i,(l,a) in enumerate(nd))
    ms=set(p['id'] for s,v in fr.items() if s.startswith('model') for p in v); cs=set(p['id'] for s,v in fr.items() if s.startswith('macs') for p in v)
    allp={p['id']:p for v in fr.values() for p in v}
    e=lambda ids: st.mean((allp[i]['meas']-allp[i]['pred'])/allp[i]['pred']*100 for i in ids)
    print(f"\n### {t}: model signed error on model-only archs {e(ms-cs):+.1f}% (n={len(ms-cs)}) | MACs-only archs {e(cs-ms):+.1f}% (n={len(cs-ms)})")
    for seed in ('s1337','s2027','s3141'):
        mo=fr[f'model_{t}_{seed}']; ma=fr[f'macs_{seed}']
        a6=hv(ma,'m6','meas',ref6); asr=hv(ma,'sacc','meas',refs)
        print(f"  {seed}: mean6 HV model/MACs-1: measured {(hv(mo,'m6','meas',ref6)/a6-1)*100:+6.1f}%  predicted {(hv(mo,'m6','pred',ref6)/a6-1)*100:+6.1f}% | search-acc HV: measured {(hv(mo,'sacc','meas',refs)/asr-1)*100:+6.1f}%  predicted {(hv(mo,'sacc','pred',refs)/asr-1)*100:+6.1f}%")
