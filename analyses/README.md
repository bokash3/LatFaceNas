# Analyses of the profiling pool and the searches

Run from this folder with Python 3 + numpy, scipy, pandas, scikit-learn.
Paths resolve to the project root (parent folder) unless LATFACENAS_ROOT is set.

| Script | Purpose | Output |
|---|---|---|
| loo_check.py | reproduces the LOO tau of Table 1a | (console) |
| nested.py | nested LOO for latency-model selection (~45 min) | out_nested.txt |
| stats_misc.py | between-target paired bootstrap; per-round PC-CUDA profiling tau; MACs+blocks two-feature baseline | out_between_targets_rounds_twofeature.txt |
| regret.py | regret (tie rule) with thresholds on LFW, CFP-FP, AgeDB-30 | out_regret_three_axes.txt |
| noise.py | predicted-front robustness to search-accuracy noise (sigma 0.31 pp = binomial standard error of accuracy on 2,000 pairs at the lowest search accuracy, 98.00%; 2,000 draws; not used in the article) | out_noise_robustness.txt |
| within_depth_fidelity.py | Exploratory: ranking of finalists of equal total block count by the predictor and by MACs, per validation pool (Supplementary Table S6) | out_within_depth_fidelity.txt |

The main README maps every table and figure of the article to its script and output, including the other scripts in this folder.

Note: the search used the FIRST 2,000 pairs of lfw.bin (search/run_search.py, data[: n_pairs*2]).
