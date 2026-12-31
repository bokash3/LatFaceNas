# LAT-FaceNAS

Code, measurements and analysis for the article

> **LAT-FaceNAS: Evaluating When Latency Predictors Outperform MACs in Hardware-Aware Neural Architecture Search for Real-Time Face Recognition**
> Mohammed Bokash, Amani Almaktari, Abdullah Ali Alansi, Mustafa A. Qamhan, Vikas T. Humbe (2026)

The study asks when a per-target latency predictor, instead of multiply–accumulate operations (MACs), changes the outcome of a hardware-aware architecture search for face recognition. One MobileFaceNet-style weight-sharing search space is profiled on four hardware–runtime targets (one laptop's CPU and CUDA GPU under PyTorch eager execution; one smartphone's CPU and GPU under LiteRT), latency predictors are fitted per target, and matched evolutionary searches guided by MACs or by the predictor (seven seeds each: three in the second stage and four more in the third) are judged on measured latency and on six accuracy benchmarks the search never used. Front members are retrained stand-alone to check the accuracy ordering of the supernet.

This repository contains everything needed to verify the reported numbers from the raw measurements, and the code to rerun every stage given the (third-party) training data and the supernet checkpoint.

## Repository map

| Folder | Content |
|---|---|
| `latfacenas/` | search space and weight-sharing supernet, MobileFaceNet, MACs counter, predictor features, data loading and verification utilities |
| `training/` | stand-alone MobileFaceNet teacher (`train_baseline.py`) and supernet training (`train_supernet.py`) |
| `run/` | PowerShell runners for the main pipeline, stages 00–13 (`README_RUNNERS.md`) |
| `measurement/` | latency protocols: `pc/benchmark_pc.py` (PC-CPU, PC-CUDA), `phone/benchmark_phone.ps1` (Phone-CPU, Phone-GPU via adb and LiteRT `benchmark_model`), TFLite export, `final_validation_protocol.json` |
| `predictors/` | fitting and validation of the latency predictors |
| `search/` | evolutionary multi-objective search (`run_search.py`) |
| `accuracy/` | BatchNorm-recalibrated accuracy evaluation |
| `pareto/`, `competitors/` | measured Pareto fronts; same-session timing of MobileFaceNet, PocketNet and EdgeFace |
| `frozen/` | the frozen 42-architecture profiling pool |
| `stage2/` | second-stage analysis plan (`PROTOCOL.md`) and its experiments: matched searches, endpoint evaluation, CALFW/CPLFW conversion, latency validation of the new pools, stand-alone retraining |
| `stage3/` | third-stage analysis plan (`PROTOCOL.md`, four additional search seeds and a seed-level test), its runners, the planning simulation and the analysis script; `results/stage3/` holds its outputs |
| `analyses/` | analysis scripts and their text outputs (`out_*.txt`) |
| `results/` | all results: profiling latency table, predictors, searches, per-round latency of every validation session, endpoint accuracies, stand-alone results |
| `data/` | per-round profiling and validation measurements of the main pipeline |
| `manuscript_figures/` | scripts that build every figure of the article from the files above |

## Where each result of the article comes from

| Article item | Files | Produced by |
|---|---|---|
| Table 1a (fidelity on the 42-pool) | `results/latency_table.csv`, `results/predictors.json`, `results/predictor_validation.csv`, `analyses/out_nested.txt`, `out_between_targets_rounds_twofeature.txt` | `predictors/build_predictors.py`, `predictors/validate_predictors.py`, `analyses/nested.py`, `stats_misc.py` |
| Table 1b (fidelity on the second-stage finalists; MACs + blocks column exploratory) | `analyses/out_fidelity_new_pools.txt`, `out_lut_baselines.txt` | `analyses/fidelity_new_pools.py`, `lut_baselines.py` |
| Table 2, Supplementary Tables S8, S10 and S11 (seed-level comparison over seven seeds, third-stage sessions and bridge architectures, secondary readings) | `results/stage3/analysis/out_seed_level_<target>.txt`, `<target>.json` | `stage3/analyze_seeds.py` |
| Table 2 (second-stage verdicts), Supplementary Table S15 | `analyses/out_measured_<target>.txt` | `analyses/measured_fronts.py` |
| Table 3 (exploratory decomposition) | `analyses/out_decompose_hv.txt` | `analyses/decompose_hv.py` |
| Table 4 (stand-alone retraining) | `results/stage2/standalone/standalone_accuracy.csv`, `standalone_report.txt`, `selection.json`, `*/train_log.csv` | `stage2/select_standalone.py`, `train_standalone.py`, `evaluate_standalone.py` |
| Table 5, Supplementary Table S22 (published models, same session) | `results/stage13_competitors/competitor_table.csv` | `competitors/build_competitor_table.py` |
| Figure 1 (study design) | none (schematic) | `manuscript_figures/fig1_design.py` |
| Figures 2 and 3, Supplementary Figure S3 | `results/stage3/analysis/`, `results/stage2/standalone/standalone_accuracy.csv` (values of Figure 3), `manuscript_figures/fig_data.json` | `manuscript_figures/extract_fig_data.py`, `figs.py` |
| Supplementary Figures S1, S2 and S4 | `manuscript_figures/supp_data.json`, `results/stage2/align_check/` | `manuscript_figures/extract_supp_data.py`, `supp_figs.py` |
| Supplementary Table S1 note (50 vs 200 recalibration batches, both averaging rules) | `results/stage2/endpoint_scores/endpoint_accuracy_*_corners.csv`, `analyses/out_bn_corners_50_vs_200.txt` | `stage2/endpoint_scores.py --archs corners` |
| Supplementary Table S2 (verdicts under a second and a cumulative BatchNorm recalibration, without search identities, PC-CPU exact-size; exploratory) | `results/stage2/endpoint_scores/endpoint_accuracy_*.csv`, `analyses/out_rule_robustness_<target>_<variant>.txt`, `out_recal_repeat.txt`, `out_bn_cumulative_vs_ema.txt`, `out_endpoint_nooverlap.txt`, `out_endpoint_subset_control.txt` | `stage2/endpoint_scores.py` (runner `stage2/run_level_c.ps1`), `analyses/endpoint_rescore.py`, `endpoint_subset_control.py`, `rule_robustness.py --acc/--lat` |
| Supplementary Table S3 (CALFW and CPLFW conversion checks) | `results/stage2/align_check/` (mean faces) | `stage2/convert_pairs_to_bin.py --mode compare` |
| Supplementary Table S4 (targets and latency protocols) | `measurement/final_validation_protocol.json`, `provenance.json` of each session | `measurement/` |
| Supplementary Table S5 (PC-CUDA execution paths on the RTX 3080 Ti, exploratory) | `results/stage2/compiled_pc_cuda/rounds_full.csv`, `rounds_graphs.csv` (first short session: `rounds_torch.csv`), `report.txt` | `stage2/compiled_runtime_pc_cuda.py` (runner `stage2/run_runtime_experiments.ps1`), `analyses/graphs_session_sensitivity.py` |
| Supplementary Table S6 (ranking of finalists of equal depth, exploratory) | `analyses/out_within_depth_fidelity.txt` | `analyses/within_depth_fidelity.py` |
| Supplementary Table S7 (round-to-round stability, exploratory) | `analyses/out_round_stability.txt` | `analyses/round_stability.py` |
| Supplementary Table S9 (front structure) | `manuscript_figures/supp_data.json` (second-stage seeds), `results/stage3/analysis/<target>.json` (third-stage seeds) | `manuscript_figures/extract_supp_data.py`, `stage3/analyze_seeds.py` |
| Supplementary Table S12 (rule robustness and matched-budget accuracy, exploratory) | `analyses/out_rule_robustness_<target>.txt`, `rule_robustness_<target>.json`, `out_rule_null.txt` | `analyses/rule_robustness.py <target>`, then `rule_null.py` |
| Supplementary Table S13 (HV reference sensitivity, exploratory) | `analyses/out_hv_ref_sensitivity_<target>.txt` | `analyses/hv_ref_sensitivity.py <target>` |
| Supplementary Table S14 (search progress over generations, exploratory) | `analyses/out_hv_convergence.txt` | `analyses/hv_convergence.py` |
| Supplementary Table S16 (re-ranking regret) | `analyses/out_measured_<target>.txt` (second-stage pool), `results/stage3/analysis/out_seed_level_<target>.txt` (third-stage pool) | `analyses/measured_fronts.py`, `stage3/analyze_seeds.py` |
| Supplementary Table S17 (PC-CPU supernet path vs exact-size networks; PC-CUDA clocks and launch-bound test; exploratory) | `results/stage2/exact_pc_cpu/` (`rounds_full.csv`, `report_full*.txt`, `wide_*.csv`), `results/stage2/profile_pc_cuda/report.txt` | `stage2/exact_size_pc_cpu.py`, `stage2/profile_deep_shallow.py` (runner `stage2/run_level_c.ps1`) |
| Supplementary Table S18 (second GPU, RTX 4060 Laptop, exploratory) | `results/stage2/compiled_pc_cuda_rtx4060/` | same script, packaged runner `portable_rtx4060/run_rtx4060.ps1`; `analyses/cross_gpu_agreement.py` |
| Supplementary Table S19 (second-stage rule per execution path, exploratory) | `analyses/out_fronts_runtime_*.txt`, `results/stage2/compiled_pc_cuda_rtx4060/fronts_rtx4060.txt` | `analyses/fronts_from_runtime_session.py` |
| Supplementary Table S20 (TAR at fixed FAR, exploratory) | `results/stage2/standalone/tar_far.csv`, `tar_far_report.txt` | `stage2/evaluate_tar_far.py` |
| Supplementary Table S21 (IJB-C 1:1 verification of the stand-alone models, exploratory) | `results/stage2/standalone/ijbc_tar.csv`, `ijbc_report.txt` | `stage2/evaluate_ijbc.py` (data: insightface IJB-C package, not distributed) |
| Supplementary Table S23 (published models as reported by their authors) | values from the cited papers | none |
| Identity overlap between search pairs and endpoints (Methods, exploratory) | `analyses/out_identity_overlap.txt` | `analyses/identity_overlap.py` (needs the official pair lists) |
| PC-CPU predictor error by latency third (Results, exploratory) | `analyses/out_pc_cpu_error_by_tertile.txt` | `analyses/pc_cpu_error_by_tertile.py` |
| Endpoint accuracies (all architectures) | `results/stage2/endpoint_accuracy.csv`, `results/stage3/endpoint_accuracy.csv` | `stage2/evaluate_endpoints.py` |
| Searches of the second and third stages | `results/stage2/search/`, `results/stage3/search/` | `search/run_search.py` (runners `stage2/run_matched_searches.ps1`, `stage3/run_seed_searches.ps1`) |
| Validation sessions of the second- and third-stage pools | `results/stage2/latency/<target>/`, `results/stage3/latency/<target>/` (`rounds.csv`, `summary.csv` or `final.csv`, `anchor.csv`, `provenance.json`) | `stage2/run_latency_validation.ps1`, `stage3/run_latency_validation.ps1` |

Some code comments and the two analysis plans were written before the final numbering of the supplementary tables; the list above gives the numbers used in the article.

Analysis scripts run from the repository root with Python 3 and NumPy (some also need SciPy, pandas, scikit-learn), for example:

```bash
python analyses/measured_fronts.py pc_cuda
python analyses/fidelity_new_pools.py
python analyses/decompose_hv.py
python manuscript_figures/extract_fig_data.py
python stage3/analyze_seeds.py
python manuscript_figures/fig1_design.py figures_out
python manuscript_figures/figs.py manuscript_figures/fig_data.json results/stage3/analysis figures_out
python manuscript_figures/supp_figs.py manuscript_figures/supp_data.json results/stage2/align_check figures_out
```

Set `LATFACENAS_ROOT` to the repository root if a script is started from elsewhere.

## Environment

| Part | Versions used |
|---|---|
| Training, search, PC profiling | Windows build 26200 (26300 for the third-stage laptop sessions), Python 3.9.19, PyTorch 2.5.1 + CUDA 11.8, NumPy, SciPy, pandas, scikit-learn, Pillow, OpenCV, tqdm, PyYAML |
| Phone export | WSL, Python 3.11, litert-torch 0.9.4 (ai-edge-litert 2.2.0) |
| Phone timing | Samsung Galaxy S25 Ultra (Snapdragon 8 Elite; Android 16 for profiling, first-stage validation and published models, Android 17 for the second- and third-stage validation sessions, after a regular system update released during the study), LiteRT `benchmark_model`, adb |
| Laptop | Intel Core i9-12900H, 32 GB RAM, NVIDIA RTX 3080 Ti Laptop GPU (16 GB) |
| PC-CUDA runtime check (Supplementary Tables S5, S18 and S19) | Python 3.11, PyTorch 2.5.1 + CUDA 12.4 (cuDNN 9.1), onnxruntime-gpu 1.20.2, TensorRT 10.4 (fp32) |
| Second laptop (Supplementary Table S18) | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), same environment and package (`portable_rtx4060/`) |

`requirements.txt` lists the Python packages. The PowerShell runners use the interpreter in the environment variable `LATFACENAS_PYTHON` (default: `python`).

## Not included

- **Face datasets** (MS1MV2, LFW, CFP-FP, AgeDB-30, XQLFW, CALFW, CPLFW) are third-party and must be obtained from their providers under their own terms. `stage2/convert_pairs_to_bin.py` converts the official CALFW and CPLFW releases to the verification format used here; `results/stage2/align_check/` contains only aggregate mean faces.
- **Model weights** (supernet checkpoint, MobileFaceNet teacher, stand-alone models) were trained on MS1MV2, derived from the withdrawn MS-Celeb-1M; they are available from the corresponding author on reasonable request for non-commercial research use, under the terms of the MS1MV2 release.
- **Exported TFLite models** (regenerated with `measurement/phone/export_tflite.py`), virtual environments and intermediate checkpoints.
- The phone serial number has been replaced by `REDACTED` in the `provenance.json` files.
- Per-pair verification scores of `stage2/endpoint_scores.py` (`results/stage2/endpoint_scores/<rule>_<batches>/*.npz`, about 20 MB per set); they are regenerated by that script.

## Protocol

`stage2/PROTOCOL.md` is the written analysis plan of the second stage of the study (Methods of the article). The profiling pool, the latency predictors and one predictor-guided search per target (seed 1337) come from the first stage and were reused unchanged. Sections 1–7 were fixed before any second-stage search or measurement was run; sections 8, 9 and 11 were added later, each before the data it concerns, and section 10 records execution deviations. Section 12, added after the main results, lists the exploratory analyses and the readings fixed before each runtime session. The article refers to the plan as pre-specified and labels everything in section 12 as exploratory.

`stage3/PROTOCOL.md` is the analysis plan of the third stage (four additional search seeds per objective and a seed-level test). It was written after the second-stage results were known and committed, with its analysis script and a dry run on the three second-stage seeds, before the first third-stage search was run; the commit is its time stamp.

## Licence

Code: MIT licence (`LICENSE`). Measurements, results and figures: Creative Commons Attribution 4.0 International (`LICENSE-DATA.md`).

## Citation

See `CITATION.cff`. Please cite the article once published.

## Contact

Mohammed Bokash, bokash3@gmail.com
