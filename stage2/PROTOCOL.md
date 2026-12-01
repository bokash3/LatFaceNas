# LAT-FaceNAS: second-stage analysis plan and exploratory additions

Purpose: specify the second-stage experiments of LAT-FaceNAS. The profiling pool, the latency predictors
(results/predictors.json) and one latency-model search per target (seed 1337) come from the first stage and are
reused unchanged. Sections 1-7 are fixed before any second-stage search or measurement is run. Sections 8, 9 and 11
were added later, each before the data it concerns; section 10 records execution deviations; section 12 lists
exploratory additions made after the main results. Results are reported whatever their direction.

## 1. Matched searches

| Item | Value |
|---|---|
| Objectives | (a) per-target latency model from results/predictors.json (unchanged); (b) analytic MACs, target-agnostic |
| Seeds | 1337 (existing latency-model runs), 2027, 3141 |
| Runs | MACs: seeds 1337, 2027, 3141 (3 runs). Latency model: seeds 2027, 3141 x 4 targets (8 runs). Existing seed-1337 latency-model runs are reused unchanged. |
| Budget | population 50, 20 generations, mutation 0.30, crossover 0.50 (1,050 unique architectures per run) |
| Accuracy objective | unchanged: first 2,000 LFW pairs, supernet epoch_7.pt, BN recalibration 200 batches x 128, seed 2025 |
| Matching | same seed gives the same initial random population for both objectives |
| Finalists | the full predicted Pareto front of each run; no manual selection |

## 2. Accuracy endpoints

Primary endpoints, none used by the search:
- LFW held-out: standard folds 5-10 (pairs 2,401-6,000; 6 folds of 600). The search used pairs 1-2,000.
- CFP-FP, AgeDB-30 (existing .bin files).
- XQLFW (cross-quality LFW; official aligned 112x112 release 1.0, converted to faces_emore/xqlfw.bin, standard 10 x 300/300 layout; alignment checked against lfw.bin).
- CALFW, CPLFW (cross-age, cross-pose), if obtained before the evaluation starts.

Full LFW (6,000 pairs) is reported for continuity only and is not used for any claim.
All finalists (first-stage and second-stage) are evaluated with the same BN recalibration as above.
IJB-C is not used: NIST discontinued its distribution on 14 March 2023.

## 3. Latency (unchanged protocol)

Same validation protocol as Stage 11 per target: 1 burn-in + 15 randomized rounds, fixed anchor
(305.9 M MACs) at start/middle/end, thermal and readiness gates, median over rounds.
MACs-search finalists are timed on all four targets.

## 4. Comparison metrics

Per target, per seed, per accuracy endpoint:
1. Measured Pareto front of each run on (measured latency, endpoint accuracy).
2. Hypervolume HV with reference point r = (1.1 x max measured latency over all finalists on that
   target, min endpoint accuracy over all finalists - 0.1 point); report HV(model) - HV(MACs) with a
   95% interval from 5,000 joint round resamples (seed 2025) and its sign across the 3 seeds.
3. Coverage: fraction of each front not dominated by the other front.
4. Secondary: re-ranking regret with the tie rule (as in the first stage), on every endpoint.

Claim rule: "the latency-model objective yields better fronts on target t" only if HV(model) > HV(MACs)
on t for all 3 seeds and the pooled interval excludes zero, on at least two primary endpoints.
Otherwise the paper reports no difference (or the reverse) for t.

## 5. Front robustness

Across seeds: blocks per 100 M MACs, k = 7 share, mean expansion of each front (Supplementary Table S8 metrics),
reported as mean and range over the 3 seeds. The noise simulation in analyses/noise.py is
reported as supporting evidence.

## 6. Stand-alone retraining

Six architectures from the seed-1337 latency-model fronts: fastest, median-latency and most accurate
measured member on PC-CUDA and on Phone-CPU (if an architecture repeats, take the next one),
plus MobileFaceNet. Recipe: identical to the stand-alone teacher. Report all primary endpoints and
Kendall tau between inherited-weight and stand-alone accuracy; check whether each measured front
ordering is preserved.

## 7. Analyses of first-stage data already completed (no new data)

analyses/: nested LOO for latency-model selection; between-target paired bootstrap;
per-round PC-CUDA profiling tau; MACs+blocks baseline; regret on three accuracy axes; noise simulation.

## 8. Data note (added before any second-stage search result existed; endpoints unchanged)

CALFW and CPLFW were obtained from the official releases (whdeng.cn). The released 'aligned images' are 224x224
uncropped rotations and do not match the 112x112 ArcFace crop of lfw.bin (mean-face correlation with lfw.bin
0.62 / 0.71), so both sets were re-aligned from the 250x250 originals with the authors' 5-point landmarks to the
ArcFace 112x112 template (mean-face correlation 0.985 / 0.957). Pairs were re-ordered to 10 folds of 300
positive + 300 negative pairs (official folds). Identity labels checked: 0 positive pairs with different identity,
0 negative pairs with the same identity. Converter: stage2/convert_pairs_to_bin.py.

## 9. Stand-alone retraining details (added before any retraining was run)

Fixed before the smoke test and before any stand-alone result exists.

- Selection (section 6 made exact): seed-1337 latency-model fronts as measured in the first-stage Stage-11 sessions
  (results/stage05: PC-CUDA exec_median_ms, Phone-CPU median_ms). Fastest; median latency = index n//2 of the
  latency-sorted front; most accurate = highest mean over the six primary endpoints (inherited weights). If an
  architecture repeats, the next one in the same ordering is taken. Script: stage2/select_standalone.py.
- Network: exact-size stand-alone network (stage2/standalone_model.py), verified against the supernet slicing
  (identical embeddings) and against the teacher class (identical parameter count for MobileFaceNet).
- Recipe: identical to the stand-alone teacher (24 epochs, batch 512, SGD 0.9 / 5e-4, lr 0.1, warm-up 1,000 steps,
  x0.1 at epochs 10/16/22, ArcFace s=64 m=0.5, AMP, seed 42, same initialisation). Gradient accumulation (effective
  batch 512) is allowed only for a model whose smoke test runs out of memory at batch 512; it is reported per model.
- Reported checkpoint: the last epoch for every model. No checkpoint is chosen on LFW or on any endpoint.
  LFW is evaluated during training for monitoring only. MobileFaceNet: the teacher's last epoch (epoch_23.pt),
  not best.pt, because best.pt was selected on full LFW.
- Evaluation: all seven endpoints with the protocol of section 2, no BN recalibration.
- Analysis: Kendall tau between stand-alone and inherited accuracy (each endpoint and the six-endpoint mean), and,
  inside each measured front, whether the sign of every pairwise accuracy difference (fastest, median, most
  accurate) is preserved. With seven models the tau interval is wide; the pairwise front orderings are the
  primary reading.

## 10. Execution notes (recorded during the measurements)

- PC-CPU session: short power interruption at the start of recorded round 12 (first ~15 candidates 4-5x slower).
  Primary analysis uses all 15 rounds as specified; sensitivity analysis without round 12 gives the same verdict
  (median change <= 1.24%, rank tau 0.995). analyses/out_measured_pc_cpu.txt.
- Phone-GPU session: interrupted by a power cut after recorded round 2 (laptop hibernated). measurement/phone/
  benchmark_phone.ps1 had a latent bug on the -Resume path only (PowerShell unrolled the restored ArrayLists into
  fixed-size arrays: "Collection was of a fixed size"); fixed by returning ",$list" in New-ArrayListFromCsv and
  Select-RowsThroughRound. Measurement code is unchanged; the pre-fix script was kept as a backup (not in this repository).
  The interrupted round is repeated in full, as the resume logic prescribes.

## 11. Micro-batch 256 x accumulation 2 for all six stand-alone models (added after section 9, before any retraining was run)

Basis: speed and memory only. No stand-alone accuracy exists yet and none was used for this decision.

- Observation (60-step smoke tests, RTX 3080 Ti Laptop, 17.18 GB): with micro-batch 512 the PC-CUDA most-accurate model
  reserved 17.0 GB (allocated 14.52 GB), i.e. the whole device, and 17.41 GB in a second configuration, more than the physical
  memory (Windows spilled into shared memory). With micro-batch 256 x accumulation 2 it reserved 9.2 GB.
- Throughput (images/s), batch 512 x1 -> 256 x2: pc_cuda_fastest 1070.6 -> 1091.7 (+2.0%); pc_cuda_most_accurate 910.9 -> 1240.9
  (+36.2%; the 910.9 baseline is the repeat run; an earlier run gave 901.1); phone_cpu_fastest 3404.5 -> 3142.6 (-7.7%);
  phone_cpu_most_accurate 1238.7 -> 1210.0 (-2.3%). Run-to-run variation of the same configuration: about 1%.
  Not measured at accumulation 2: pc_cuda_median_latency, phone_cpu_median_latency.
  (A PYTORCH_CUDA_ALLOC_CONF test, garbage_collection_threshold:0.8,max_split_size_mb:256, was 15% slower and is not used.)
- Rule adopted: threshold -- accumulation 2 is adopted for all six models if no tested model is slower by more than 10%.
  Largest slow-down 7.7% -> adopted. Applying it to every model keeps the six stand-alone networks on one recipe.
- Effective optimizer batch, learning-rate schedule, loss scaling (loss / accum) and everything else are unchanged; the only
  difference from the teacher recipe is that BatchNorm statistics come from 256 samples per forward instead of 512.
  The MobileFaceNet teacher (batch 512, BN on 512) is therefore not trained exactly like the six; reported as a limitation.
  Effect of the BN batch size on accuracy was not measured.
- Resume files record the accumulation value and refuse a mismatch (train_standalone.py).
- Estimated total: about 160 h of continuous training (six models, 12-36 h each).
- The pc_cuda_most_accurate smoke.json at accum 1 in results/stage2/standalone was overwritten by the allocator test; its
  baseline numbers above are taken from the console log.

## 12. Exploratory additions after the main results (added before any of these measurements was run)

Status: not part of sections 1-7. Added after all results of sections 1-7 were known. Reported as exploratory; they
cannot change any verdict of sections 1-7.

(a) Post hoc analyses of existing data (no new measurement): analyses/round_stability.py (per-round tau and
    anchor drift), hv_ref_sensitivity.py (claim rule of section 4 re-applied with other HV reference points),
    hv_convergence.py (search progress per generation from the ledgers).

(b) PC-CUDA runtime experiment: stage2/compiled_runtime_pc_cuda.py. Question: is the low MACs fidelity on PC-CUDA
    caused by per-operator launch overhead of eager execution? Pools: the 42-architecture profiling pool and the 58
    PC-CUDA validation finalists (99 architectures). Modes: SuperNet eager (replicates the article's path), exact-size
    network eager, the same network as a CUDA Graph (same kernels, one launch per forward), and optionally ONNX Runtime
    with the CUDA execution provider (operator fusion; run in a separate environment). Batch 1, fp32, 5 rounds,
    random architecture and mode order per round, anchor at start/middle/end, median over rounds.
    Reading fixed now: the explanation in the article is supported if Kendall tau(MACs, latency) on the 42-pool is
    clearly higher under the CUDA Graph than under eager (paired 95% bootstrap interval of the difference above zero)
    and the 17-block/5-block latency ratio (3.33 under eager) shrinks towards the MACs ratio (0.92). It is contradicted
    if tau(MACs) stays at the eager value. Either outcome is reported.
    ONNX Runtime note: the onnxruntime-gpu wheels on PyPI are built for CUDA 12, the main environment uses torch 2.5.1 with
    CUDA 11.8; they are therefore run in a separate environment (Python 3.11, torch 2.5.1 CPU for the ONNX export,
    onnxruntime-gpu with the nvidia-*-cu12 wheels, loaded by onnxruntime.preload_dlls()).

(c) Stand-alone models: stage2/evaluate_tar_far.py. TAR at FAR = 1e-3 and 1e-2 on every endpoint, threshold set on the
    set's own negative pairs (k = floor(FAR x N_neg) false accepts; k = 3 for 3,000 negatives). FAR = 1e-4 is not
    reported because the sets have too few negative pairs. Reading: whether the within-front orderings of Table 4
    keep their sign under TAR@FAR = 1e-3.
    Addendum (after the first session and before the second): the first PC-CUDA session (5 rounds,
    1 s per measurement, no burn-in or readiness gate, torch 2.5.1 + CUDA 11.8, modes supernet_eager /
    standalone_eager / cudagraph) is kept and reported as run. A second session repeats the experiment under the PC
    protocol of the validation sessions (measurement/final_validation_protocol.json: 1 burn-in + 15 recorded rounds,
    5 s per measurement, 15% warm-up, 90 s preconditioning, readiness gate before every round, 90 s cooling) and adds
    ONNX Runtime 1.20 with the CUDA execution provider (and, if available, TensorRT 10.4) in one process, so all modes
    are paired within rounds. Environment: Python 3.11, torch 2.5.1 + CUDA 12.4, onnxruntime-gpu 1.20.2 (1.20.1 is not on PyPI). The reading
    fixed in (b) applies unchanged; sessions are analysed separately and never pooled.
    Execution note (second session): from recorded round 4 (position ~52) to round 6, every ort_trt measurement failed
    because the script prepended the TensorRT DLL folder to PATH at every session until PATH exceeded the Windows limit
    (163 failed cells, all ort_trt; all other modes unaffected). The run was stopped in round 6, the bug fixed (folder
    registered once per process) and the session resumed with the same command plus --retry-failed: completed rounds
    are skipped, recorded anchors are not repeated, a readiness gate precedes every resumed round, and the failed
    ort_trt cells are measured within their original rounds after the gate. Reported as such.

    Addendum (after the second session and before the third): the second session showed that ONNX Runtime
    (CUDA EP) and TensorRT, although 3.8x and 4.9x faster than eager PyTorch, kept a depth-dominated latency ranking, while
    PyTorch CUDA Graph replay did not. To separate operator fusion from per-launch host overhead, a third session times
    ort_cuda and ort_trt each with and without their own CUDA Graph capture (enable_cuda_graph; trt_cuda_graph_enable),
    plus PyTorch CUDA Graph, under the same protocol (1 burn-in + 15 rounds, gate, cooling). Reading fixed now: if
    per-launch overhead is the cause, MACs tau rises with graph capture within each runtime (paired 95% interval of
    graph minus no-graph above zero). Output checks of all modes are sanity checks only (random weights give embeddings
    of ~1e-6, so they cannot test numerical precision).

    Addendum (before any measurement on the second GPU): a fourth session repeats the second session's
    design on a second laptop GPU (NVIDIA GeForce RTX 4060 Laptop, 8 GB, Ada Lovelace; the first GPU is an RTX 3080 Ti
    Laptop, Ampere) with the same package (LATFaceNAS_portable_rtx4060), the same 99 architectures, the same five paths
    (supernet_eager, standalone_eager, cudagraph, ort_cuda, ort_trt), the same protocol (1 burn-in + 15 rounds, 5 s per
    measurement, gate, cooling) and the same environment (Python 3.11, torch 2.5.1 + CUDA 12.4, onnxruntime-gpu 1.20.2,
    TensorRT 10.4). Only latency is measured; fronts, memberships and endpoint accuracies are those of the article.
    Readings fixed now: (i) MACs tau rises from exact-size eager to CUDA Graph with a paired 95% interval above zero, on
    the 42-pool and on the 58 finalists; (ii) analyses/fronts_from_runtime_session.py applied to the
    supernet-path latencies of this GPU gives "predictor better" (the article's PC-CUDA verdict transfers to a second
    GPU); the same script is reported for every path. On the first GPU (second session, analysed before this
    addendum) the script gave predictor better for supernet path (5 endpoints), exact eager (3), ONNX Runtime (2) and
    TensorRT (2), and MACs better under CUDA Graph (2); for the second GPU these are pre-specified expectations, and
    any departure is reported. (iii) agreement of latency rankings between the two GPUs per path (Kendall tau-b).

(d) Stand-alone models on IJB-C (added before any IJB-C evaluation was run). IJB-C 1:1 verification
    (23,124 templates, 15,658,489 template pairs of which 19,557 genuine, 469,375 face images) for the six
    stand-alone networks and the MobileFaceNet teacher (last epoch), weights of section 9, no BN recalibration.
    Data: NIST stopped distributing IJB-C on 14 March 2023. The copy used is the insightface IJB-C evaluation
    package (loose crops, 5-point landmarks with detector scores, template and pair lists) as mirrored on Kaggle
    (https://www.kaggle.com/datasets/xuanbacdao/face-ibj-c), which states no licence; it is not redistributed here.
    Protocol (stage2/evaluate_ijbc.py, fixed before the first model is scored): faces aligned with the provided
    5-point landmarks (ijbc_name_5pts_score.txt) to the ArcFace 112 x 112 template; image feature = embedding of
    the image plus embedding of its horizontal flip; template features by media averaging and summation over media
    as in the insightface 1:1 evaluation; cosine similarity. Primary configuration N1D1F1 (image features keep
    their norm and are weighted by the detector score; the default of insightface eval_ijbc.py); secondary N0D0F1
    (L2-normalised image features, no detector score; closest to the other endpoints).
    Check before any model is scored: the ROC code applied to the reference scores shipped with the package
    (result/MS1MV2-ResNet100-ArcFace-*.npy) must give TAR@FAR=1e-4 close to the published 95.6% (ArcFace).
    Report TAR at FAR = 1e-6, 1e-5, 1e-4, 1e-3 with a binomial 95% half-width over the genuine pairs. Reading
    fixed now: whether the within-front orderings of Table 4 (fastest, median latency, most accurate) keep their
    sign at TAR@FAR = 1e-4. Caveat: IJB-C identities overlap with MS1MV2 (both include public figures).
    Exploratory; it cannot change any verdict of sections 1-7.
    Check result (run before any model was scored; no model involved): TAR@FAR=1e-4 from the reference scores
    95.64% (TestMode N0D0F0), 96.18% (N1D1F1), 96.27% (N1D1F2); expectation met.
