# LAT-FaceNAS: third-stage analysis plan (additional search seeds)

Purpose: test the four per-target verdicts of the second stage with more search seeds. The second stage compared
MACs-guided and predictor-guided searches with three seeds (1337, 2027, 3141) under the rule of stage2/PROTOCOL.md
section 4. That rule cannot reach a randomization p-value below 0.25 with three seeds and declares a winner in 38–40%
of simulated cases with no effect (analyses/out_rule_null.txt). This stage adds four seeds and a seed-level test.

Status of this plan. It was written after all second-stage results were known, and the choice of four seeds and of
the seed-level test was informed by them (section 8). It is committed to the public repository, together with the
analysis script of section 6, before the first third-stage search is started; that commit is its time stamp.
Nothing in sections 1–7 is changed after that commit. A later addition goes to section 9 before the data it concerns
exists; a deviation during execution is recorded in section 10. All results are reported whatever their direction,
and the article states that this plan followed the second-stage results.

Everything not stated here is identical to stage 2 (stage2/PROTOCOL.md sections 1–3 and 8): search space, supernet,
predictors, accuracy objective, endpoints, latency protocol, devices and software.

## 1. Searches

| Item | Value |
|---|---|
| New seeds | 4099, 5101, 6151, 7177 (fixed here; never replaced or added to) |
| Objectives | (a) per-target latency predictor, results/predictors.json, unchanged; (b) analytic MACs, target-agnostic |
| Runs | per new seed: 1 MACs run + 4 predictor runs (pc_cuda, pc_cpu, phone_gpu, phone_cpu) = 5; 20 runs in total |
| Budget | population 50, 20 generations, mutation 0.30, crossover 0.50 (1,050 unique architectures per run) |
| Accuracy objective | first 2,000 LFW pairs, supernet epoch_7.pt, BN recalibration 200 batches x 128, seed 2025 |
| Matching | the same seed gives the same initial random population for both objectives |
| Finalists | the full predicted Pareto front of each run; no manual selection |
| Code | stage2/search_matched.py, unchanged; runner stage3/run_seed_searches.ps1 (same calls, new seed list and output folder results/stage3/search); the search-accuracy cache of stage 3 is seeded once from the stage-2 cache, so an architecture keeps one search accuracy across stages |
| Order | MACs runs for the four seeds first, then predictor runs seed by seed |

A run that stops before completing 20 generations is restarted with the same seed and settings, and the completed run
replaces it; the restart is recorded in section 10. No completed run is discarded or repeated for its result.

## 2. Accuracy endpoints

The six primary endpoints of stage 2, unchanged: LFW held-out (folds 5–10, pairs 2,401–6,000), CFP-FP, AgeDB-30,
XQLFW, CALFW, CPLFW (our re-alignment, stage2/PROTOCOL.md section 8). Full LFW is reported for continuity only.
New finalists are scored with stage2/evaluate_endpoints.py, unchanged (runner stage3/run_endpoints.ps1) (inherited weights, BN recalibration 200 x 128,
seed 2025, exponential moving average as in the searchable blocks). Second-stage finalists keep their published
values (results/stage2/endpoint_accuracy.csv) and are not re-scored. An architecture that appears in both stages
takes its stored second-stage value (evaluation cache), so each architecture has one accuracy.

## 3. Latency

Protocol: measurement/final_validation_protocol.json, unchanged (1 burn-in + 15 randomized rounds, fixed anchor of
305.9 M MACs at start, middle and end, readiness gate on the laptop, thermal gate on the phone, median over rounds).
Same devices, runtimes and tools as stage 2 (PC-CUDA and PC-CPU: PyTorch 2.5.1 eager on the supernet path, RTX 3080 Ti
Laptop / Intel Core i9-12900H, 8 threads; Phone-CPU and Phone-GPU: litert-torch 0.9.4 exports, Samsung Galaxy S25
Ultra; full GPU delegation required on Phone-GPU).

Pool of target t (stage3/build_pools.py):
- every finalist of the four new MACs fronts and of the four new predictor fronts for t, deduplicated by architecture
  id, including architectures that were also second-stage finalists (all fronts of a new seed must share one session);
- plus 10 bridge architectures from the second-stage pool of t: sort that pool by its second-stage median latency and
  take the members at ranks round(q x (n − 1)) for q = 0.05, 0.15, …, 0.95; a member already in the new pool is
  replaced by the next rank upwards.

Re-timing the finalists of all seven seeds in one new session per target was considered and not adopted: it would add
about 25–30 h of phone measurement, and the per-seed comparison of section 4 needs only that the two fronts of a seed
share one session, which holds for every seed in both designs.

One session per target, order pc_cuda, pc_cpu, phone_cpu, phone_gpu (stage3/run_latency_validation.ps1: the stage-2 runner
with the stage-3 pool, stage3/build_pools.py, and output folder results/stage3/latency/<t>). An interrupted session is resumed as in stage 2.
Bridge use: Kendall tau-b and median latency ratio (stage 3 / stage 2) between the two sessions on the 10 bridge
architectures, reported as a consistency check. Bridge architectures enter no front, no hypervolume and no verdict.
Diagnostic, fixed now: the sessions of target t are labelled consistent if tau-b >= 0.80 (at most 4 discordant pairs
of 45) and the median ratio lies in [0.95, 1.05]; otherwise they are labelled "between-session shift". Basis: in the
stage-2 sessions, medians from 7 versus 8 random rounds of the same session gave, for the 10 bridge architectures,
tau-b with 5th percentile 0.87 on PC-CUDA (1.00 on PC-CPU and Phone-CPU, 0.91 on Phone-GPU) and ratios within
0.97–1.04; the stage-2 sessions reproduced the first-stage medians with mean ratios 0.97–1.03.
A uniform change of speed between sessions does not affect D (section 4), because the reference latency scales with the
latencies; a change in ranking does. For a target labelled "between-session shift", secondary reading (c), which uses
one session only, is reported in the main text beside the primary verdict; the primary verdict is not replaced.

## 4. Per-seed outcome

For target t, seed s and primary endpoint e:

1. Measured fronts: the non-dominated finalists of the MACs run and of the predictor run of seed s on (median
   measured latency on t, endpoint accuracy e), latencies from the session in which that seed was measured
   (stage 2 for seeds 1337, 2027, 3141; stage 3 for the new seeds).
2. Hypervolume with reference point r = (1.1 x max measured latency over the finalists of that session on t,
   min accuracy on e over the same finalists − 0.1 point), bridge architectures excluded. This is the stage-2
   definition applied within each session.
3. D(t, s, e) = 100 x (HV(predictor) − HV(MACs)) / HV(MACs), from round medians.

For seeds 1337, 2027 and 3141 these are the stage-2 values (analyses/rule_robustness_<t>.json, "seed_pct"), not
recomputed.

The accuracy floor of the reference point (minimum accuracy − 0.1) depends on which finalists a session contains, and
D shrinks as the floor falls (Supplementary Table S10: PC-CUDA seed 1337 on CFP-FP, +92.5% with the pre-specified
floor, +43.0% with a floor 3 points lower). Both floors (stage 2 and stage 3) are therefore reported for every target
and endpoint, and secondary reading (f) repeats the analysis with one floor for all seven seeds.

## 5. Decision rule and readings

Primary (seed-level rule), per target t, with the seven seeds as the unit of replication (n = 7):
- for each endpoint, the mean of D over seeds and its 95% t-interval (6 degrees of freedom);
- "predictor better" on t if the interval lies above zero on at least two of the six endpoints and below zero on none;
  "MACs better" if it lies below zero on at least two and above zero on none; otherwise "no difference"
  (an outcome with intervals on both sides is reported as "no consistent difference").

Reported with the primary rule, for every target and endpoint: the seven values of D, their mean and interval, and the
exact two-sided sign-flip randomization p-value (all 2^7 = 128 sign patterns; smallest attainable 0.016).
No correction is made across the four targets; each target is its own question and all four are reported.

Secondary readings (reported in full, they do not change the primary verdict):
- (a) Single summary: mean of D over the six endpoints per seed; one-sample t-test over seeds, two-sided, alpha 0.05.
- (b) The stage-2 rule applied to all seven seeds (D > 0 in every seed and pooled interval excluding zero, on at least
  two endpoints), pooled intervals from 5,000 joint round resamples (seed 2025) within each session.
- (c) New seeds only (n = 4, one session per target, smallest attainable p 0.125), with the primary rule. Because the
  decision to add seeds was taken after the three-seed results were seen, the seven-seed test can have a somewhat higher
  error rate than the fixed-design value of section 8; reading (c) uses only seeds run after that decision and is
  therefore reported as an independent confirmatory check free of this sequential-testing inflation. With four seeds
  its power is low (section 8), so a missing verdict in (c) is not read as evidence against the primary verdict.
- (d) Without seed 1337, whose predictor runs belong to the first stage (n = 6).
- (e) Accuracy at matched latency budgets (analyses/rule_robustness.py part d definition) per seed, with the primary rule.
- (f) Common accuracy floor: D recomputed for all seven seeds with the floor = minimum accuracy over the finalists of
  both stages on t − 0.1 point (latency reference unchanged, 1.1 x the maximum of each session); then the primary
  rule. Also the HV reference-point variants of analyses/hv_ref_sensitivity.py, per session.
- (g) Without XQLFW, the endpoint where shared identities affected the ranking (rule with at least two of five).
- (h) Re-ranking regret (tie rule) over the stage-3 pool (bridge excluded), per endpoint, as in stage 2.
- (i) Front structure over seven seeds: blocks per 100 M MACs, k = 7 share, mean expansion (mean and range).
- (j) Out-of-sample latency fidelity on the new finalists: Kendall tau-b of MACs, block count and predictor with
  measured latency per target (analyses/fidelity_new_pools.py definitions).
- (k) Symmetric scale: the primary rule applied to L(t, s, e) = 100 x ln(HV(predictor) / HV(MACs)) instead of D.
  D is bounded below by −100% and unbounded above, so one large positive seed can widen the t-interval; L treats a
  gain and a loss of the same ratio alike.

Readings fixed now:
- The second-stage PC-CUDA verdict ("predictor better") is confirmed if the primary rule gives "predictor better" on
  PC-CUDA; it is not confirmed otherwise, and the article then states that the advantage on PC-CUDA did not hold with
  seven seeds.
- The same applies to Phone-GPU and PC-CPU ("MACs better") and to Phone-CPU ("no difference").
- The abstract, results and conclusions are revised to the primary verdicts, whatever they are.
- If the primary verdict on a target differs from reading (f) or (k), both are reported in the main text.

## 6. Analysis code

stage3/analyze_seeds.py reads the stage-2 per-seed values and the stage-3 sessions and endpoint accuracies and writes
results/stage3/analysis/<t>.json and out_seed_level_<t>.txt. Before the first new search it is run on the three existing
seeds alone (n = 3) and must reproduce the published stage-2 per-seed D values exactly (dry run, committed with this
plan). The simulation code behind section 8 is stage3/plan_simulation.py, committed with its output.
Dry-run result (results/stage3/analysis/dryrun_<t>.txt): the recomputed stage-2 D differ from the published values by
at most 7.1 x 10^-15 on all four targets, and the stage-2 rule on the three seeds gives the published verdicts
(PC-CUDA P on 4, PC-CPU M on 2, Phone-GPU M on 4, Phone-CPU none).

## 7. Not changed in this stage

Stand-alone retraining (stage2/PROTOCOL.md sections 6, 9, 11), the runtime experiments and the IJB-C evaluation of the
stand-alone models (stage2/PROTOCOL.md section 12), the profiling pool and the predictors. Front members of the new seeds
are not retrained, and IJB-C is not used for the finalists of any stage.

## 8. Basis for four seeds (planning simulation, exploratory)

stage3/plan_simulation.py, output stage3/out_plan_simulation.txt. Model: per-seed D drawn from a multivariate normal with
each target's stage-2 means and between-seed standard deviations and the between-endpoint correlation of
analyses/rule_null.py (mean off-diagonal 0.47); 60,000 draws per setting, seed 2025. The seed-level rule declares a
direction only if no endpoint points the other way. Null rates are averaged over the four targets; power is in the
direction of the stage-2 verdict, for the observed effect / half of it.

| Seeds | Null rate, stage-2 rule | Null rate, seed-level rule | PC-CUDA | PC-CPU | Phone-GPU |
|---|---|---|---|---|---|
| 3 | 0.391 | 0.057 | 0.48 / 0.18 | 0.22 / 0.10 | 0.45 / 0.17 |
| 4 (reading c) | — | 0.064 | 0.69 / 0.29 | 0.36 / 0.14 | 0.70 / 0.26 |
| 5 | 0.086 | 0.067 | 0.83 / 0.38 | 0.51 / 0.18 | 0.86 / 0.35 |
| 7 | 0.018 | 0.071 | 0.95 / 0.52 | 0.74 / 0.26 | 0.97 / 0.52 |
| 10 | 0.001 | 0.075 | 0.99 / 0.68 | 0.91 / 0.37 | 1.00 / 0.71 |

Variants of the seed-level rule at seven seeds:

| Interval level, endpoints required | Null rate | PC-CUDA | PC-CPU | Phone-GPU |
|---|---|---|---|---|
| 95%, at least 2 of 6 (adopted) | 0.071 | 0.95 / 0.52 | 0.74 / 0.26 | 0.97 / 0.52 |
| 97.5%, at least 2 of 6 | 0.033 | 0.87 / 0.36 | 0.58 / 0.15 | 0.91 / 0.34 |
| 98%, at least 2 of 6 | 0.026 | 0.83 / 0.31 | 0.53 / 0.13 | 0.88 / 0.30 |
| 99%, at least 2 of 6 | 0.011 | 0.68 / 0.19 | 0.36 / 0.07 | 0.75 / 0.17 |
| 95%, at least 3 of 6 | 0.027 | 0.74 / 0.23 | 0.47 / 0.10 | 0.84 / 0.26 |

The 95% / two-endpoint version is kept: it has the same structure as the stage-2 rule (at least two endpoints), and the
stricter versions lose about a third of the power in the cautious case for a null rate 2–5 points lower. Its null rate
of about 7% is stated in the article; secondary reading (a) has an exact 5% level.

Power of the stage-2 rule for the observed PC-CUDA effect falls with more seeds (0.94 at 3, 0.72 at 7, 0.44 at 12)
because it requires every seed to agree; hence the seed-level rule. Means estimated from three seeds are likely to
overstate the true effects, so the "half" column is the cautious case. These null rates assume a design fixed in
advance; the decision to add seeds was taken after the three-seed results (see reading (c) in section 5).
Expected cost at seven seeds: 20 searches (about 3 h each), about 90 architectures per target to time
(about 39 h in total, mostly on the phone) and about 1.6 h of endpoint scoring.

## 9. Additions before the data they concern

(none)

## 10. Execution notes

Recorded as they happened; none of them changes a setting of section 3 or a rule of section 5.

1. Operating system of the PC sessions. Both stage-3 PC sessions (PC-CUDA, PC-CPU) ran on Windows build
   10.0.26300; the stage-2 PC sessions ran on build 10.0.26200 (platform field of each provenance.json).
   Hardware, drivers' settings, the measurement protocol file, the benchmark scripts and the checkpoint are
   unchanged. The bridge architectures (section 4) exist to detect the effect of such a change.
2. PC-CPU bridge. Kendall tau-b between the stage-2 and stage-3 medians of the 10 bridge architectures = 1.000,
   median ratio stage 3 / stage 2 = 1.108, outside [0.95, 1.05]. Under the rule fixed in section 5 the target is
   labelled "between-session shift", and reading (c) (new seeds only) is reported in the main text beside the
   primary verdict for PC-CPU. D is unaffected by a uniform change of speed.
3. Phone-CPU, first start. The runner stopped before any measurement with "Exactly one authorized Android device is
   required" (adb authorisation). After the phone was authorised the session was started from the beginning;
   no measurement existed before that start.
4. Phone-GPU, first start. The adb server on the PC stopped while the models were being copied to the phone
   ("cannot connect to daemon at tcp:5037"), after about 88 of 99 files and before burn-in. session_state.json
   recorded 0 burn-in and 0 recorded rounds. adb was restarted and the runner was resumed with -Resume, which
   deletes the copies on the phone, copies and verifies all 99 files again and starts at burn-in round 1.
   All 1,616 benchmark runs of the session report full delegation (every graph: "Replacing N out of N node(s)",
   one partition); the configuration recorded in provenance.json is identical to that of the stage-2 Phone-GPU
   session.
