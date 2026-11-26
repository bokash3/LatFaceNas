# Second-stage runners

Read PROTOCOL.md first. Run in this order from PowerShell (each step is resumable):

1. `run_endpoints.ps1`         - accuracy of the 40 first-stage finalists (+ inherited MobileFaceNet) on the new endpoints (~1 h). Sanity check: lfw_full / cfp_fp / agedb_30 should match results/stage04/full_accuracy.csv within ~0.1 point.
2. `run_matched_searches.ps1`  - 3 MACs searches + 8 latency-model searches (~2-3 h each; stop/restart any time).
3. `run_endpoints.ps1` again   - evaluates only the new finalists.
4. Latency validation of the new finalists - runner added after step 2 (needs the fronts).

Outputs go to results/stage2/ only; canonical results/stage0x files are never modified.

## Data preparation (CALFW, CPLFW, XQLFW)
python stage2\convert_pairs_to_bin.py --zip <calfw.zip|cplfw.zip> --name <calfw|cplfw> --lfw-bin <lfw.bin> --mode landmarks --out-bin <name>.bin
(--mode compare writes the alignment check images to results\stage2\align_check.)
