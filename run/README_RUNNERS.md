# LAT-FaceNAS PowerShell stage launchers

Run from the project root in Windows PowerShell/PowerShell 7. The scripts resolve paths relative to themselves.

Order:

1. `run/00_validate_inputs.ps1`
2. `run/01_profile_pc_cpu.ps1`
3. `run/02_profile_pc_cuda.ps1`
4. `run/03_export_phone_models.ps1`
5. `run/04_profile_phone_cpu.ps1`
6. `run/05_profile_phone_gpu.ps1`
7. `run/06_build_latency_table.ps1`
8. `run/07_build_predictors.ps1`
9. `run/08_validate_predictors.ps1`
10. `run/09_run_search.ps1`
11. `run/10_full_accuracy.ps1`
12. `run/11a_validate_pc_cpu.ps1`, `11b`, `11c`, `11d`
13. `run/12_build_measured_pareto.ps1`

Optional environment variables:

- `LATFACENAS_PYTHON` — Python executable, e.g. `D:\Anaconda3\envs\gpusup\python.exe`
- `LATFACENAS_MS1MV2` — MS1MV2 ImageFolder root
- `LATFACENAS_LFW_BIN` — LFW `.bin`
- `LATFACENAS_CFP_FP_BIN` — CFP-FP `.bin`
- `LATFACENAS_AGEDB30_BIN` — AgeDB-30 `.bin`

Important: these are launchers. The Python/phone benchmark entry points in this package must contain the final canonical implementations; placeholder entry points intentionally stop rather than silently execute an old protocol.


## Checkpoint location
By default runners use `checkpoints\epoch_7.pt`. You may instead pass an absolute path:

```powershell
.\run\00_validate_inputs.ps1 -Checkpoint 'D:\hardware_aware_FR\supernet_ckpt\epoch_7.pt'
```

Or set it once for the current PowerShell session:

```powershell
$env:LATFACENAS_CHECKPOINT='D:\hardware_aware_FR\supernet_ckpt\epoch_7.pt'
```

Do **not** write an absolute path inside `Join-Path $root '...'`.
