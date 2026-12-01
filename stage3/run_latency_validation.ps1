# Third stage: measured latency of the stage-3 pools (stage3\PROTOCOL.md section 3).
# Identical protocol and tools to the second stage (measurement\final_validation_protocol.json,
# measurement\pc\benchmark_pc.py, measurement\phone\export_tflite.py + benchmark_phone.ps1, fixed external anchor from
# frozen\diverse_archs.json). Only the candidate pool and the output folder change (results\stage3\latency).
#
# Order:
#   python stage3\build_pools.py                                  (once; writes results\stage3\latency\pools)
#   ...\run_latency_validation.ps1 -Target pc_cuda -PreflightOnly    (checks inputs, measures nothing)
#   ...\run_latency_validation.ps1 -Target pc_cuda
#   ...\run_latency_validation.ps1 -Target pc_cpu
#   ...\run_latency_validation.ps1 -Target phone_cpu -ExportOnly     (WSL TFLite export), then without -ExportOnly
#   ...\run_latency_validation.ps1 -Target phone_gpu -ExportOnly, then without -ExportOnly
# Interrupted run: repeat the same command with -Resume.
param(
    [Parameter(Mandatory = $true)][ValidateSet('pc_cuda', 'pc_cpu', 'phone_cpu', 'phone_gpu')][string]$Target,
    [string]$Checkpoint = '',
    [switch]$ExportOnly,
    [switch]$ForceExport,
    [switch]$PreflightOnly,
    [switch]$Resume,
    [string]$WslDistro = '',
    [string]$WslPython = ''
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\run\_common.ps1')
$root = Get-ProjectRoot

$protocolPath = Join-Path $root 'measurement\final_validation_protocol.json'
Require-File $protocolPath
$protocol = Get-Content -LiteralPath $protocolPath -Raw -Encoding UTF8 | ConvertFrom-Json
$c = $protocol.common

Write-StageHeader "Phase 3b - measured latency: $Target (third-stage pool)"

$ckpt = Resolve-Checkpoint $root $Checkpoint
Assert-RealCheckpoint $ckpt

$pool = Join-Path $root "results\stage3\latency\pools\$Target.json"
$anchorPool = Join-Path $root 'frozen\diverse_archs.json'
$out = Join-Path $root "results\stage3\latency\$Target"
Require-File $pool 'third-stage pool (run: python stage3\build_pools.py)'
Require-File $anchorPool
Require-Directory $out

$poolObj = Get-Content -LiteralPath $pool -Raw -Encoding UTF8 | ConvertFrom-Json
$count = @($poolObj.pareto).Count
if ($count -lt 1) { throw "Third-stage pool for $Target is empty." }

# ---------------------------------------------------------------- PC targets
if ($Target -like 'pc_*') {
    $p = $protocol.pc
    $script = Join-Path $root 'measurement\pc\benchmark_pc.py'
    Require-File $script
    $pyArgs = @(
        $script,
        '--supernet', $ckpt,
        '--archs', $pool,
        '--device', $(if ($Target -eq 'pc_cuda') { 'cuda' } else { 'cpu' }),
        '--out-dir', $out,
        '--rounds', "$($c.recorded_rounds)",
        '--burn-in-rounds', "$($c.burn_in_rounds)",
        '--seed', "$($c.base_seed)",
        '--target-ms', "$($p.target_ms)",
        '--cool-s', "$($p.cool_s)",
        '--min-iters', "$($p.min_iters)",
        '--max-iters', "$($p.max_iters)",
        '--warmup-frac', "$($p.warmup_frac)",
        '--min-warmup', "$($p.min_warmup)",
        '--anchor-archs', $anchorPool,
        '--anchor-id-prefix', "$($c.anchor_arch_id_prefix)",
        '--tau-tol', "$($c.tau_tolerance)",
        '--min-agreement', "$($c.min_inter_round_agreement)",
        '--max-anchor-drift', "$($c.anchor_drift_informational_pct)",
        '--bootstrap-reps', "$($c.bootstrap_reps)",
        '--bootstrap-seed', "$($c.bootstrap_seed)",
        '--expect-n', "$count",
        '--no-e2e'
    )
    if ($Target -eq 'pc_cpu') {
        $pyArgs += @('--threads', "$($p.cpu_threads)")
    } else {
        $pyArgs += @(
            '--cuda-precondition-s', "$($p.cuda_precondition_s)",
            '--stability-samples', "$($p.cuda_stability_samples)",
            '--stability-spread-pct', "$($p.cuda_stability_spread_pct)",
            '--stability-interval-s', "$($p.cuda_stability_interval_s)",
            '--stability-max-wait-s', "$($p.cuda_stability_max_wait_s)",
            '--stability-target-ms', "$($p.cuda_stability_target_ms)"
        )
    }
    if ($PreflightOnly) { $pyArgs += '--dry-run' }
    if ($Resume) { $pyArgs += '--resume' }
    Write-Host "[PROTOCOL] $($protocol.protocol_version)"
    Write-Host "[TARGET] $Target | candidates=$count | rounds=$($c.recorded_rounds) + burn-in=$($c.burn_in_rounds)"
    Invoke-Python $pyArgs
    return
}

# ---------------------------------------------------------------- Phone targets
$p = $protocol.phone
$e = $protocol.phone_export
$exporter = Join-Path $root 'measurement\phone\export_tflite.py'
$bench = Join-Path $root 'measurement\phone\benchmark_phone.ps1'
$exportDir = Join-Path $root "results\stage3\latency\phone_exports\$Target"
$manifest = Join-Path $exportDir 'manifest.json'
Require-File $exporter
Require-File $bench
if (-not $WslDistro) { $WslDistro = [string]$e.wsl_distro }
if (-not $WslPython) { $WslPython = [string]$e.wsl_python }

function Invoke-WslArgs([string[]]$CommandArgs) {
    $wa = @()
    if ($WslDistro) { $wa += @('-d', $WslDistro) }
    $wa += '--'
    $wa += $CommandArgs
    & wsl.exe @wa
    if ($LASTEXITCODE -ne 0) { throw "WSL command failed with exit code $LASTEXITCODE" }
}
function Convert-ToWslPath([string]$WindowsPath) {
    $resolved = (Resolve-Path -LiteralPath $WindowsPath).Path
    if ($resolved -match '^([A-Za-z]):\\(.*)$') {
        return "/mnt/$($Matches[1].ToLowerInvariant())/$($Matches[2] -replace '\\', '/')"
    }
    throw "Phone export requires files on a Windows drive mounted in WSL. Unsupported path: $resolved"
}

if ($ExportOnly) {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { throw 'wsl.exe was not found.' }
    if (-not $WslPython) { throw 'Set -WslPython or phone_export.wsl_python in the protocol file.' }
    if (Test-Path -LiteralPath $exportDir) {
        $existing = @(Get-ChildItem -LiteralPath $exportDir -Force -ErrorAction SilentlyContinue)
        if ($existing.Count -gt 0) {
            if (-not $ForceExport) { throw "Export directory is not empty: $exportDir. Use -ForceExport for an intentional clean re-export." }
            Remove-Item -LiteralPath $exportDir -Recurse -Force
        }
    }
    New-Item -ItemType Directory -Force -Path $exportDir | Out-Null
    Write-Host "[PROTOCOL] $($protocol.protocol_version)"
    Write-Host "[EXPORT] $Target | candidates=$count | WSL Python=$WslPython"
    Invoke-WslArgs @(
        $WslPython, (Convert-ToWslPath $exporter),
        '--supernet', (Convert-ToWslPath $ckpt),
        '--archs', (Convert-ToWslPath $pool),
        '--out-dir', (Convert-ToWslPath $exportDir),
        '--expect', "$count",
        '--purpose', 'final_validation',
        '--anchor-archs', (Convert-ToWslPath $anchorPool),
        '--anchor-id-prefix', "$($c.anchor_arch_id_prefix)"
    )
    Require-File $manifest
    Write-Host "[OK] export prepared: $manifest" -ForegroundColor Green
    return
}

Require-File $manifest 'export manifest (run first with -ExportOnly)'
$benchArgs = @{
    Mode = $(if ($Target -eq 'phone_gpu') { 'gpu' } else { 'cpu' })
    Manifest = $manifest
    Architectures = $pool
    OutDir = $out
    Adb = [string]$p.adb
    Bench = [string]$p.benchmark_remote
    PhoneTmp = [string]$p.phone_tmp
    Rounds = [int]$c.recorded_rounds
    BurnInRounds = [int]$c.burn_in_rounds
    Warmup = [int]$p.warmup_runs
    WarmupMinSecs = [double]$p.warmup_min_secs
    Runs = [int]$p.timed_runs
    MinSecs = [double]$p.min_secs
    Threads = [int]$p.cpu_threads
    ApMaxC = [double]$p.thermal_ap_max_c
    SkinMaxC = [double]$p.thermal_skin_max_c
    GateSampleSec = [int]$p.thermal_sample_sec
    GateConsecutiveSamples = [int]$p.thermal_consecutive_samples
    GateSettleSec = [int]$p.thermal_settle_sec
    GateMaxWaitSec = [int]$p.thermal_max_wait_sec
    BaseSeed = [int]$c.base_seed
    AnchorArchIdPrefix = [string]$c.anchor_arch_id_prefix
    TauTolerance = [double]$c.tau_tolerance
    MinAgreement = [double]$c.min_inter_round_agreement
    AnchorDriftInformationalPct = [double]$c.anchor_drift_informational_pct
    BootstrapReps = [int]$c.bootstrap_reps
    BootstrapSeed = [int]$c.bootstrap_seed
}
if ($PreflightOnly) { $benchArgs.PreflightOnly = $true }
if ($Resume) { $benchArgs.Resume = $true }
Write-Host "[PROTOCOL] $($protocol.protocol_version)"
Write-Host "[TARGET] $Target | candidates=$count | rounds=$($c.recorded_rounds) + burn-in=$($c.burn_in_rounds)"
& $bench @benchArgs
