param(
    [Parameter(Mandatory=$true)][ValidateSet('pc_cpu','pc_cuda')][string]$Target,
    [string]$Checkpoint = '',
    [string]$PocketNetRepo = 'D:\hardware_aware_FR\PocketNet',
    [string]$EdgeFaceRepo = 'D:\hardware_aware_FR\edgeface',
    [string]$BaselineCkpt = '',
    [switch]$PreflightOnly,
    [switch]$Resume
)

# Stage 13 - competitors on the laptop under the unchanged Stage-11 protocol (benchmark_pc.py).
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot

$protocolPath = Join-Path $root 'measurement\final_validation_protocol.json'
Require-File $protocolPath
$protocol = Get-Content -LiteralPath $protocolPath -Raw -Encoding UTF8 | ConvertFrom-Json

$label = if ($Target -eq 'pc_cpu') { 'PC-CPU' } else { 'PC-CUDA' }
$device = if ($Target -eq 'pc_cpu') { 'cpu' } else { 'cuda' }
Write-StageHeader "Stage 13 - Competitors on $label (unified Stage-11 protocol)"

$ckpt = Resolve-Checkpoint $root $Checkpoint
Assert-RealCheckpoint $ckpt

$script = Join-Path $root 'measurement\pc\benchmark_pc_competitors.py'
$anchorPool = Join-Path $root 'frozen\diverse_archs.json'
$out = Join-Path $root "results\stage13_competitors\$Target"
Require-File $script
Require-File $anchorPool
Require-File (Join-Path $root "results\stage06\pareto_$Target.csv")
Require-File (Join-Path $root "results\stage03\$Target.json")
if (-not (Test-Path (Join-Path $PocketNetRepo 'backbones'))) { throw "Invalid PocketNet repo: $PocketNetRepo" }
if (-not (Test-Path (Join-Path $EdgeFaceRepo 'backbones'))) { throw "Invalid EdgeFace repo: $EdgeFaceRepo" }
Require-Directory $out

$c = $protocol.common
$p = $protocol.pc

$args = @(
    $script,
    '--target', $Target,
    '--pocketnet-repo', $PocketNetRepo,
    '--edgeface-repo', $EdgeFaceRepo
)
if ($BaselineCkpt) { $args += @('--baseline-ckpt', $BaselineCkpt) }
$args += @(
    '--',
    '--supernet', $ckpt,
    '--device', $device,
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
    '--no-e2e'
)
if ($Target -eq 'pc_cpu') {
    $args += @('--threads', "$($p.cpu_threads)")
}
else {
    $args += @(
        '--cuda-precondition-s', "$($p.cuda_precondition_s)",
        '--stability-samples', "$($p.cuda_stability_samples)",
        '--stability-spread-pct', "$($p.cuda_stability_spread_pct)",
        '--stability-interval-s', "$($p.cuda_stability_interval_s)",
        '--stability-max-wait-s', "$($p.cuda_stability_max_wait_s)",
        '--stability-target-ms', "$($p.cuda_stability_target_ms)"
    )
}
if ($PreflightOnly) { $args += '--dry-run' }
if ($Resume) { $args += '--resume' }

Write-Host "[PROTOCOL] $($protocol.protocol_version) (unchanged Stage-11 code path)"
Write-Host "[TARGET] $label | 8 competitors + in-run LAT-FaceNAS controls | rounds=$($c.recorded_rounds) + burn-in=$($c.burn_in_rounds)"
Invoke-Python $args
