param(
    [Parameter(Mandatory=$true)][ValidateSet('phone_cpu','phone_gpu')][string]$Target,
    [switch]$PreflightOnly,
    [switch]$Resume
)

# Stage 13 - competitors on the phone under the Stage-11 protocol (thermal gate, 1 burn-in + 15 rounds,
# fixed anchor start/mid/end). GPU: anchor/controls must be fully delegated; competitor delegation is recorded.
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
$protocol = Get-Content -LiteralPath (Join-Path $root 'measurement\final_validation_protocol.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$c = $protocol.common
$p = $protocol.phone

$label = if ($Target -eq 'phone_cpu') { 'Phone-CPU' } else { 'Phone-GPU' }
Write-StageHeader "Stage 13 - Competitors on $label (unified Stage-11 protocol)"

$bench = Join-Path $root 'measurement\phone\benchmark_phone_competitors.ps1'
$manifest = Join-Path $root "results\stage13_competitors\phone_exports\$Target\manifest.json"
$out = Join-Path $root "results\stage13_competitors\$Target"
Require-File $bench
Require-File $manifest
Require-Directory $out

$args = @{
    Mode = if ($Target -eq 'phone_cpu') { 'cpu' } else { 'gpu' }
    Manifest = $manifest
    OutDir = $out
    Adb = [string]$p.adb
    Bench = [string]$p.benchmark_remote
    PhoneTmp = ([string]$p.phone_tmp) + '_competitors'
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
if ($PreflightOnly) { $args.PreflightOnly = $true }
if ($Resume) { $args.Resume = $true }

Write-Host "[PROTOCOL] $($protocol.protocol_version) (Stage-11 phone protocol, competitor mode)"
& $bench @args
