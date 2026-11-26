param(
    [string]$Checkpoint = '',
    [switch]$ExportOnly,
    [switch]$ForceExport,
    [switch]$PreflightOnly,
    [switch]$Resume,
    [string]$WslDistro = '',
    [string]$WslPython = ''
)

. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot

$protocolPath = Join-Path $root 'measurement\final_validation_protocol.json'
Require-File $protocolPath
$protocol = Get-Content -LiteralPath $protocolPath -Raw -Encoding UTF8 | ConvertFrom-Json

Write-StageHeader 'Stage 11d - Real-hardware validation: Phone-GPU candidates'

$ckpt = Resolve-Checkpoint $root $Checkpoint
Assert-RealCheckpoint $ckpt

$exporter = Join-Path $root 'measurement\phone\export_tflite.py'
$bench = Join-Path $root 'measurement\phone\benchmark_phone.ps1'
$front = Join-Path $root 'results\stage03\phone_gpu.json'
$anchorPool = Join-Path $root 'frozen\diverse_archs.json'
$exportDir = Join-Path $root 'results\stage05\phone_exports\phone_gpu'
$manifest = Join-Path $exportDir 'manifest.json'
$out = Join-Path $root 'results\stage05\phone_gpu'

Require-File $exporter
Require-File $bench
Require-File $front
Require-File $anchorPool
Require-Directory $out

$frontObj = Get-Content -LiteralPath $front -Raw -Encoding UTF8 | ConvertFrom-Json
$count = @($frontObj.pareto).Count
if ($count -lt 1) { throw 'Phone-GPU Stage-09 front is empty.' }

$c = $protocol.common
$p = $protocol.phone
$e = $protocol.phone_export

if (-not $WslDistro) { $WslDistro = [string]$e.wsl_distro }
if (-not $WslPython) { $WslPython = [string]$e.wsl_python }

function Invoke-WslArgs([string[]]$CommandArgs) {
    $wa = @()
    if ($WslDistro) {
        $wa += @('-d', $WslDistro)
    }
    $wa += '--'
    $wa += $CommandArgs
    & wsl.exe @wa
    if ($LASTEXITCODE -ne 0) {
        throw "WSL command failed with exit code $LASTEXITCODE"
    }
}

function Convert-ToWslPath([string]$WindowsPath) {
    # Use the same conversion strategy as the canonical Stage-03 runner.
    # Do not pass Windows backslashes through `wslpath` from PowerShell:
    # they can be consumed as escape characters before wslpath sees them.
    $resolved = (Resolve-Path -LiteralPath $WindowsPath).Path
    if ($resolved -match '^([A-Za-z]):\\(.*)$') {
        $drive = $Matches[1].ToLowerInvariant()
        $tail = $Matches[2] -replace '\\', '/'
        return "/mnt/$drive/$tail"
    }
    throw "Stage 11 phone export requires files on a Windows drive mounted in WSL. Unsupported path: $resolved"
}

if ($ExportOnly) {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
        throw 'wsl.exe was not found.'
    }
    if (-not $WslPython) {
        throw 'Set -WslPython or measurement.final_validation_protocol.json -> phone_export.wsl_python.'
    }

    if (Test-Path -LiteralPath $exportDir) {
        $existing = @(Get-ChildItem -LiteralPath $exportDir -Force -ErrorAction SilentlyContinue)
        if ($existing.Count -gt 0) {
            if (-not $ForceExport) {
                throw "Export directory is not empty: $exportDir. Use -ForceExport only for an intentional clean re-export."
            }
            Remove-Item -LiteralPath $exportDir -Recurse -Force
        }
    }
    New-Item -ItemType Directory -Force -Path $exportDir | Out-Null

    $wslExporter = Convert-ToWslPath $exporter
    $wslCkpt = Convert-ToWslPath $ckpt
    $wslFront = Convert-ToWslPath $front
    $wslAnchor = Convert-ToWslPath $anchorPool
    $wslOut = Convert-ToWslPath $exportDir

    Write-Host "[PROTOCOL] $($protocol.protocol_version)"
    Write-Host "[EXPORT] Phone-GPU | candidates=$count | WSL Python=$WslPython"

    Invoke-WslArgs @(
        $WslPython,
        $wslExporter,
        '--supernet', $wslCkpt,
        '--archs', $wslFront,
        '--out-dir', $wslOut,
        '--expect', "$count",
        '--purpose', 'final_validation',
        '--anchor-archs', $wslAnchor,
        '--anchor-id-prefix', "$($c.anchor_arch_id_prefix)"
    )

    Require-File $manifest
    Write-Host "[OK] final-validation export prepared: $manifest" -ForegroundColor Green
    return
}

Require-File $manifest

$args = @{
    Mode = 'gpu'
    Manifest = $manifest
    Architectures = $front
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

if ($PreflightOnly) {
    $args.PreflightOnly = $true
}
if ($Resume) {
    $args.Resume = $true
}

Write-Host "[PROTOCOL] $($protocol.protocol_version)"
Write-Host "[TARGET] Phone-GPU | candidates=$count | rounds=$($c.recorded_rounds) + burn-in=$($c.burn_in_rounds)"
& $bench @args
