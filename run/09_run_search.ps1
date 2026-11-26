param(
    [string]$Checkpoint = '',
    [ValidateSet('all','phone_gpu','phone_cpu','pc_cpu','pc_cuda')][string]$Target='all',
    [string]$Ms1mRoot = 'D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$LfwBin = 'D:\hardware_aware_FR\faces_emore\lfw.bin',
    [switch]$PreflightOnly,
    [switch]$Resume
)

. (Join-Path $PSScriptRoot '_common.ps1')

$root = Get-ProjectRoot
Write-StageHeader 'Stage 09 - Per-device evolutionary search'

$script = Join-Path $root 'search\run_search.py'
Require-File $script

$ckpt = Resolve-Checkpoint $root $Checkpoint
Assert-RealCheckpoint $ckpt

$pred = Join-Path $root 'results\predictors.json'
Require-File $pred

if (-not $Ms1mRoot) { $Ms1mRoot = $env:LATFACENAS_MS1MV2 }
if (-not $LfwBin)    { $LfwBin    = $env:LATFACENAS_LFW_BIN }

if (-not $Ms1mRoot) { throw 'Set -Ms1mRoot or LATFACENAS_MS1MV2.' }
if (-not $LfwBin)    { throw 'Set -LfwBin or LATFACENAS_LFW_BIN.' }

if (-not (Test-Path -LiteralPath $Ms1mRoot -PathType Container)) {
    throw "MS1MV2 root not found or is not a directory: $Ms1mRoot"
}
Require-File $LfwBin 'LFW bin'

$out = Join-Path $root 'results\stage03'
Require-Directory $out

$targets = if ($Target -eq 'all') {
    @('phone_gpu','phone_cpu','pc_cpu','pc_cuda')
} else {
    @($Target)
}

$deviceMap = @{
    'phone_gpu' = 'Phone-GPU'
    'phone_cpu' = 'Phone-CPU'
    'pc_cpu'    = 'PC-torch-cpu'
    'pc_cuda'   = 'PC-torch-cuda'
}

function Get-Sha256Lower([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Test-CompletedTarget {
    param(
        [Parameter(Mandatory=$true)][string]$TargetName,
        [Parameter(Mandatory=$true)][string]$OutputPath,
        [Parameter(Mandatory=$true)][string]$PredictorSha,
        [Parameter(Mandatory=$true)][string]$CheckpointSha
    )

    if (-not (Test-Path -LiteralPath $OutputPath -PathType Leaf)) {
        return $false
    }

    try {
        $doc = Get-Content -LiteralPath $OutputPath -Raw -Encoding UTF8 | ConvertFrom-Json
    } catch {
        Write-Host "[RESUME] ${TargetName}: existing output is not valid JSON -> rerun" -ForegroundColor Yellow
        return $false
    }

    $expectedDevice = $deviceMap[$TargetName]

    if ($doc.status -ne 'PREDICTED_FRONT_ONLY') {
        Write-Host "[RESUME] ${TargetName}: status is not complete -> rerun" -ForegroundColor Yellow
        return $false
    }

    if ($doc.device -ne $expectedDevice) {
        Write-Host "[RESUME] ${TargetName}: device mismatch in output -> rerun" -ForegroundColor Yellow
        return $false
    }

    if (-not $doc.stats -or [int]$doc.stats.generations_completed -ne 20) {
        Write-Host "[RESUME] ${TargetName}: generations_completed != 20 -> rerun" -ForegroundColor Yellow
        return $false
    }

    if (-not $doc.pareto -or @($doc.pareto).Count -lt 1) {
        Write-Host "[RESUME] ${TargetName}: Pareto front is empty -> rerun" -ForegroundColor Yellow
        return $false
    }

    if (-not $doc.provenance) {
        Write-Host "[RESUME] ${TargetName}: provenance missing -> rerun" -ForegroundColor Yellow
        return $false
    }

    if ($doc.provenance.predictor_sha256 -and
        $doc.provenance.predictor_sha256.ToString().ToLowerInvariant() -ne $PredictorSha) {
        Write-Host "[RESUME] ${TargetName}: predictor SHA changed -> rerun" -ForegroundColor Yellow
        return $false
    }

    if ($doc.provenance.supernet_sha256 -and
        $doc.provenance.supernet_sha256.ToString().ToLowerInvariant() -ne $CheckpointSha) {
        Write-Host "[RESUME] ${TargetName}: checkpoint SHA changed -> rerun" -ForegroundColor Yellow
        return $false
    }

    return $true
}

function Invoke-Stage09Preflight {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host "Stage 09 - Preflight validation" -ForegroundColor Cyan
    Write-Host "========================================================================" -ForegroundColor Cyan

    $script:PreflightFailed = $false

    function Pass([string]$Message) {
        Write-Host "[PASS] $Message" -ForegroundColor Green
    }

    function Fail([string]$Message) {
        Write-Host "[FAIL] $Message" -ForegroundColor Red
        $script:PreflightFailed = $true
    }

    # Files and directories.
    if (Test-Path -LiteralPath $script -PathType Leaf) { Pass "search implementation exists" }
    else { Fail "search implementation missing: $script" }

    if (Test-Path -LiteralPath $ckpt -PathType Leaf) { Pass "checkpoint exists" }
    else { Fail "checkpoint missing: $ckpt" }

    if (Test-Path -LiteralPath $pred -PathType Leaf) { Pass "predictors.json exists" }
    else { Fail "predictors.json missing: $pred" }

    if (Test-Path -LiteralPath $Ms1mRoot -PathType Container) { Pass "MS1MV2 root exists" }
    else { Fail "MS1MV2 root missing: $Ms1mRoot" }

    if (Test-Path -LiteralPath $LfwBin -PathType Leaf) { Pass "lfw.bin exists" }
    else { Fail "lfw.bin missing: $LfwBin" }

    # Output directory writable.
    try {
        $probe = Join-Path $out (".stage09_write_probe_{0}.tmp" -f [guid]::NewGuid().ToString("N"))
        Set-Content -LiteralPath $probe -Value "ok" -Encoding ASCII
        Remove-Item -LiteralPath $probe -Force
        Pass "output directory is writable"
    } catch {
        Fail "output directory is not writable: $out"
    }

    # Predictor artifact schema.
    try {
        $pdoc = Get-Content -LiteralPath $pred -Raw -Encoding UTF8 | ConvertFrom-Json
        foreach ($t in @('phone_gpu','phone_cpu','pc_cpu','pc_cuda')) {
            $dev = $deviceMap[$t]
            $m = $pdoc.PSObject.Properties[$dev].Value
            if (-not $m) {
                Fail "predictor missing device entry: $dev"
                continue
            }
            if (-not $m.type) { Fail "$dev predictor type missing" }
            if ($null -eq $m.safety_floor_ms -and $null -eq $m.floor_ms) {
                Fail "$dev safety floor missing"
            }
            if ($null -eq $m.measured_min_ms) {
                Write-Host "[WARN] $dev measured_min_ms missing (older artifact format)" -ForegroundColor Yellow
            }
            if ($null -eq $m.safety_margin_pct) {
                Write-Host "[WARN] $dev safety_margin_pct missing (older artifact format)" -ForegroundColor Yellow
            }
        }
        Pass "predictor JSON schema readable for four devices"
    } catch {
        Fail "predictor JSON could not be parsed/validated: $($_.Exception.Message)"
    }

    # Python import/CLI smoke test. Because imports happen before argparse exits,
    # this catches missing project modules and missing Python dependencies.
    try {
        Invoke-Python @($script, '--help')
        Pass "Python search module/import smoke test"
    } catch {
        Fail "Python search module/import smoke test failed: $($_.Exception.Message)"
    }

    # Check checkpoint structure and CUDA visibility without starting the expensive search.
    # Use a temporary .py file instead of `python -c` so PowerShell cannot strip embedded quotes.
    $pyCheckPath = Join-Path $out '.stage09_preflight_check.py'
    $pyCheck = @'
import sys
import torch

p = sys.argv[1]
ck = torch.load(p, map_location="cpu")
assert isinstance(ck, dict), "checkpoint is not a dict"
assert "net" in ck, "checkpoint has no 'net' key"

print("[PY-CHECK] checkpoint epoch =", ck.get("epoch", "?"))
print("[PY-CHECK] CUDA available =", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[PY-CHECK] CUDA device =", torch.cuda.get_device_name(0))
'@
    try {
        Set-Content -LiteralPath $pyCheckPath -Value $pyCheck -Encoding UTF8
        Invoke-Python @($pyCheckPath, $ckpt)
        Pass "checkpoint structure and Python/Torch runtime"
    } catch {
        Fail "checkpoint/Torch runtime check failed: $($_.Exception.Message)"
    } finally {
        if (Test-Path -LiteralPath $pyCheckPath) {
            Remove-Item -LiteralPath $pyCheckPath -Force -ErrorAction SilentlyContinue
        }
    }

    # Hashes are also used by Resume verification.
    try {
        $predSha = Get-Sha256Lower $pred
        $ckptSha = Get-Sha256Lower $ckpt
        Pass ("predictor SHA256 {0}" -f $predSha.Substring(0,12))
        Pass ("checkpoint SHA256 {0}" -f $ckptSha.Substring(0,12))
    } catch {
        Fail "could not compute provenance hashes"
    }

    if ($script:PreflightFailed) {
        Write-Host ""
        throw "STAGE 09 PREFLIGHT FAILED. Fix the failed checks before running the search."
    }

    Write-Host ""
    Write-Host "STAGE 09 PREFLIGHT: PASS" -ForegroundColor Green
    Write-Host "All static/runtime checks completed. This greatly reduces avoidable mid-run failures," -ForegroundColor Green
    Write-Host "but no preflight can guarantee against later OS/GPU/power interruptions." -ForegroundColor DarkYellow
}

# Always run preflight first. With -PreflightOnly, stop after validation.
Invoke-Stage09Preflight
if ($PreflightOnly) {
    Write-Host ""
    Write-Host "[DONE] Preflight-only mode; no evolutionary search was started." -ForegroundColor Green
    return
}

$predSha = Get-Sha256Lower $pred
$ckptSha = Get-Sha256Lower $ckpt

foreach ($t in $targets) {
    $outputPath = Join-Path $out "$t.json"

    if ($Resume -and (Test-CompletedTarget `
        -TargetName $t `
        -OutputPath $outputPath `
        -PredictorSha $predSha `
        -CheckpointSha $ckptSha)) {
        Write-Host ""
        Write-Host "[RESUME] ${t}: verified complete -> SKIP" -ForegroundColor Green
        continue
    }

    Write-Host ""
    Write-Host "------------------------------------------------------------------------" -ForegroundColor Cyan
    Write-Host "[TARGET] $t" -ForegroundColor Cyan
    Write-Host "------------------------------------------------------------------------" -ForegroundColor Cyan

    Invoke-Python @(
        $script,
        '--target', $t,
        '--supernet', $ckpt,
        '--predictors', $pred,
        '--ms1mv2', $Ms1mRoot,
        '--lfw-bin', $LfwBin,
        '--population', '50',
        '--generations', '20',
        '--mutation', '0.30',
        '--crossover', '0.50',
        '--seed', '1337',
        '--bn-seed', '2025',
        '--bn-batches', '200',
        '--lfw-pairs', '2000',
        '--out', $outputPath
    )

    if (-not (Test-CompletedTarget `
        -TargetName $t `
        -OutputPath $outputPath `
        -PredictorSha $predSha `
        -CheckpointSha $ckptSha)) {
        throw "Stage 09 target '$t' returned but its output did not pass completion validation."
    }

    Write-Host "[OK] $t completed and output verified." -ForegroundColor Green
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "Stage 09 finished successfully for requested target(s)." -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green
