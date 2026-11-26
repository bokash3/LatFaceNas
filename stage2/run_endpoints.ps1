# Phase 3a: accuracy of all finalists on the pre-specified endpoints (stage2\PROTOCOL.md section 2).
# Can run now (original 40 finalists) and again after the searches; cached results are reused.
# powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_Final\stage2\run_endpoints.ps1
param(
    [string]$Ms1mRoot = 'D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$BinDir   = 'D:\hardware_aware_FR\faces_emore'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\run\_common.ps1')
$root   = Get-ProjectRoot
$script = Join-Path $root 'stage2\evaluate_endpoints.py'
$ckpt   = Resolve-Checkpoint $root ''
$logDir = Join-Path $root 'results\stage2\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$fronts = @(
    (Join-Path $root 'results\stage03\phone_gpu.json'),
    (Join-Path $root 'results\stage03\phone_cpu.json'),
    (Join-Path $root 'results\stage03\pc_cpu.json'),
    (Join-Path $root 'results\stage03\pc_cuda.json'),
    (Join-Path $root 'results\stage2\search\*.json')
)
$pyArgs = @($script, '--fronts') + $fronts + @('--supernet', $ckpt, '--ms1mv2', $Ms1mRoot, '--bin-dir', $BinDir)
$log = Join-Path $logDir ("endpoints_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmm'))
$prevEAP = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
& $script:PythonExe @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
$code = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
if ($code -ne 0) { throw "evaluate_endpoints failed (exit $code); see $log" }
Write-Host "Endpoint evaluation complete: results\stage2\endpoint_accuracy.csv" -ForegroundColor Green
