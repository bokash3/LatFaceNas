# Third stage: accuracy of the new finalists on the six primary endpoints (stage3\PROTOCOL.md section 2).
# Same code and settings as the second stage (evaluate_endpoints.py, inherited weights, BN recalibration 200 x 128,
# seed 2025). The stage-3 cache is seeded once from the second-stage cache, so an architecture that was already a
# second-stage finalist keeps its stored value and every architecture has one accuracy.
# powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_Final\stage3\run_endpoints.ps1
param(
    [string]$Ms1mRoot = 'D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$BinDir   = 'D:\hardware_aware_FR\faces_emore'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\run\_common.ps1')
$root   = Get-ProjectRoot
$s2dir  = if (Test-Path -LiteralPath (Join-Path $root 'stage2\evaluate_endpoints.py')) { 'stage2' } else { 'revision' }
$script = Join-Path $root "$s2dir\evaluate_endpoints.py"
$ckpt   = Resolve-Checkpoint $root ''
$outDir = Join-Path $root 'results\stage3'
$logDir = Join-Path $outDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$cache2 = Join-Path $root "results\$s2dir\endpoint_accuracy_cache.json"
$cache3 = Join-Path $outDir 'endpoint_accuracy_cache.json'
if (-not (Test-Path -LiteralPath $cache3)) {
    Require-File $cache2
    Copy-Item -LiteralPath $cache2 -Destination $cache3
    Write-Host "[i] stage-3 endpoint cache seeded from $cache2"
}
$fronts = @((Join-Path $root 'results\stage3\search\*.json'))
$pyArgs = @($script, '--fronts') + $fronts + @('--supernet', $ckpt, '--ms1mv2', $Ms1mRoot, '--bin-dir', $BinDir, '--out-dir', $outDir)
$log = Join-Path $logDir ("endpoints_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmm'))
$prevEAP = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
& $script:PythonExe @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
$code = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
if ($code -ne 0) { throw "evaluate_endpoints failed (exit $code); see $log" }
Write-Host "Endpoint evaluation complete: results\stage3\endpoint_accuracy.csv" -ForegroundColor Green
