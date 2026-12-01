# Third stage: matched MACs vs latency-predictor searches with four new seeds (stage3\PROTOCOL.md section 1).
# Same search code and settings as the second stage; only the seed list and the output folder change.
# Run from PowerShell:  powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_Final\stage3\run_seed_searches.ps1
# Safe to stop and restart: completed runs (20 generations, non-empty front) are skipped. A run that stopped early is
# restarted with the same seed and settings (record it in stage3\PROTOCOL.md section 10).
param(
    [string]$Ms1mRoot = 'D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$LfwBin   = 'D:\hardware_aware_FR\faces_emore\lfw.bin',
    [string]$Only     = ''   # optional: run a single run name, e.g. macs_s4099
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\run\_common.ps1')
$root   = Get-ProjectRoot
$s2dir  = if (Test-Path -LiteralPath (Join-Path $root 'stage2\search_matched.py')) { 'stage2' } else { 'revision' }
$script = Join-Path $root "$s2dir\search_matched.py"
$ckpt   = Resolve-Checkpoint $root ''
$pred   = Join-Path $root 'results\predictors.json'
$outDir = Join-Path $root 'results\stage3\search'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$logDir = Join-Path $root 'results\stage3\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
# One search-accuracy value per architecture across stages: the stage-3 cache is seeded once from the
# second-stage cache (search_matched.py would otherwise seed it from the first-stage cache).
$cache2 = Join-Path $root "results\$s2dir\search_accuracy_cache.json"
$cache3 = Join-Path $root 'results\stage3\search_accuracy_cache.json'
if (-not (Test-Path -LiteralPath $cache3)) {
    Require-File $cache2
    Copy-Item -LiteralPath $cache2 -Destination $cache3
    Write-Host "[i] stage-3 search-accuracy cache seeded from $cache2"
}

$seeds = @(4099, 5101, 6151, 7177)
$runs = @()
foreach ($s in $seeds) { $runs += @{obj='macs'; target=''; seed=$s} }          # MACs runs first
foreach ($s in $seeds) {
    foreach ($t in @('pc_cuda','phone_gpu','phone_cpu','pc_cpu')) {
        $runs += @{obj='model'; target=$t; seed=$s}
    }
}

function Get-RunName($r) {
    if ($r.obj -eq 'macs') { return "macs_s$($r.seed)" } else { return "model_$($r.target)_s$($r.seed)" }
}
function Test-Done([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return $false }
    try { $d = Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json } catch { return $false }
    return ($d.status -eq 'PREDICTED_FRONT_ONLY' -and [int]$d.stats.generations_completed -eq 20 -and @($d.pareto).Count -ge 1)
}

$i = 0
foreach ($r in $runs) {
    $i++
    $name = Get-RunName $r
    if ($Only -and $name -ne $Only) { continue }
    $out = Join-Path $outDir "$name.json"
    if (Test-Done $out) { Write-Host "[SKIP] $name already complete" -ForegroundColor DarkGray; continue }
    Write-Host ("[{0}/{1}] {2}  started {3}" -f $i, $runs.Count, $name, (Get-Date)) -ForegroundColor Cyan
    $pyArgs = @($script, '--objective', $r.obj, '--seed', "$($r.seed)", '--supernet', $ckpt, '--predictors', $pred,
              '--ms1mv2', $Ms1mRoot, '--lfw-bin', $LfwBin, '--out-dir', $outDir)
    if ($r.obj -eq 'model') { $pyArgs += @('--target', $r.target) }
    $log = Join-Path $logDir "$name.log"
    $prevEAP = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $script:PythonExe @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP
    if ($code -ne 0) { throw "$name failed (exit $code); see $log" }
    Write-Host ("[OK] {0}  finished {1}" -f $name, (Get-Date)) -ForegroundColor Green
}
Write-Host "All third-stage searches complete." -ForegroundColor Green
