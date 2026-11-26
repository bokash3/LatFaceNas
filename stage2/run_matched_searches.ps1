# Phase 2: matched MACs vs latency-model searches (see stage2\PROTOCOL.md).
# Run from PowerShell:  powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_Final\stage2\run_matched_searches.ps1
# Safe to stop and restart: completed runs (20 generations, non-empty front) are skipped.
param(
    [string]$Ms1mRoot = 'D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$LfwBin   = 'D:\hardware_aware_FR\faces_emore\lfw.bin',
    [string]$Only     = ''   # optional: run a single run name, e.g. macs_s1337
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\run\_common.ps1')
$root   = Get-ProjectRoot
$script = Join-Path $root 'stage2\search_matched.py'
$ckpt   = Resolve-Checkpoint $root ''
$pred   = Join-Path $root 'results\predictors.json'
$outDir = Join-Path $root 'results\stage2\search'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$logDir = Join-Path $root 'results\stage2\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Order matters: the seed-1337 MACs run is the direct counterpart of the existing searches.
$runs = @(
    @{obj='macs';  target='';          seed=1337},
    @{obj='macs';  target='';          seed=2027},
    @{obj='macs';  target='';          seed=3141}
)
foreach ($s in @(2027, 3141)) {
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
    # stderr (warnings, progress) must not abort the run under 'Stop'
    $prevEAP = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $script:PythonExe @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP
    if ($code -ne 0) { throw "$name failed (exit $code); see $log" }
    Write-Host ("[OK] {0}  finished {1}" -f $name, (Get-Date)) -ForegroundColor Green
}
Write-Host "All matched searches complete." -ForegroundColor Green
