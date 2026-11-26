# Phase 4: stand-alone retraining (stage2\PROTOCOL.md sections 6 and 9).
# DO NOT START until the go-ahead. Order:
#   1) ...\run_standalone_training.ps1 -Select           selection.json from the original measured fronts
#   2) ...\run_standalone_training.ps1 -Smoke            pre-flight + 60 real steps per model (~20-30 min total)
#   3) ...\run_standalone_training.ps1                   train all six in order (resumes automatically)
#      ...\run_standalone_training.ps1 -Only pc_cuda_most_accurate           (one model; -Accum 2 is the default, protocol section 11)
#   4) ...\run_standalone_training.ps1 -Evaluate         all endpoints + comparison with inherited weights
# After a power cut: run the same command again; training continues from last.pt.
param(
    [switch]$Select,
    [switch]$Smoke,
    [switch]$Evaluate,
    [string]$Only = '',
    [int]$Accum = 2,
    [string]$Ms1mRoot = 'D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$BinDir = 'D:\hardware_aware_FR\faces_emore'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\run\_common.ps1')
$root = Get-ProjectRoot
$rev = Join-Path $root 'stage2'
$sel = Join-Path $root 'results\stage2\standalone\selection.json'
$logDir = Join-Path $root 'results\stage2\standalone\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Invoke-Logged([string[]]$PyArgs, [string]$Log) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $script:PythonExe @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return $code
}

if ($Select) {
    $code = Invoke-Logged @((Join-Path $rev 'select_standalone.py')) (Join-Path $logDir 'select.log')
    if ($code -ne 0) { throw "selection failed (exit $code)" }
    return
}
if (-not (Test-Path -LiteralPath $sel)) { throw "selection.json missing: run with -Select first" }
if ($Evaluate) {
    $code = Invoke-Logged @((Join-Path $rev 'evaluate_standalone.py'), '--bins', $BinDir) (Join-Path $logDir 'evaluate.log')
    if ($code -ne 0) { throw "evaluation failed (exit $code)" }
    return
}

$names = @('pc_cuda_fastest', 'pc_cuda_median_latency', 'pc_cuda_most_accurate',
           'phone_cpu_fastest', 'phone_cpu_median_latency', 'phone_cpu_most_accurate')
if ($Only) { $names = @($Only -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }   # -Only a,b,c trains them in this order
foreach ($n in $names) {
    $pyArgs = @((Join-Path $rev 'train_standalone.py'), '--name', $n, '--root', $Ms1mRoot, '--bins', $BinDir, '--accum', "$Accum")
    if ($Smoke) { $pyArgs += @('--smoke-steps', '60') }
    $tag = $(if ($Smoke) { 'smoke' } else { 'train' })
    Write-Host ("[{0}] {1}  started {2}" -f $tag, $n, (Get-Date)) -ForegroundColor Cyan
    $code = Invoke-Logged $pyArgs (Join-Path $logDir "$($tag)_$n.log")
    if ($Smoke) {
        if ($code -eq 3) { Write-Host "[smoke] ${n}: out of memory at batch 512 -> later train it with -Only $n -Accum 2" -ForegroundColor Yellow; continue }
        if ($code -ne 0) { throw "smoke test failed for $n (exit $code)" }
    } elseif ($code -ne 0) { throw "training failed for $n (exit $code); run the same command again to resume" }
    Write-Host ("[{0}] {1}  finished {2}" -f $tag, $n, (Get-Date)) -ForegroundColor Green
}
if ($Smoke) {
    Write-Host "Smoke summary:" -ForegroundColor Cyan
    Get-ChildItem (Join-Path $root 'results\stage2\standalone') -Recurse -Filter 'smoke*.json' | ForEach-Object {
        $s = Get-Content $_.FullName -Raw | ConvertFrom-Json
        # older smoke.json files lack some fields (strict mode would throw): read every field defensively
        $g = { param($n) $p = $s.PSObject.Properties[$n]; if ($p) { $p.Value } else { 'n/a' } }
        Write-Host ("  {0,-26} {1,-14} accum {2}  alloc {3} GB  reserved {4} GB  {5} img/s  ~{6} h" -f (& $g 'name'), (& $g 'status'), (& $g 'accum'), (& $g 'peak_gpu_mem_gb'), (& $g 'peak_gpu_reserved_gb'), (& $g 'img_per_s'), (& $g 'est_hours_24_epochs'))
    }
}
