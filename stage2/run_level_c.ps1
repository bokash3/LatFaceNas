# Exploratory laptop measurements (not specified in the analysis plan).
# Run from PowerShell; every step is resumable (rerun the same command after an interruption).
#
#   -CpuSmoke      exact-size PC-CPU timing, 3 architectures, 1 short round (~1 min)
#   -Cpu           PC-CPU: supernet path and exact-size networks, 42 profiling + 65 validation architectures,
#                  validation protocol (1 burn-in + 15 rounds, 5 s per cell, 90 s cooling)              (~6 h)
#   -ProfileSmoke  CUDA clocks and kernel profile, 3 architectures (~1 min)
#   -Profile       CUDA: both clocks on the 42 profiling architectures + torch.profiler on the deep-shallow pair (~15 min)
#   -ScoresSmoke   per-pair endpoint scores, 2 architectures, article's recalibration (~3 min)
#   -ScoresEma     per-pair scores of all 137 architectures, article's recalibration (must reproduce
#                  results\stage2\endpoint_accuracy.csv exactly; the log says so)                       (~3-4 h)
#   -ScoresCum     the same with cumulative BatchNorm averaging in every layer                          (~3-4 h)
#   -Corners       MIN, MID, MAX, MobileFaceNet with 50 and 200 recalibration batches, both averaging rules (~15 min)
#
# Order: -CpuSmoke, -ProfileSmoke, -ScoresSmoke first (minutes), then -Profile, -Corners, -ScoresEma, -ScoresCum, -Cpu.
# Do not run two steps at the same time (they would disturb each other's timing). Keep the laptop on mains power,
# same power plan as the validation sessions, other programs closed, sleep disabled.
# -OrtPython: python.exe of the runtime-check environment (latort, CUDA 12.4); used by -Profile if given.
param(
    [switch]$CpuSmoke, [switch]$Cpu,
    [switch]$ProfileSmoke, [switch]$Profile,
    [switch]$ScoresSmoke, [switch]$ScoresEma, [switch]$ScoresCum, [switch]$Corners,
    [string]$OrtPython = '',
    [string]$Ms1mRoot = 'D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$BinDir = 'D:\hardware_aware_FR\faces_emore'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\run\_common.ps1')
$root = Get-ProjectRoot
$rev = Join-Path $root 'stage2'
$logDir = Join-Path $root 'results\stage2\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Set-Location $root
$ckpt = Resolve-Checkpoint $root ''
Assert-RealCheckpoint $ckpt
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'

function Invoke-Logged([string]$Py, [string[]]$PyArgs, [string]$Log) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $Py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "python exited with code $code (log: $Log)" }
}
$cpuPy = Join-Path $rev 'exact_size_pc_cpu.py'
$profPy = Join-Path $rev 'profile_deep_shallow.py'
$scPy = Join-Path $rev 'endpoint_scores.py'
$gpuPython = $script:PythonExe
if ($OrtPython) { if (-not (Test-Path $OrtPython)) { throw "-OrtPython not found: $OrtPython" }; $gpuPython = $OrtPython }
$sc = @($scPy, '--supernet', $ckpt, '--ms1mv2', $Ms1mRoot, '--bin-dir', $BinDir)

if ($CpuSmoke)     { Invoke-Logged $script:PythonExe @($cpuPy, '--supernet', $ckpt, '--smoke') (Join-Path $logDir "exact_cpu_smoke_$stamp.log") }
if ($ProfileSmoke) { Invoke-Logged $gpuPython @($profPy, '--smoke') (Join-Path $logDir "profile_smoke_$stamp.log") }
if ($ScoresSmoke)  { Invoke-Logged $script:PythonExe ($sc + @('--bn', 'ema', '--smoke')) (Join-Path $logDir "scores_smoke_$stamp.log") }
if ($Profile)      { Invoke-Logged $gpuPython @($profPy) (Join-Path $logDir "profile_$stamp.log") }
if ($Corners) {
    foreach ($bn in 'ema', 'cumulative') { foreach ($nb in '50', '200') {
        Invoke-Logged $script:PythonExe ($sc + @('--bn', $bn, '--batches', $nb, '--archs', 'corners')) (Join-Path $logDir "scores_corners_${bn}_${nb}_$stamp.log")
    } }
}
if ($ScoresEma)    { Invoke-Logged $script:PythonExe ($sc + @('--bn', 'ema')) (Join-Path $logDir "scores_ema_$stamp.log") }
if ($ScoresCum)    { Invoke-Logged $script:PythonExe ($sc + @('--bn', 'cumulative')) (Join-Path $logDir "scores_cumulative_$stamp.log") }
if ($Cpu)          { Invoke-Logged $script:PythonExe @($cpuPy, '--supernet', $ckpt) (Join-Path $logDir "exact_cpu_$stamp.log") }
if (-not ($CpuSmoke -or $Cpu -or $ProfileSmoke -or $Profile -or $ScoresSmoke -or $ScoresEma -or $ScoresCum -or $Corners)) {
    Write-Host 'Nothing selected. See the header of this script.'
}
