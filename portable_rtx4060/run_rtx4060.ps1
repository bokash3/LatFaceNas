# LAT-FaceNAS: PC-CUDA runtime session on a second GPU (stage2\PROTOCOL.md section 12).
# Self-contained: run from anywhere; all paths are relative to this folder. Measures latency only (random weights).
#   1) ...\run_rtx4060.ps1 -Check   -Python <python.exe of the latort environment>    environment and GPU check
#   2) ...\run_rtx4060.ps1 -Smoke   -Python <...>    3 architectures, 1 short round (~3-5 min; TensorRT builds engines)
#   3) ...\run_rtx4060.ps1 -Full    -Python <...>    99 architectures x 5 paths x (1 burn-in + 15) rounds (~10-12 h,
#                                                    resumable: after an interruption run the same command again)
#   4) ...\run_rtx4060.ps1 -Analyze -Python <...>    report.txt + the article's rule on this GPU (fronts_rtx4060.txt)
#   add -NoTrt to steps 2-4 if TensorrtExecutionProvider is not available (step 1 says so)
param(
    [switch]$Check,
    [switch]$Smoke,
    [switch]$Full,
    [switch]$Analyze,
    [switch]$NoTrt,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location $root
$env:LATFACENAS_ROOT = $root
$out = Join-Path $root 'results\stage2\compiled_pc_cuda_rtx4060'
$logDir = Join-Path $out 'logs'
New-Item -ItemType Directory -Force -Path $out, $logDir | Out-Null
$crt = Join-Path $root 'stage2\compiled_runtime_pc_cuda.py'
$modes = 'supernet_eager,standalone_eager,cudagraph,ort_cuda,ort_trt'
$trt = @('--with-trt')
if ($NoTrt) { $modes = 'supernet_eager,standalone_eager,cudagraph,ort_cuda'; $trt = @() }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'

function Invoke-Logged([string[]]$PyArgs, [string]$Log) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $Python @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "python exited with code $code (log: $Log)" }
}

if ($Check) {
    nvidia-smi
    Invoke-Logged @('-c', "import platform, torch, onnxruntime as o; print('python', platform.python_version()); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'available', torch.cuda.is_available()); print('GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'); print('onnxruntime', o.__version__, o.get_available_providers())") (Join-Path $logDir "check_$stamp.log")
    Write-Host 'Expected: torch 2.5.1+cu124, CUDA 12.4, available True, the RTX 4060, onnxruntime 1.20.2 with CUDAExecutionProvider (and TensorrtExecutionProvider).'
}
if ($Smoke) {
    Invoke-Logged (@($crt, '--out', $out, '--smoke', '--modes', $modes, '--tag', 'rtx4060') + $trt) (Join-Path $logDir "smoke_$stamp.log")
    Write-Host "Smoke rows: $(Join-Path $out 'smoke_rounds_rtx4060.csv')  failures (if any): $(Join-Path $out 'smoke_failures_rtx4060.txt')"
}
if ($Full) {
    Invoke-Logged (@($crt, '--out', $out, '--modes', $modes, '--tag', 'rtx4060') + $trt) (Join-Path $logDir "full_$stamp.log")
}
if ($Analyze) {
    Invoke-Logged @($crt, '--out', $out, '--analyze') (Join-Path $logDir "analyze_$stamp.log")
    Invoke-Logged @((Join-Path $root 'analyses\fronts_from_runtime_session.py'), '--rounds', (Join-Path $out 'rounds_rtx4060.csv')) (Join-Path $out 'fronts_rtx4060.txt')
    Write-Host "Send back the whole folder: $out"
}
if (-not ($Check -or $Smoke -or $Full -or $Analyze)) { Write-Host 'Nothing selected. See the header of this script.' }
