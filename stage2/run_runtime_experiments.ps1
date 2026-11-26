# Exploratory experiments added after the main results (stage2\PROTOCOL.md section 12).
#   -TarFar                     TAR at FAR 1e-3/1e-2, seven stand-alone models (main environment)            [done]
#   -CompiledSmoke / -Compiled  first PC-CUDA session, main environment (CUDA 11.8), 5 short rounds           [done]
#   -FullSmoke  -OrtPython ...  second session, ONNX Runtime environment: 3 archs, 1 short round (~3 min)
#   -Full       -OrtPython ...  second session, full validation protocol, all modes (~7-9 h, resumable: rerun the same command)
#   -GraphsSmoke / -Graphs -OrtPython ...  third session: ONNX Runtime CUDA and TensorRT each with and without their own
#                               CUDA Graph capture, plus PyTorch CUDA Graph; full protocol (~7 h, resumable)
#   -Analyze                    report.txt, one section per session (+ agreement between sessions)
#   add -WithTrt to -FullSmoke/-Full to include ONNX Runtime + TensorRT (only if the smoke shows it active)
#   add -RetryFailed to re-measure cells listed in failures_full.txt (used once: TensorRT cells lost to a PATH bug)
# Keep the laptop on mains power, same power plan as the validation sessions, other GPU programs closed, no sleep.
#
# One-time setup of the ONNX Runtime environment (Anaconda prompt). torch and onnxruntime must use the same CUDA major
# version; onnxruntime-gpu 1.20.x matches PyTorch >= 2.4 built for CUDA 12 (onnxruntime.ai, CUDA EP requirements).
#   nvidia-smi                                  (the "CUDA Version" shown must be >= 12.4; otherwise update the driver)
#   conda create -n latort python=3.11 -y
#   conda activate latort
#   pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
#   pip install onnxruntime-gpu==1.20.2 numpy onnx
#   python -c "import torch, onnxruntime as o; print(torch.cuda.is_available(), o.__version__, o.get_available_providers())"
#     -> True 1.20.2 [... 'CUDAExecutionProvider' ...]
#   optional, TensorRT for -WithTrt (onnxruntime 1.20 is built against TensorRT 10.4):
#   pip install tensorrt-cu12==10.4.0
#   python -c "import onnxruntime as o; print(o.get_available_providers())"   -> must contain TensorrtExecutionProvider
#   Then pass that environment's python.exe as -OrtPython, e.g. C:\Users\<you>\anaconda3\envs\latort\python.exe
param(
    [switch]$TarFar,
    [switch]$CompiledSmoke,
    [switch]$Compiled,
    [switch]$FullSmoke,
    [switch]$Full,
    [switch]$GraphsSmoke,
    [switch]$Graphs,
    [switch]$WithTrt,
    [switch]$RetryFailed,
    [switch]$Analyze,
    [string]$OrtPython = '',
    [string]$BinDir = 'D:\hardware_aware_FR\faces_emore'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\run\_common.ps1')
$root = Get-ProjectRoot
$rev = Join-Path $root 'stage2'
$out = Join-Path $root 'results\stage2\compiled_pc_cuda'
$logDir = Join-Path $root 'results\stage2\logs'
New-Item -ItemType Directory -Force -Path $out, $logDir | Out-Null
Set-Location $root

function Invoke-Logged([string]$Py, [string[]]$PyArgs, [string]$Log) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $Py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "python exited with code $code (log: $Log)" }
}
function Assert-OrtPython {
    if (-not $OrtPython -or -not (Test-Path $OrtPython)) { throw "-OrtPython must point to python.exe of the ONNX Runtime environment (see the header of this script)" }
}
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$crt = Join-Path $rev 'compiled_runtime_pc_cuda.py'
$allModes = 'supernet_eager,standalone_eager,cudagraph,ort_cuda'
if ($WithTrt) { $allModes += ',ort_trt' }
$trt = @(); if ($WithTrt) { $trt = @('--with-trt') }
if ($RetryFailed) { $trt += @('--retry-failed') }

if ($TarFar) {
    Invoke-Logged $script:PythonExe @((Join-Path $rev 'evaluate_tar_far.py'), '--bins', $BinDir) (Join-Path $logDir "tar_far_$stamp.log")
}
if ($CompiledSmoke) {
    Invoke-Logged $script:PythonExe @($crt, '--out', $out, '--smoke', '--tag', 'torch') (Join-Path $logDir "compiled_smoke_$stamp.log")
}
if ($Compiled) {   # first session as run (5 short rounds); kept for the record
    Invoke-Logged $script:PythonExe @($crt, '--out', $out, '--modes', 'supernet_eager,standalone_eager,cudagraph', '--tag', 'torch',
        '--burn-in-rounds', '0', '--rounds', '5', '--target-ms', '1000', '--min-iters', '50', '--min-warmup', '10', '--cool-s', '60',
        '--precondition-s', '20', '--gate-samples', '0') (Join-Path $logDir "compiled_torch_$stamp.log")
}
if ($FullSmoke) {
    Assert-OrtPython
    Invoke-Logged $OrtPython (@($crt, '--out', $out, '--smoke', '--modes', $allModes, '--tag', 'full') + $trt) (Join-Path $logDir "full_smoke_$stamp.log")
    Write-Host "Smoke rows: $(Join-Path $out 'smoke_rounds_full.csv')  failures (if any): $(Join-Path $out 'smoke_failures_full.txt')"
}
if ($Full) {
    Assert-OrtPython
    Invoke-Logged $OrtPython (@($crt, '--out', $out, '--modes', $allModes, '--tag', 'full') + $trt) (Join-Path $logDir "full_$stamp.log")
}
$graphModes = 'cudagraph,ort_cuda,ort_cuda_graph,ort_trt,ort_trt_graph'
if ($GraphsSmoke) {
    Assert-OrtPython
    Invoke-Logged $OrtPython @($crt, '--out', $out, '--smoke', '--modes', $graphModes, '--with-trt', '--tag', 'graphs') (Join-Path $logDir "graphs_smoke_$stamp.log")
    Write-Host "Smoke rows: $(Join-Path $out 'smoke_rounds_graphs.csv')  failures (if any): $(Join-Path $out 'smoke_failures_graphs.txt')"
}
if ($Graphs) {
    Assert-OrtPython
    Invoke-Logged $OrtPython (@($crt, '--out', $out, '--modes', $graphModes, '--with-trt', '--tag', 'graphs') + $trt) (Join-Path $logDir "graphs_$stamp.log")
}
if ($Analyze) {
    Invoke-Logged $script:PythonExe @($crt, '--out', $out, '--analyze') (Join-Path $logDir "compiled_analyze_$stamp.log")
}
if (-not ($TarFar -or $CompiledSmoke -or $Compiled -or $FullSmoke -or $Full -or $GraphsSmoke -or $Graphs -or $Analyze)) {
    Write-Host 'Nothing selected. See the header of this script.'
}
