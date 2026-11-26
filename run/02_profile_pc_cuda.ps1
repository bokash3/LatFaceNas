param(
    [string]$Checkpoint = 'D:\hardware_aware_FR\supernet_ckpt\epoch_7.pt',
    [int]$Rounds = 5,
    [int]$TargetMs = 5000,
    [int]$CoolSec = 60,
    [int]$PreconditionSec = 90,
    [int]$StabilitySamples = 4,
    [double]$StabilitySpreadPct = 8.0,
    [int]$StabilityMaxWaitSec = 600,
    [int]$BootstrapReps = 10000,
    [int]$BootstrapSeed = 2025
)
. (Join-Path $PSScriptRoot '_common.ps1')
$root=Get-ProjectRoot
Write-StageHeader 'Stage 02 - Profile frozen 42 on PC-CUDA (stabilized)'
$ckpt=Resolve-Checkpoint $root $Checkpoint; Assert-RealCheckpoint $ckpt
$arch=Join-Path $root 'frozen\diverse_archs.json'; Require-File $arch
$script=Join-Path $root 'measurement\pc\benchmark_pc.py'; Require-File $script
$out=Join-Path $root 'data\profiling\pc_cuda'

# Preserve evidence from any previous attempt instead of silently overwriting it.
if (Test-Path -LiteralPath $out -PathType Container) {
    # Force array semantics: under StrictMode, a single FileInfo object has no .Count property.
    $existing = @(Get-ChildItem -LiteralPath $out -File -ErrorAction SilentlyContinue)
    if ($existing.Count -gt 0) {
        $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        $archive = Join-Path (Split-Path $out -Parent) ("pc_cuda_previous_" + $stamp)
        Move-Item -LiteralPath $out -Destination $archive
        Write-Host "[ARCHIVE] previous PC-CUDA evidence -> $archive" -ForegroundColor Yellow
    }
}
Require-Directory $out

Invoke-Python @(
    $script,
    '--supernet',$ckpt,
    '--archs',$arch,
    '--device','cuda',
    '--rounds',"$Rounds",
    '--target-ms',"$TargetMs",
    '--cool-s',"$CoolSec",
    '--cuda-precondition-s',"$PreconditionSec",
    '--stability-samples',"$StabilitySamples",
    '--stability-spread-pct',"$StabilitySpreadPct",
    '--stability-max-wait-s',"$StabilityMaxWaitSec",
    '--bootstrap-reps',"$BootstrapReps",
    '--bootstrap-seed',"$BootstrapSeed",
    '--no-e2e',
    '--out-dir',$out
)
