param(
    [string]$Checkpoint = 'D:\hardware_aware_FR\supernet_ckpt\epoch_7.pt',
    [int]$Rounds = 5,
    [int]$Threads = 8,
    [int]$TargetMs = 1500,
    [int]$CoolSec = 60
)
. (Join-Path $PSScriptRoot '_common.ps1')
$root=Get-ProjectRoot
Write-StageHeader 'Stage 01 - Profile frozen 42 on PC-CPU'
$ckpt=Resolve-Checkpoint $root $Checkpoint; Assert-RealCheckpoint $ckpt
$arch=Join-Path $root 'frozen\diverse_archs.json'; Require-File $arch
$script=Join-Path $root 'measurement\pc\benchmark_pc.py'; Require-File $script
$out=Join-Path $root 'data\profiling\pc_cpu'; Require-Directory $out
Invoke-Python @($script,'--supernet',$ckpt,'--archs',$arch,'--device','cpu','--rounds',"$Rounds",'--threads',"$Threads",'--target-ms',"$TargetMs",'--cool-s',"$CoolSec",'--out-dir',$out)
