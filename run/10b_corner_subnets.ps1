param(
    [string]$Checkpoint='D:\hardware_aware_FR\supernet_ckpt\epoch_7.pt',
    [string]$Ms1mRoot='D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$LfwBin='D:\hardware_aware_FR\faces_emore\lfw.bin',
    [string]$CfpFpBin='D:\hardware_aware_FR\faces_emore\cfp_fp.bin',
    [string]$AgeDbBin='D:\hardware_aware_FR\faces_emore\agedb_30.bin',
    [string]$MfnStandalone='D:\LATFaceNAS_Final\checkpoints\best.pt'   # optional: separately trained MobileFaceNet checkpoint
)
. (Join-Path $PSScriptRoot '_common.ps1')
$root=Get-ProjectRoot
Write-StageHeader 'Stage 10b - Table II corners (MIN/MID/MAX) + MobileFaceNet with inherited supernet weights'
$script=Join-Path $root 'accuracy\evaluate_corner_subnets.py'; Require-File $script
$ckpt=Resolve-Checkpoint $root $Checkpoint; Assert-RealCheckpoint $ckpt
foreach($p in @($LfwBin,$CfpFpBin,$AgeDbBin)){Require-File $p 'verification .bin'}
$out=Join-Path $root 'results\stage04\corner_subnets.csv'
$args2=@($script,'--supernet',$ckpt,'--ms1mv2',$Ms1mRoot,'--lfw-bin',$LfwBin,'--cfp-fp-bin',$CfpFpBin,'--agedb-bin',$AgeDbBin,'--budgets','50','200','--out',$out)
if($MfnStandalone){ Require-File $MfnStandalone 'MobileFaceNet checkpoint'; $args2+=@('--mfn-standalone',$MfnStandalone) }
Invoke-Python $args2
Write-Host ''
Write-Host '[check] MIN @ BN 200 must reproduce Stage 10 for arch 72760796837e: LFW 98.767 | CFP-FP 82.686 | AgeDB-30 92.233'
