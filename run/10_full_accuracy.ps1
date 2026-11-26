param(
    [string]$Checkpoint='',
    [string]$Ms1mRoot='D:\hardware_aware_FR\archive (3)\ms1m-arcface',
    [string]$LfwBin='D:\hardware_aware_FR\faces_emore\lfw.bin',
    [string]$CfpFpBin='D:\hardware_aware_FR\faces_emore\cfp_fp.bin',
    [string]$AgeDbBin='D:\hardware_aware_FR\faces_emore\agedb_30.bin'
)
. (Join-Path $PSScriptRoot '_common.ps1')
$root=Get-ProjectRoot
Write-StageHeader 'Stage 10 - Full accuracy evaluation of selected candidates'
$script=Join-Path $root 'accuracy\evaluate_full_accuracy.py'; Require-File $script
$ckpt=Resolve-Checkpoint $root $Checkpoint; Assert-RealCheckpoint $ckpt
if(-not $Ms1mRoot){$Ms1mRoot=$env:LATFACENAS_MS1MV2}; if(-not $LfwBin){$LfwBin=$env:LATFACENAS_LFW_BIN}; if(-not $CfpFpBin){$CfpFpBin=$env:LATFACENAS_CFP_FP_BIN}; if(-not $AgeDbBin){$AgeDbBin=$env:LATFACENAS_AGEDB30_BIN}
if(-not $Ms1mRoot){throw 'Set MS1MV2 path.'}; foreach($p in @($LfwBin,$CfpFpBin,$AgeDbBin)){Require-File $p 'verification .bin'}
$front=Join-Path $root 'results\stage03'; Require-Directory $front
$out=Join-Path $root 'results\stage04\full_accuracy.csv'; Require-Directory (Split-Path $out)
Invoke-Python @($script,'--front-dir',$front,'--supernet',$ckpt,'--ms1mv2',$Ms1mRoot,'--lfw-bin',$LfwBin,'--cfp-fp-bin',$CfpFpBin,'--agedb-bin',$AgeDbBin,'--bn-batches','200','--bn-seed','2025','--recal-batch-size','128','--eval-batch-size','256','--out',$out)
