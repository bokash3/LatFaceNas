. (Join-Path $PSScriptRoot '_common.ps1')
$root=Get-ProjectRoot
Write-StageHeader 'Stage 12 - Build measured Pareto fronts'
$script=Join-Path $root 'pareto\build_measured_pareto.py'; Require-File $script
$accuracy=Join-Path $root 'results\stage04\full_accuracy.csv'; Require-File $accuracy
$lat=Join-Path $root 'results\stage05'; Require-Directory $lat
$out=Join-Path $root 'results\stage06'; Require-Directory $out
Invoke-Python @($script,'--accuracy',$accuracy,'--latency-dir',$lat,'--out-dir',$out)
