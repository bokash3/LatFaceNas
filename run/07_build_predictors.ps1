. (Join-Path $PSScriptRoot '_common.ps1')
$root=Get-ProjectRoot
Write-StageHeader 'Stage 07 - Fit latency predictors from scratch'
$script=Join-Path $root 'predictors\build_predictors.py'; Require-File $script
$arch=Join-Path $root 'frozen\diverse_archs.json'; Require-File $arch
$lat=Join-Path $root 'results\latency_table.csv'; Require-File $lat
$out=Join-Path $root 'results\predictors.json'
Invoke-Python @($script,'--archs',$arch,'--latency-csv',$lat,'--out',$out)
