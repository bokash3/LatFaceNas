. (Join-Path $PSScriptRoot '_common.ps1')
$root=Get-ProjectRoot
Write-StageHeader 'Stage 08 - Validate fitted predictors'
$script=Join-Path $root 'predictors\validate_predictors.py'; Require-File $script
$arch=Join-Path $root 'frozen\diverse_archs.json'; Require-File $arch
$lat=Join-Path $root 'results\latency_table.csv'; Require-File $lat
$pred=Join-Path $root 'results\predictors.json'; Require-File $pred
$out=Join-Path $root 'results\predictor_validation.csv'
Invoke-Python @($script,'--archs',$arch,'--latency-csv',$lat,'--predictors',$pred,'--out',$out)
