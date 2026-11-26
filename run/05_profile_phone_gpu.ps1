param(
    [int]$Rounds = 3,
    [int]$Warmup = 20,
    [int]$Runs = 200,
    [double]$ApMaxC = 39.0,
    [double]$SkinMaxC = 36.5,
    [string]$Adb = 'D:\platform-tools\adb.exe'
)
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
Write-StageHeader 'Stage 05 - Profile frozen 42 on Phone-GPU'
$bench = Join-Path $root 'measurement\phone\benchmark_phone.ps1'; Require-File $bench
$manifest = Join-Path $root 'data\profiling\phone_models\manifest.json'; Require-File $manifest 'phone export manifest'
$out = Join-Path $root 'data\profiling\phone_gpu'; Require-Directory $out
& $bench -Mode gpu -Manifest $manifest -OutDir $out -Rounds $Rounds -Warmup $Warmup -Runs $Runs -ApMaxC $ApMaxC -SkinMaxC $SkinMaxC -Adb $Adb
