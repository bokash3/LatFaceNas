param(
    [int]$Rounds = 3,
    [int]$Warmup = 20,
    [int]$Runs = 200,
    [int]$Threads = 2,
    [double]$ApMaxC = 39.0,
    [double]$SkinMaxC = 36.5,
    [string]$Adb = 'D:\platform-tools\adb.exe'
)
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
Write-StageHeader 'Stage 04 - Profile frozen 42 on Phone-CPU'
$bench = Join-Path $root 'measurement\phone\benchmark_phone.ps1'; Require-File $bench
$manifest = Join-Path $root 'data\profiling\phone_models\manifest.json'; Require-File $manifest 'phone export manifest'
$out = Join-Path $root 'data\profiling\phone_cpu'; Require-Directory $out
& $bench -Mode cpu -Manifest $manifest -OutDir $out -Rounds $Rounds -Warmup $Warmup -Runs $Runs -Threads $Threads -ApMaxC $ApMaxC -SkinMaxC $SkinMaxC -Adb $Adb
