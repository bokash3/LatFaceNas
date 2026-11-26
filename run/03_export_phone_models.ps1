param(
    [string]$Checkpoint = '',
    [string]$WslDistro = '',
    [string]$WslEnv = 'latfacenas_export',
    [string]$WslPython = ''
)

. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
Write-StageHeader 'Stage 03 - Export frozen 42 to TFLite/LiteRT via WSL'

$versionFile = Join-Path $root 'CANONICAL_VERSION.txt'
Require-File $versionFile 'canonical package version marker'
$canonicalVersion = (Get-Content -LiteralPath $versionFile -Raw).Trim()
Write-Host "[i] package:          $canonicalVersion" -ForegroundColor DarkCyan

$ckpt = Resolve-Checkpoint $root $Checkpoint
Assert-RealCheckpoint $ckpt

$arch = Join-Path $root 'frozen\diverse_archs.json'
$script = Join-Path $root 'measurement\phone\export_tflite.py'
$wslWrapper = Join-Path $root 'run\_stage03_wsl.sh'
$out = Join-Path $root 'data\profiling\phone_models'

Require-File $arch 'frozen architecture pool'
Require-File $script 'canonical phone exporter'
$exporterText = Get-Content -LiteralPath $script -Raw
if ($exporterText -notmatch 'Canonical Stage 03 exporter' -or $exporterText -match 'Insert/verify the canonical') {
    throw "Stage 03 exporter is stale or a placeholder: $script. Re-extract the canonical package into a clean directory."
}
Require-File $wslWrapper 'WSL Stage 03 wrapper'
Require-Directory $out

if (-not (Get-Command 'wsl.exe' -ErrorAction SilentlyContinue)) {
    throw 'wsl.exe was not found. Install/enable WSL before running Stage 03.'
}

function Convert-ToWslPath([string]$WindowsPath) {
    $resolved = (Resolve-Path -LiteralPath $WindowsPath).Path
    if ($resolved -match '^([A-Za-z]):\\(.*)$') {
        $drive = $Matches[1].ToLowerInvariant()
        $tail = $Matches[2] -replace '\\', '/'
        return "/mnt/$drive/$tail"
    }
    throw "Stage 03 requires files on a Windows drive mounted in WSL. Unsupported path: $resolved"
}

$wslRoot = Convert-ToWslPath $root
$wslCkpt = Convert-ToWslPath $ckpt
$wslArch = Convert-ToWslPath $arch
$wslWrapperPath = Convert-ToWslPath $wslWrapper
$wslOut = Convert-ToWslPath $out

if (-not $WslPython -and $env:LATFACENAS_WSL_PYTHON) {
    $WslPython = $env:LATFACENAS_WSL_PYTHON
}

function New-WslArgs([string]$Mode) {
    $argsList = @()
    if ($WslDistro) { $argsList += @('-d', $WslDistro) }
    $argsList += @(
        'bash',
        $wslWrapperPath,
        $Mode,
        $WslEnv,
        $wslRoot,
        $wslCkpt,
        $wslArch,
        $wslOut,
        $WslPython
    )
    return $argsList
}

Write-Host "[i] Windows project: $root"
Write-Host "[i] WSL project:     $wslRoot"
Write-Host "[i] WSL env:         $WslEnv"
if ($WslPython) { Write-Host "[i] WSL Python hint: $WslPython" }
Write-Host "[i] checkpoint:      $ckpt"

# Preflight FIRST.  Do not archive or touch previous evidence until the WSL export
# environment and all required paths have been verified.
Write-Host '[i] validating WSL export environment...' -ForegroundColor Cyan
Invoke-CheckedCommand 'wsl.exe' (New-WslArgs 'preflight')

# Preserve previous export evidence only after preflight succeeds.
$existing = @(Get-ChildItem -LiteralPath $out -Force -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -ne '.gitkeep' })
if ($existing.Count -gt 0) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $archive = Join-Path (Split-Path $out -Parent) "phone_models_previous_$stamp"
    Move-Item -LiteralPath $out -Destination $archive
    Write-Host "[ARCHIVE] previous phone export -> $archive" -ForegroundColor Yellow
    Require-Directory $out
}

Write-Host '[i] launching canonical exporter inside WSL...' -ForegroundColor Cyan
Invoke-CheckedCommand 'wsl.exe' (New-WslArgs 'run')

$manifest = Join-Path $out 'manifest.json'
Require-File $manifest 'phone export manifest'
$modelCount = @(Get-ChildItem -LiteralPath $out -Filter '*.tflite' -File).Count
if ($modelCount -ne 42) {
    throw "Stage 03 produced $modelCount TFLite models; expected exactly 42. See $manifest"
}

Write-Host "[OK] Stage 03 complete: $modelCount TFLite models + manifest.json" -ForegroundColor Green
Write-Host "[OUT] $out"
