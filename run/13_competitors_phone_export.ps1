param(
    [Parameter(Mandatory=$true)][ValidateSet('phone_cpu','phone_gpu')][string]$Target,
    [string]$Checkpoint = '',
    [string]$PocketNetRepo = 'D:\hardware_aware_FR\PocketNet',
    [string]$EdgeFaceRepo = 'D:\hardware_aware_FR\edgeface',
    [string]$BaselineCkpt = '',
    [string]$PrebuiltDir = '',
    [switch]$ReexportControls,
    [switch]$Force,
    [string]$WslDistro = '',
    [string]$WslPython = ''
)

# Stage 13 - export competitors for the phone (WSL, litert-torch >= 0.9.4).
# Controls and the fixed anchor are byte copies of the Stage-11 export of the same target.
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
$protocol = Get-Content -LiteralPath (Join-Path $root 'measurement\final_validation_protocol.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$e = $protocol.phone_export
if (-not $WslDistro) { $WslDistro = [string]$e.wsl_distro }
if (-not $WslPython) { $WslPython = [string]$e.wsl_python }
if (-not $WslPython) { throw 'Pass -WslPython (a WSL venv with litert-torch 0.9.4, timm 1.0.9).' }

Write-StageHeader "Stage 13 - Export competitors for $Target"
$exporter = Join-Path $root 'competitors\export_competitors_phone.py'
$outDir = Join-Path $root "results\stage13_competitors\phone_exports\$Target"
Require-File $exporter
Require-File (Join-Path $root "results\stage05\phone_exports\$Target\manifest.json")

if (Test-Path -LiteralPath $outDir) {
    if (@(Get-ChildItem -LiteralPath $outDir -Force).Count -gt 0) {
        if (-not $Force) { throw "Export directory is not empty: $outDir. Use -Force for an intentional clean re-export." }
        Remove-Item -LiteralPath $outDir -Recurse -Force
    }
}
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Convert-ToWslPath([string]$WindowsPath) {
    $resolved = (Resolve-Path -LiteralPath $WindowsPath).Path
    if ($resolved -match '^([A-Za-z]):\\(.*)$') {
        return "/mnt/$($Matches[1].ToLowerInvariant())/$($Matches[2] -replace '\\', '/')"
    }
    throw "Unsupported path for WSL: $resolved"
}

$pyArgs = @(
    (Convert-ToWslPath $exporter),
    '--target', $Target,
    '--pocketnet-repo', (Convert-ToWslPath $PocketNetRepo),
    '--edgeface-repo', (Convert-ToWslPath $EdgeFaceRepo),
    '--out-dir', (Convert-ToWslPath $outDir),
    '--allow-overwrite'
)
if ($BaselineCkpt) { $pyArgs += @('--baseline-ckpt', (Convert-ToWslPath $BaselineCkpt)) }
if ($PrebuiltDir) { $pyArgs += @('--prebuilt-dir', (Convert-ToWslPath $PrebuiltDir)) }
if ($ReexportControls) {
    $ckpt = Resolve-Checkpoint $root $Checkpoint
    Assert-RealCheckpoint $ckpt
    $pyArgs += @('--supernet', (Convert-ToWslPath $ckpt))
}

$wa = @()
if ($WslDistro) { $wa += @('-d', $WslDistro) }
$wa += '--'
$wa += $WslPython
$wa += $pyArgs
Write-Host "[WSL] $WslPython $($pyArgs -join ' ')" -ForegroundColor Cyan
& wsl.exe @wa
if ($LASTEXITCODE -ne 0) { throw "Competitor export failed (exit $LASTEXITCODE)" }
Require-File (Join-Path $outDir 'manifest.json')
Write-Host "[OK] competitor export ready: $outDir" -ForegroundColor Green
