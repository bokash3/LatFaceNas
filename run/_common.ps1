Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:PythonExe = $(if ($env:LATFACENAS_PYTHON) { $env:LATFACENAS_PYTHON } else { 'python' })   # set LATFACENAS_PYTHON to your interpreter

function Get-ProjectRoot {
    return (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
}

function Require-File([string]$Path, [string]$Label = 'file') {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing ${Label}: $Path"
    }
}

function Require-Directory([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        New-Item -ItemType Directory -Force -Path $Path | Out-Null
    }
}

function Resolve-Checkpoint([string]$ProjectRoot, [string]$Checkpoint = '') {
    if ($Checkpoint) { return $Checkpoint }
    if ($env:LATFACENAS_CHECKPOINT) { return $env:LATFACENAS_CHECKPOINT }
    return (Join-Path $ProjectRoot 'checkpoints\epoch_7.pt')
}

function Assert-RealCheckpoint([string]$Path) {
    Require-File $Path 'checkpoint'
    $item = Get-Item -LiteralPath $Path
    if ($item.Length -lt 1MB) {
        throw "Checkpoint looks like a placeholder ($($item.Length) bytes): $Path`nReplace it with the real trained epoch_7.pt, pass -Checkpoint, or set LATFACENAS_CHECKPOINT."
    }
}

function Invoke-Python {
    param(
        [Parameter(Mandatory=$true)]
        [array]$Arguments
    )

    if (-not (Test-Path -LiteralPath $script:PythonExe)) {
        throw "Python executable not found: $script:PythonExe"
    }

    Write-Host "[RUN] $script:PythonExe $($Arguments -join ' ')"

    & $script:PythonExe @Arguments

    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE"
    }
}
function Invoke-CheckedCommand([string]$Executable, [string[]]$Arguments) {
    Write-Host "[RUN] $Executable $($Arguments -join ' ')" -ForegroundColor Cyan
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Executable"
    }
}

function Write-StageHeader([string]$Title) {
    Write-Host ''
    Write-Host ('=' * 72) -ForegroundColor DarkGray
    Write-Host $Title -ForegroundColor Green
    Write-Host ('=' * 72) -ForegroundColor DarkGray
}
