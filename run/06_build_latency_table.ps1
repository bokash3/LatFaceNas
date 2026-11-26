param(
    [string]$PcCpuFinal = '',
    [string]$PcCudaFinal = '',
    [string]$PhoneCpuFinal = '',
    [string]$PhoneGpuFinal = ''
)

. (Join-Path $PSScriptRoot '_common.ps1')

$root = Get-ProjectRoot
Write-StageHeader 'Stage 06 - Merge clean 42x4 latency table'

# Canonical profiling outputs differ by platform:
#   PC targets    -> summary.csv (per-architecture median over profiling rounds)
#   Phone targets -> final.csv   (per-architecture median over profiling rounds)
if (-not $PcCpuFinal)    { $PcCpuFinal    = Join-Path $root 'data\profiling\pc_cpu\summary.csv' }
if (-not $PcCudaFinal)   { $PcCudaFinal   = Join-Path $root 'data\profiling\pc_cuda\summary.csv' }
if (-not $PhoneCpuFinal) { $PhoneCpuFinal = Join-Path $root 'data\profiling\phone_cpu\final.csv' }
if (-not $PhoneGpuFinal) { $PhoneGpuFinal = Join-Path $root 'data\profiling\phone_gpu\final.csv' }

$inputs = @(
    [pscustomobject]@{ Device='PC-CPU';    Path=$PcCpuFinal    },
    [pscustomobject]@{ Device='PC-CUDA';   Path=$PcCudaFinal   },
    [pscustomobject]@{ Device='Phone-CPU'; Path=$PhoneCpuFinal },
    [pscustomobject]@{ Device='Phone-GPU'; Path=$PhoneGpuFinal }
)

foreach ($x in $inputs) {
    Require-File $x.Path "$($x.Device) latency CSV"
    Write-Host ("[i] {0,-9} <- {1}" -f $x.Device, $x.Path)
}

$out = Join-Path $root 'results\latency_table.csv'
$outDir = Split-Path -Parent $out
if (-not (Test-Path -LiteralPath $outDir)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}

function Read-Latency([string]$Path, [string]$Device) {
    $rows = @(Import-Csv -LiteralPath $Path)
    if ($rows.Count -eq 0) {
        throw "$Device source is empty: $Path"
    }

    $map = @{}

    foreach ($r in $rows) {
        if (-not ($r.PSObject.Properties.Name -contains 'arch_id') -or
            [string]::IsNullOrWhiteSpace([string]$r.arch_id)) {
            throw "$Device source must contain a non-empty arch_id column: $Path"
        }

        $id = ([string]$r.arch_id).Trim()

        # Prefer aggregate/median columns. PC summary.csv produced by the canonical
        # profiler uses <metric>_median_ms (e.g. exec_median_ms). Phone final.csv
        # uses latency_ms.
        $value = $null
        foreach ($c in @(
            'exec_median_ms',
            'latency_median_ms',
            'median_ms',
            'latency_ms',
            'median_exec_ms',
            'exec_ms'
        )) {
            if (($r.PSObject.Properties.Name -contains $c) -and
                -not [string]::IsNullOrWhiteSpace([string]$r.$c)) {
                $parsed = 0.0
                if (-not [double]::TryParse(
                    [string]$r.$c,
                    [System.Globalization.NumberStyles]::Float,
                    [System.Globalization.CultureInfo]::InvariantCulture,
                    [ref]$parsed
                )) {
                    throw "$Device has a non-numeric value in '$c' for arch_id=$id : '$($r.$c)'"
                }
                $value = $parsed
                break
            }
        }

        if ($null -eq $value) {
            $available = ($r.PSObject.Properties.Name -join ', ')
            throw "$Device source must contain one of exec_median_ms, latency_median_ms, median_ms, latency_ms, median_exec_ms, exec_ms. Available columns: $available"
        }

        if ($map.ContainsKey($id)) {
            throw "$Device source contains duplicate arch_id=$id. Stage 06 expects one aggregate row per architecture."
        }

        $map[$id] = [double]$value
    }

    if ($map.Count -ne 42) {
        throw "$Device source must contain exactly 42 unique architectures; found $($map.Count): $Path"
    }

    Write-Host ("[OK] {0,-9}: 42 architectures" -f $Device) -ForegroundColor Green
    return $map
}

$cpu  = Read-Latency $PcCpuFinal    'PC-CPU'
$cuda = Read-Latency $PcCudaFinal   'PC-CUDA'
$pcpu = Read-Latency $PhoneCpuFinal 'Phone-CPU'
$pgpu = Read-Latency $PhoneGpuFinal 'Phone-GPU'

$ids = @(
    $cpu.Keys |
    Where-Object {
        $cuda.ContainsKey($_) -and
        $pcpu.ContainsKey($_) -and
        $pgpu.ContainsKey($_)
    } |
    Sort-Object
)

if ($ids.Count -ne 42) {
    throw "Expected 42 common arch_id values across all four targets, found $($ids.Count)."
}

$rows = foreach ($id in $ids) {
    [pscustomobject]@{
        arch_id           = $id
        pc_torch_cpu_ms   = $cpu[$id]
        pc_torch_cuda_ms  = $cuda[$id]
        phone_cpu_ms      = $pcpu[$id]
        phone_gpu_ms      = $pgpu[$id]
    }
}

$rows | Export-Csv -LiteralPath $out -NoTypeInformation -Encoding UTF8
Write-Host "[OK] wrote $out ($($rows.Count) rows)" -ForegroundColor Green
