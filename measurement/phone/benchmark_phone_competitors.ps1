# =============================================================================================
# Stage 13 - competitor validation on the phone (derived from benchmark_phone.ps1, Stage 11).
# The timing protocol is unchanged: thermal gate before every run, randomized order with the same
# seed rule, 1 discarded burn-in round + 15 recorded rounds, fixed anchor at start/mid/end,
# warm-up 20 + 200 timed runs, taskset c0 (cores 6-7) + 2 XNNPACK threads on CPU.
# Differences (all additive):
#   * accepts manifests with schema latfacenas-phone-competitor-export-v1;
#   * GPU mode: the anchor and the LAT-FaceNAS controls must be fully delegated (as in Stage 11);
#     competitors are NOT required to be fully delegated - delegation is recorded instead
#     (delegated nodes / total nodes / partitions). A competitor for which the GPU delegate cannot
#     be applied or benchmark_model fails is excluded after a logged GPU preflight
#     (gpu_preflight.csv + gpu_preflight_raw.txt keep the full evidence);
#   * extra columns: role, name, gpu_delegated_nodes, gpu_total_nodes, gpu_partitions.
# =============================================================================================
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('cpu','gpu')]
    [string]$Mode,

    [Parameter(Mandatory=$true)]
    [string]$Manifest,

    [Parameter(Mandatory=$false)]
    [string]$Architectures = '',

    [Parameter(Mandatory=$true)]
    [string]$OutDir,

    [string]$Adb = 'D:\platform-tools\adb.exe',
    [string]$Bench = '/data/local/tmp/benchmark_model',
    [string]$PhoneTmp = '/data/local/tmp/latfacenas_final_validation',

    [int]$Rounds = 15,
    [int]$BurnInRounds = 1,
    [int]$Warmup = 20,
    [double]$WarmupMinSecs = 0.5,
    [int]$Runs = 200,
    [double]$MinSecs = 5.0,
    [int]$Threads = 2,

    [double]$ApMaxC = 39.0,
    [double]$SkinMaxC = 36.5,
    [int]$GateSampleSec = 5,
    [int]$GateConsecutiveSamples = 3,
    [int]$GateSettleSec = 10,
    [int]$GateMaxWaitSec = 900,

    [int]$BaseSeed = 2025,
    [string]$AnchorArchIdPrefix = '5776f7f65fad',

    [double]$TauTolerance = 0.05,
    [double]$MinAgreement = 0.80,
    [double]$AnchorDriftInformationalPct = 20.0,
    [int]$BootstrapReps = 10000,
    [int]$BootstrapSeed = 2025,

    [switch]$PreflightOnly,
    [switch]$Resume
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProtocolVersion = 'latfacenas-final-hardware-validation-v1.0'

function Write-Info([string]$Message) { Write-Host "[i] $Message" -ForegroundColor Cyan }
function Write-Ok([string]$Message)   { Write-Host "[OK] $Message" -ForegroundColor Green }
function Write-Warn([string]$Message) { Write-Host "[!] $Message" -ForegroundColor Yellow }

function Get-Sha256Lower([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Invoke-AdbText {
    param([string]$ShellCommand, [switch]$AllowFailure)
    $old = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $raw = & $Adb shell $ShellCommand 2>&1
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $old
    }
    $text = ($raw | ForEach-Object { $_.ToString() }) -join "`n"
    if (($code -ne 0) -and (-not $AllowFailure)) {
        throw "adb shell failed (exit=$code): $ShellCommand`n$text"
    }
    return $text.Trim()
}

function Get-LatencyMs([string]$Text) {
    $m = [regex]::Match($Text, 'Inference timings in us:.*?Inference \(avg\):\s*([0-9.]+)', 'Singleline')
    if (-not $m.Success) { throw 'Could not parse benchmark_model inference average.' }
    return [double]$m.Groups[1].Value / 1000.0
}

function Get-Thermal {
    $txt = Invoke-AdbText 'dumpsys thermalservice' -AllowFailure
    $status = $null
    $ap = $null
    $skin = $null
    $bat = $null
    $pa = $null
    $usb = $null

    $m = [regex]::Match($txt, 'Thermal Status:\s*([0-9]+)')
    if ($m.Success) { $status = [int]$m.Groups[1].Value }

    $section = $txt
    $idx = $txt.IndexOf('Current temperatures from HAL:')
    if ($idx -ge 0) {
        $section = $txt.Substring($idx)
        $idx2 = $section.IndexOf('Current cooling devices from HAL:')
        if ($idx2 -gt 0) { $section = $section.Substring(0, $idx2) }
    }

    foreach ($name in @('AP','SKIN','BAT','PA','USB')) {
        $pattern = 'Temperature\{mValue=([-0-9.]+),\s*mType=[0-9]+,\s*mName=' + $name + ',\s*mStatus=([0-9]+)\}'
        $tm = [regex]::Match($section, $pattern)
        if ($tm.Success) {
            $v = [double]$tm.Groups[1].Value
            switch ($name) {
                'AP'   { $ap = $v }
                'SKIN' { $skin = $v }
                'BAT'  { $bat = $v }
                'PA'   { $pa = $v }
                'USB'  { $usb = $v }
            }
        }
    }

    return [pscustomobject]@{
        timestamp = (Get-Date).ToString('o')
        status = $status
        ap_c = $ap
        skin_c = $skin
        bat_c = $bat
        pa_c = $pa
        usb_c = $usb
    }
}

function Test-ThermalGate($Thermal) {
    if ($null -eq $Thermal.status -or $null -eq $Thermal.ap_c -or $null -eq $Thermal.skin_c) {
        return $false
    }
    return (([int]$Thermal.status -eq 0) -and
            ([double]$Thermal.ap_c -le $ApMaxC) -and
            ([double]$Thermal.skin_c -le $SkinMaxC))
}

function Wait-ThermalGate {
    param([string]$Context, [System.Collections.ArrayList]$TraceRows)
    $start = Get-Date

    while ($true) {
        $okCount = 0
        while ($okCount -lt $GateConsecutiveSamples) {
            $elapsed = ((Get-Date) - $start).TotalSeconds
            if ($elapsed -ge $GateMaxWaitSec) {
                throw "Thermal gate timeout after $GateMaxWaitSec seconds: $Context"
            }

            $t = Get-Thermal
            $pass = Test-ThermalGate $t
            if ($pass) { $okCount++ } else { $okCount = 0 }

            [void]$TraceRows.Add([pscustomobject]@{
                context = $Context
                phase = 'sample'
                elapsed_sec = [math]::Round($elapsed,1)
                gate_pass_this_sample = $pass
                consecutive_passes = $okCount
                thermal_status = $t.status
                ap_c = $t.ap_c
                skin_c = $t.skin_c
                bat_c = $t.bat_c
                pa_c = $t.pa_c
                usb_c = $t.usb_c
                timestamp = $t.timestamp
            })

            Write-Host ("    gate {0,-30} t={1,5:N0}s | status={2} AP={3,4:N1} C SKIN={4,4:N1} C | pass={5}/{6}" -f `
                $Context,$elapsed,$t.status,$t.ap_c,$t.skin_c,$okCount,$GateConsecutiveSamples)

            if ($okCount -lt $GateConsecutiveSamples) {
                Start-Sleep -Seconds $GateSampleSec
            }
        }

        if ($GateSettleSec -gt 0) {
            Write-Info "thermal gate satisfied; passive settling ${GateSettleSec}s..."
            Start-Sleep -Seconds $GateSettleSec
        }

        $final = Get-Thermal
        $finalPass = Test-ThermalGate $final
        $elapsedFinal = ((Get-Date) - $start).TotalSeconds

        [void]$TraceRows.Add([pscustomobject]@{
            context = $Context
            phase = 'final_recheck'
            elapsed_sec = [math]::Round($elapsedFinal,1)
            gate_pass_this_sample = $finalPass
            consecutive_passes = if ($finalPass) { $GateConsecutiveSamples } else { 0 }
            thermal_status = $final.status
            ap_c = $final.ap_c
            skin_c = $final.skin_c
            bat_c = $final.bat_c
            pa_c = $final.pa_c
            usb_c = $final.usb_c
            timestamp = $final.timestamp
        })

        if ($finalPass) {
            return [pscustomobject]@{
                wait_sec = [math]::Round($elapsedFinal,1)
                final = $final
            }
        }

        Write-Warn 'final thermal re-check failed; restarting gate'
        Start-Sleep -Seconds $GateSampleSec
    }
}

function Get-EntryProp($Entry, [string]$Name, $Default) {
    if ($null -ne $Entry -and ($Entry.PSObject.Properties.Name -contains $Name)) { return $Entry.$Name }
    return $Default
}

function Get-DelegationStats([string]$Text) {
    $m = [regex]::Match($Text, 'Replacing\s+([0-9]+)\s+out of\s+([0-9]+)\s+node\(s\) with delegate \(([^)]*)\) node,\s*yielding\s+([0-9]+)\s+partitions')
    $gpuMatches = @([regex]::Matches($Text, 'Replacing\s+([0-9]+)\s+out of\s+([0-9]+)\s+node\(s\) with delegate \(([^)]*Gpu[^)]*)\) node,\s*yielding\s+([0-9]+)\s+partitions'))
    if ($gpuMatches.Count -gt 0) { $m = $gpuMatches[$gpuMatches.Count - 1] }
    if (-not $m.Success) {
        return [pscustomobject]@{ delegated = $null; total = $null; partitions = $null; delegate = $null }
    }
    return [pscustomobject]@{
        delegated = [int]$m.Groups[1].Value
        total = [int]$m.Groups[2].Value
        partitions = [int]$m.Groups[4].Value
        delegate = [string]$m.Groups[3].Value
    }
}

function Invoke-Benchmark([string]$RemoteFile, [bool]$RequireFull = $true) {
    $common = "--graph=$PhoneTmp/$RemoteFile --warmup_runs=$Warmup --warmup_min_secs=$WarmupMinSecs --num_runs=$Runs --min_secs=$MinSecs"

    if ($Mode -eq 'cpu') {
        $cmd = "taskset c0 $Bench $common --use_gpu=false --num_threads=$Threads"
    }
    else {
        $cmd = "$Bench $common --use_gpu=true"
    }

    $old = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $raw = & $Adb shell $cmd 2>&1
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $old
    }

    $text = ($raw | ForEach-Object { $_.ToString() }) -join "`n"
    if ($code -ne 0) {
        throw "benchmark failed for $RemoteFile (exit=$code)`n$text"
    }

    $fullDelegation = $null
    $stats = [pscustomobject]@{ delegated = $null; total = $null; partitions = $null; delegate = $null }
    if ($Mode -eq 'gpu') {
        $gpuCreated = ($text -match 'GPU delegate created|Created TensorFlow Lite delegate for GPU')
        $fullDelegation = [bool]($text -match 'completely executed by the delegate')
        $stats = Get-DelegationStats $text
        if (-not $gpuCreated) { throw "GPU delegate was not created for $RemoteFile" }
        if ($RequireFull -and (-not $fullDelegation)) { throw "GPU model was not fully delegated: $RemoteFile" }
    }

    return [pscustomobject]@{
        latency_ms = Get-LatencyMs $text
        raw = $text
        gpu_full_delegation = $fullDelegation
        gpu_delegated_nodes = $stats.delegated
        gpu_total_nodes = $stats.total
        gpu_partitions = $stats.partitions
    }
}

function Get-Median($Values) {
    $x = @($Values | ForEach-Object { [double]$_ } | Sort-Object)
    if ($x.Count -eq 0) { return $null }
    if (($x.Count % 2) -eq 1) {
        return [double]$x[[int][math]::Floor($x.Count / 2)]
    }
    $i = [int][math]::Floor($x.Count / 2)
    return ([double]$x[$i-1] + [double]$x[$i]) / 2.0
}

function Get-StdDev($Values) {
    $x = @($Values | ForEach-Object { [double]$_ })
    if ($x.Count -lt 2) { return 0.0 }
    $mean = ($x | Measure-Object -Average).Average
    $ss = 0.0
    foreach ($v in $x) {
        $ss += ($v - $mean) * ($v - $mean)
    }
    return [math]::Sqrt($ss / ($x.Count - 1))
}

function Get-KendallTau($X, $Y) {
    $xs = @($X | ForEach-Object { [double]$_ })
    $ys = @($Y | ForEach-Object { [double]$_ })
    if ($xs.Count -ne $ys.Count) { throw 'Kendall inputs have different lengths.' }

    $concordant = 0
    $discordant = 0
    for ($i = 0; $i -lt $xs.Count; $i++) {
        for ($j = $i + 1; $j -lt $xs.Count; $j++) {
            $a = ($xs[$i] - $xs[$j]) * ($ys[$i] - $ys[$j])
            if ($a -gt 0) { $concordant++ }
            elseif ($a -lt 0) { $discordant++ }
        }
    }

    $den = $concordant + $discordant
    if ($den -eq 0) { return [double]::NaN }
    return [double]($concordant - $discordant) / [double]$den
}

function Get-Quantile($Values, [double]$Q) {
    $x = @($Values | ForEach-Object { [double]$_ } | Sort-Object)
    if ($x.Count -eq 0) { return [double]::NaN }
    if ($x.Count -eq 1) { return [double]$x[0] }

    $pos = $Q * ($x.Count - 1)
    $lo = [int][math]::Floor($pos)
    $hi = [int][math]::Ceiling($pos)
    if ($lo -eq $hi) { return [double]$x[$lo] }

    $w = $pos - $lo
    return ([double]$x[$lo] * (1.0 - $w)) + ([double]$x[$hi] * $w)
}

function Get-BootstrapKendallCI($X, $Y, [int]$Reps, [int]$Seed) {
    $xs = @($X | ForEach-Object { [double]$_ })
    $ys = @($Y | ForEach-Object { [double]$_ })
    $rng = [System.Random]::new($Seed)
    $taus = New-Object System.Collections.Generic.List[double]

    for ($r = 0; $r -lt $Reps; $r++) {
        $bx = @()
        $by = @()
        for ($i = 0; $i -lt $xs.Count; $i++) {
            $k = $rng.Next(0, $xs.Count)
            $bx += $xs[$k]
            $by += $ys[$k]
        }
        $tau = Get-KendallTau $bx $by
        if (-not [double]::IsNaN($tau)) {
            $taus.Add([double]$tau)
        }
    }

    return [pscustomobject]@{
        low = Get-Quantile $taus 0.025
        high = Get-Quantile $taus 0.975
        valid_reps = $taus.Count
    }
}

function Save-Evidence(
    [System.Collections.ArrayList]$BurninRows,
    [System.Collections.ArrayList]$BurninAnchorRows,
    [System.Collections.ArrayList]$RoundRows,
    [System.Collections.ArrayList]$AnchorRows,
    [System.Collections.ArrayList]$GateTrace,
    [string]$BurninCsv,
    [string]$BurninAnchorCsv,
    [string]$RoundsCsv,
    [string]$AnchorCsv,
    [string]$GateCsv
) {
    $BurninRows | Export-Csv -LiteralPath $BurninCsv -NoTypeInformation -Encoding UTF8
    $BurninAnchorRows | Export-Csv -LiteralPath $BurninAnchorCsv -NoTypeInformation -Encoding UTF8
    $RoundRows | Export-Csv -LiteralPath $RoundsCsv -NoTypeInformation -Encoding UTF8
    $AnchorRows | Export-Csv -LiteralPath $AnchorCsv -NoTypeInformation -Encoding UTF8
    $GateTrace | Export-Csv -LiteralPath $GateCsv -NoTypeInformation -Encoding UTF8
}

# ---------------------------------------------------------------- preflight

if (-not (Test-Path -LiteralPath $Manifest -PathType Leaf)) {
    throw "Manifest not found: $Manifest"
}
if (-not (Test-Path -LiteralPath $Adb -PathType Leaf)) {
    $cmd = Get-Command adb.exe -ErrorAction SilentlyContinue
    if ($null -eq $cmd) {
        throw "adb.exe not found. Expected $Adb or adb.exe on PATH."
    }
    $Adb = $cmd.Source
}
if ($Rounds -lt 2) { throw 'Rounds must be >= 2.' }
if ($BurnInRounds -lt 0) { throw 'BurnInRounds must be >= 0.' }
if ($Warmup -lt 1 -or $Runs -lt 1) { throw 'Warmup and Runs must be positive.' }
if ($MinSecs -le 0 -or $WarmupMinSecs -lt 0) { throw 'MinSecs must be >0 and WarmupMinSecs >=0.' }
if ($Mode -eq 'cpu' -and $Threads -ne 2) {
    Write-Warn "canonical Phone-CPU final-validation protocol uses Threads=2; requested Threads=$Threads"
}
if ($PhoneTmp -notmatch '^/data/local/tmp/[A-Za-z0-9_-]+$') {
    throw 'Use a dedicated /data/local/tmp phone directory.'
}

$manifestObj = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
$manifestSchema = [string]$manifestObj.schema_version

if ($manifestSchema -eq 'latfacenas-phone-final-validation-export-v1') {
    if ($manifestObj.purpose -ne 'final_validation') {
        throw "Unexpected manifest purpose: $($manifestObj.purpose)"
    }
    if (-not $manifestObj.complete) {
        throw 'Phone final-validation export manifest is not complete.'
    }
    $entries = @($manifestObj.candidates | Where-Object { $_.status -eq 'ok' })
    $anchor = $manifestObj.anchor
    if ($null -eq $anchor -or $anchor.status -ne 'ok') {
        throw 'Fixed anchor export is missing or failed.'
    }
    if ($entries.Count -ne [int]$manifestObj.candidate_count_expected) {
        throw "Candidate count mismatch in manifest."
    }
    if (@($entries.arch_id | Select-Object -Unique).Count -ne $entries.Count) {
        throw 'Duplicate candidate architecture IDs in manifest.'
    }
    if (-not ([string]$anchor.arch_id).StartsWith($AnchorArchIdPrefix)) {
        throw "Manifest anchor does not match expected prefix $AnchorArchIdPrefix"
    }

    if (-not $Architectures) {
        throw '-Architectures is required for a final-validation manifest.'
    }
    if (-not (Test-Path -LiteralPath $Architectures -PathType Leaf)) {
        throw "Architecture source not found: $Architectures"
    }
    $archSha = Get-Sha256Lower $Architectures
    if ($archSha -ne ([string]$manifestObj.source_architectures_sha256).ToLowerInvariant()) {
        throw 'Manifest/source architecture SHA256 mismatch.'
    }
}
elseif ($manifestSchema -eq 'latfacenas-phone-competitor-export-v1') {
    if ($manifestObj.purpose -ne 'competitor_validation') {
        throw "Unexpected manifest purpose: $($manifestObj.purpose)"
    }
    if (-not $manifestObj.complete) {
        throw 'Competitor export manifest is not complete.'
    }
    $entries = @($manifestObj.candidates | Where-Object { $_.status -eq 'ok' })
    $anchor = $manifestObj.anchor
    if ($null -eq $anchor -or $anchor.status -ne 'ok') {
        throw 'Fixed anchor export is missing or failed.'
    }
    if ($entries.Count -ne [int]$manifestObj.candidate_count_expected) {
        throw 'Candidate count mismatch in competitor manifest.'
    }
    if (@($entries.arch_id | Select-Object -Unique).Count -ne $entries.Count) {
        throw 'Duplicate entry IDs in competitor manifest.'
    }
    if (-not ([string]$anchor.arch_id).StartsWith($AnchorArchIdPrefix)) {
        throw "Manifest anchor does not match expected prefix $AnchorArchIdPrefix"
    }
    if (@($entries | Where-Object { (Get-EntryProp $_ 'role' '') -like 'control*' }).Count -lt 1) {
        throw 'Competitor manifest has no LAT-FaceNAS control model.'
    }
}
elseif ($manifestSchema -eq 'latfacenas-phone-export-v1') {
    if (-not $manifestObj.complete) {
        throw 'Phone profiling export manifest is not complete.'
    }
    $entries = @($manifestObj.exports | Where-Object { $_.status -eq 'ok' })
    $anchorMatches = @($entries | Where-Object { ([string]$_.arch_id).StartsWith($AnchorArchIdPrefix) })
    if ($anchorMatches.Count -ne 1) {
        throw "Expected exactly one profiling anchor matching $AnchorArchIdPrefix; found $($anchorMatches.Count)."
    }
    $anchor = $anchorMatches[0]
}
else {
    throw "Unexpected manifest schema: $manifestSchema"
}

$modelDir = Split-Path -Parent $Manifest
$allLocalRecords = @($entries) + @($anchor)
foreach ($e in $allLocalRecords) {
    $local = Join-Path $modelDir ([string]$e.file)
    if (-not (Test-Path -LiteralPath $local -PathType Leaf)) {
        throw "Missing TFLite model: $local"
    }
    $hash = Get-Sha256Lower $local
    if ($hash -ne ([string]$e.sha256).ToLowerInvariant()) {
        throw "TFLite hash mismatch: $local"
    }
}

$devices = & $Adb devices
if ($LASTEXITCODE -ne 0 -or @($devices | Where-Object { $_ -match '\sdevice$' }).Count -ne 1) {
    throw 'Exactly one authorized Android device is required.'
}

$benchCheck = Invoke-AdbText "if [ -x $Bench ]; then echo OK; else echo MISSING; fi"
if ($benchCheck -notmatch 'OK') {
    throw "benchmark_model missing or not executable: $Bench"
}

$thermalProbe = Get-Thermal
if ($null -eq $thermalProbe.status -or $null -eq $thermalProbe.ap_c -or $null -eq $thermalProbe.skin_c) {
    throw 'Could not read Thermal Status/AP/SKIN from dumpsys thermalservice on this phone.'
}

$deviceName = if ($Mode -eq 'cpu') { 'Phone-CPU' } else { 'Phone-GPU' }

Write-Host ('=' * 76)
Write-Host "LAT-FaceNAS | $deviceName FINAL HARDWARE VALIDATION"
Write-Host ('=' * 76)
Write-Ok "$($entries.Count) candidate TFLite files + fixed anchor verified locally"
Write-Info "protocol=$ProtocolVersion | recorded rounds=$Rounds | burn-in rounds=$BurnInRounds | seed=$BaseSeed"
Write-Info "benchmark: warmup_runs=$Warmup | warmup_min_secs=$WarmupMinSecs | num_runs=$Runs | min_secs=$MinSecs"
if ($Mode -eq 'cpu') {
    Write-Info "CPU: taskset c0 (CPU6-7), XNNPACK threads=$Threads"
}
else {
    Write-Info 'GPU: TFLite GPU delegate; full delegation required; CPU affinity not forced'
}
Write-Info "thermal gate: status=0, AP<=${ApMaxC} C, SKIN<=${SkinMaxC} C"
Write-Info "anchor: $($anchor.file) | arch_id=$($anchor.arch_id) | $([double]$anchor.macs_m) M MACs"
Write-Info "strict rank gate: tau spread <= $TauTolerance and mean agreement >= $MinAgreement"
Write-Info 'strict rank gate is diagnostic; completed evidence is retained as stable or noise_limited'

if ($PreflightOnly) {
    $probeTrace = New-Object System.Collections.ArrayList
    [void](Invoke-AdbText "rm -rf $PhoneTmp && mkdir -p $PhoneTmp")
    $anchorLocal = Join-Path $modelDir ([string]$anchor.file)
    & $Adb push $anchorLocal "$PhoneTmp/$($anchor.file)" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'adb push failed for preflight anchor.' }

    $remoteHash = Invoke-AdbText "sha256sum $PhoneTmp/$($anchor.file)"
    if (($remoteHash -split '\s+')[0].ToLowerInvariant() -ne ([string]$anchor.sha256).ToLowerInvariant()) {
        throw 'Preflight anchor hash mismatch on phone.'
    }

    $g = Wait-ThermalGate 'preflight_anchor' $probeTrace
    $b = Invoke-Benchmark ([string]$anchor.file)
    Write-Ok ("preflight runtime anchor passed: {0:N5} ms | gate wait {1:N1}s" -f $b.latency_ms,$g.wait_sec)
    if ($Mode -eq 'gpu') {
        Write-Ok 'GPU preflight confirmed full delegate execution.'
    }
    Write-Ok 'PREFLIGHT PASS: local lineage, phone connection, thermal telemetry, runtime, and anchor execution are valid.'
    return
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$burninCsv       = Join-Path $OutDir 'burnin.csv'
$burninAnchorCsv = Join-Path $OutDir 'burnin_anchor.csv'
$roundsCsv       = Join-Path $OutDir 'rounds.csv'
$anchorCsv       = Join-Path $OutDir 'anchor.csv'
$finalCsv        = Join-Path $OutDir 'final.csv'
$gateCsv         = Join-Path $OutDir 'gate.csv'
$rawLog          = Join-Path $OutDir 'raw.txt'
$provJson        = Join-Path $OutDir 'provenance.json'
$stateJson       = Join-Path $OutDir 'session_state.json'

$existingOutputs = @(
    @(
        $burninCsv,$burninAnchorCsv,$roundsCsv,$anchorCsv,$finalCsv,$gateCsv,$rawLog,$provJson,$stateJson
    ) | Where-Object { Test-Path -LiteralPath $_ }
)

if ($existingOutputs.Count -gt 0 -and -not $Resume) {
    throw "REFUSED: output evidence already exists. Use -Resume only for the same interrupted protocol/session: $($existingOutputs -join ', ')"
}
if ($Resume -and $existingOutputs.Count -gt 0 -and -not (Test-Path -LiteralPath $stateJson)) {
    throw '-Resume requested but session_state.json is missing.'
}

$resumeContext = [ordered]@{
    protocol_version = $ProtocolVersion
    device = $deviceName
    manifest_sha256 = Get-Sha256Lower $Manifest
    architecture_source_sha256 = if ($Architectures) { Get-Sha256Lower $Architectures } else { $null }
    candidate_count = $entries.Count
    fixed_anchor_arch_id = [string]$anchor.arch_id
    recorded_rounds = $Rounds
    burn_in_rounds = $BurnInRounds
    base_seed = $BaseSeed
    warmup_runs = $Warmup
    warmup_min_secs = $WarmupMinSecs
    timed_runs = $Runs
    min_secs = $MinSecs
    threads = if ($Mode -eq 'cpu') { $Threads } else { $null }
    ap_max_c = $ApMaxC
    skin_max_c = $SkinMaxC
    gate_sample_sec = $GateSampleSec
    gate_consecutive_samples = $GateConsecutiveSamples
    gate_settle_sec = $GateSettleSec
    gate_max_wait_sec = $GateMaxWaitSec
    tau_tolerance = $TauTolerance
    min_agreement = $MinAgreement
    bootstrap_reps = $BootstrapReps
    bootstrap_seed = $BootstrapSeed
}
$resumeContextJson = $resumeContext | ConvertTo-Json -Depth 6 -Compress
$completedBurnin = 0
$completedRecorded = 0
$originalSessionStart = (Get-Date).ToString('o')

function Save-SessionState([string]$Status, [int]$BurninDone, [int]$RecordedDone) {
    $state = [ordered]@{
        schema_version = 'latfacenas-phone-final-validation-state-v1'
        status = $Status
        original_session_start = $originalSessionStart
        updated_at = (Get-Date).ToString('o')
        context_json = $resumeContextJson
        completed_burn_in_rounds = $BurninDone
        completed_recorded_rounds = $RecordedDone
    }
    $tmp = "$stateJson.tmp"
    $state | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination $stateJson -Force
}

if ($Resume -and (Test-Path -LiteralPath $stateJson)) {
    $state = Get-Content -LiteralPath $stateJson -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([string]$state.context_json -ne $resumeContextJson) {
        throw 'Resume context mismatch; refusing to mix different measurement protocols or inputs.'
    }
    if ($state.status -eq 'COMPLETE' -and (Test-Path -LiteralPath $provJson)) {
        Write-Ok 'session already COMPLETE; nothing to resume.'
        return
    }
    $completedBurnin = [int]$state.completed_burn_in_rounds
    $completedRecorded = [int]$state.completed_recorded_rounds
    $originalSessionStart = [string]$state.original_session_start
    Write-Info "resume: burn-in=$completedBurnin/$BurnInRounds; recorded=$completedRecorded/$Rounds"
}
elseif (-not $Resume) {
    Save-SessionState 'IN_PROGRESS' 0 0
}

$pids = Invoke-AdbText 'pidof benchmark_model' -AllowFailure
if ($pids) {
    throw "benchmark_model is already running ($pids). Finish that session first."
}

[void](Invoke-AdbText "rm -rf $PhoneTmp && mkdir -p $PhoneTmp")
Write-Info "pushing $($entries.Count) candidates + fixed anchor to phone..."

$filesToPush = @($entries) + @($anchor)
foreach ($e in $filesToPush) {
    $local = Join-Path $modelDir ([string]$e.file)
    & $Adb push $local "$PhoneTmp/$($e.file)" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "adb push failed: $($e.file)" }

    $remoteHash = Invoke-AdbText "sha256sum $PhoneTmp/$($e.file)"
    if (($remoteHash -split '\s+')[0].ToLowerInvariant() -ne ([string]$e.sha256).ToLowerInvariant()) {
        throw "Phone file hash mismatch: $($e.file)"
    }
}
Write-Ok 'candidate and anchor files pushed and verified on phone'

# --------------------------------------------------------------- GPU preflight (competitors)
$preflightCsv = Join-Path $OutDir 'gpu_preflight.csv'
$preflightRaw = Join-Path $OutDir 'gpu_preflight_raw.txt'
$excludedIds = @()
if ($Mode -eq 'gpu') {
    if ($Resume -and (Test-Path -LiteralPath $preflightCsv)) {
        $pf = @(Import-Csv -LiteralPath $preflightCsv)
        $excludedIds = @($pf | Where-Object { $_.status -ne 'ok' } | ForEach-Object { $_.arch_id })
        Write-Info "resume: reusing GPU preflight ($($excludedIds.Count) excluded)"
    }
    else {
        $pfRows = @()
        $pfTrace = New-Object System.Collections.ArrayList
        $pfWriter = New-Object System.IO.StreamWriter($preflightRaw, $false, [System.Text.Encoding]::UTF8)
        try {
            foreach ($e in @($entries | Where-Object { (Get-EntryProp $_ 'role' '') -eq 'competitor' })) {
                $g = Wait-ThermalGate "gpu_preflight_$($e.index)" $pfTrace
                $status = 'ok'; $err = ''; $b = $null
                try {
                    $b = Invoke-Benchmark ([string]$e.file) $false
                    $pfWriter.WriteLine("===== preflight | $($e.name) | file=$($e.file) | latency=$($b.latency_ms) ms =====")
                    $pfWriter.WriteLine($b.raw)
                }
                catch {
                    $status = 'failed'
                    $err = $_.Exception.Message
                    $pfWriter.WriteLine("===== preflight | $($e.name) | file=$($e.file) | FAILED =====")
                    $pfWriter.WriteLine($err)
                }
                $pfWriter.Flush()
                $pfRows += [pscustomobject]@{
                    arch_id = [string]$e.arch_id
                    name = [string](Get-EntryProp $e 'name' $e.file)
                    file = [string]$e.file
                    status = $status
                    latency_ms = if ($b) { [double]$b.latency_ms } else { $null }
                    gpu_full_delegation = if ($b) { $b.gpu_full_delegation } else { $null }
                    gpu_delegated_nodes = if ($b) { $b.gpu_delegated_nodes } else { $null }
                    gpu_total_nodes = if ($b) { $b.gpu_total_nodes } else { $null }
                    gpu_partitions = if ($b) { $b.gpu_partitions } else { $null }
                    error = ($err -replace '\s+', ' ')
                    gate_wait_sec = [double]$g.wait_sec
                    timestamp = (Get-Date).ToString('o')
                }
                if ($status -eq 'ok') {
                    Write-Ok ("GPU preflight {0}: {1:N4} ms | full={2} | nodes {3}/{4} | partitions {5}" -f `
                        (Get-EntryProp $e 'name' $e.file),$b.latency_ms,$b.gpu_full_delegation,$b.gpu_delegated_nodes,$b.gpu_total_nodes,$b.gpu_partitions)
                }
                else {
                    Write-Warn "GPU preflight $((Get-EntryProp $e 'name' $e.file)) FAILED: $err"
                }
            }
        }
        finally {
            $pfWriter.Close()
        }
        $pfRows | Export-Csv -LiteralPath $preflightCsv -NoTypeInformation -Encoding UTF8
        $excludedIds = @($pfRows | Where-Object { $_.status -ne 'ok' } | ForEach-Object { $_.arch_id })
    }
    if ($excludedIds.Count -gt 0) {
        $entries = @($entries | Where-Object { $excludedIds -notcontains [string]$_.arch_id })
        Write-Warn "excluded from GPU timing (could not run on the GPU delegate): $($excludedIds -join ', ')"
    }
}

# --------------------------------------------------------------- measurement

function New-ArrayListFromCsv([string]$Path) {
    $list = New-Object System.Collections.ArrayList
    if (Test-Path -LiteralPath $Path) {
        foreach ($row in @(Import-Csv -LiteralPath $Path)) {
            [void]$list.Add($row)
        }
    }
    return $list
}

$gateTrace = if ($Resume) { New-ArrayListFromCsv $gateCsv } else { New-Object System.Collections.ArrayList }
$burninRows = if ($Resume) { New-ArrayListFromCsv $burninCsv } else { New-Object System.Collections.ArrayList }
$burninAnchorRows = if ($Resume) { New-ArrayListFromCsv $burninAnchorCsv } else { New-Object System.Collections.ArrayList }
$roundRows = if ($Resume) { New-ArrayListFromCsv $roundsCsv } else { New-Object System.Collections.ArrayList }
$anchorRows = if ($Resume) { New-ArrayListFromCsv $anchorCsv } else { New-Object System.Collections.ArrayList }

function Select-RowsThroughRound($Rows, [int]$MaxRound) {
    $list = New-Object System.Collections.ArrayList
    foreach ($row in @($Rows)) {
        if ([int]$row.round -le $MaxRound) {
            [void]$list.Add($row)
        }
    }
    return $list
}

# session_state.json is authoritative. If a crash happened after CSV checkpointing but before
# the state update, discard those extra rows and repeat the interrupted round prospectively.
if ($Resume) {
    $burninRows = Select-RowsThroughRound $burninRows $completedBurnin
    $burninAnchorRows = Select-RowsThroughRound $burninAnchorRows $completedBurnin
    $roundRows = Select-RowsThroughRound $roundRows $completedRecorded
    $anchorRows = Select-RowsThroughRound $anchorRows $completedRecorded
}

$rawWriter = New-Object System.IO.StreamWriter($rawLog, [bool]$Resume, [System.Text.Encoding]::UTF8)
$sessionStart = Get-Date

function Measure-Anchor(
    [int]$Round,
    [string]$Point,
    [bool]$IsBurnin
) {
    $phaseName = if ($IsBurnin) { "B${Round}_anchor_${Point}" } else { "R${Round}_anchor_${Point}" }
    $g = Wait-ThermalGate $phaseName $gateTrace
    $b = Invoke-Benchmark ([string]$anchor.file)

    $rawWriter.WriteLine("===== $phaseName | file=$($anchor.file) | latency=$($b.latency_ms) ms =====")
    $rawWriter.WriteLine($b.raw)
    $rawWriter.Flush()

    $row = [pscustomobject]@{
        round = $Round
        point = $Point
        arch_id = [string]$anchor.arch_id
        file = [string]$anchor.file
        latency_ms = [double]$b.latency_ms
        gpu_full_delegation = $b.gpu_full_delegation
        gate_wait_sec = [double]$g.wait_sec
        thermal_status = $g.final.status
        ap_c = $g.final.ap_c
        skin_c = $g.final.skin_c
        timestamp = (Get-Date).ToString('o')
    }

    if ($IsBurnin) {
        [void]$burninAnchorRows.Add($row)
    }
    else {
        [void]$anchorRows.Add($row)
    }

    Write-Ok ("anchor {0} {1}: {2:N5} ms" -f $phaseName,$Point,$b.latency_ms)
}

function Measure-CandidateRound(
    [int]$Round,
    [bool]$IsBurnin
) {
    $orderSeed = if ($IsBurnin) { $BaseSeed * 1000 - $Round } else { $BaseSeed * 1000 + $Round }
    $rng = [System.Random]::new($orderSeed)

    $decorated = @()
    foreach ($e in $entries) {
        $decorated += [pscustomobject]@{
            key = $rng.NextDouble()
            entry = $e
        }
    }
    $order = @($decorated | Sort-Object key | ForEach-Object { $_.entry })

    Measure-Anchor $Round 'start' $IsBurnin
    $midDone = $false

    for ($i = 0; $i -lt $order.Count; $i++) {
        if ((-not $midDone) -and ($i -eq [int][math]::Ceiling($order.Count / 2))) {
            Measure-Anchor $Round 'mid' $IsBurnin
            $midDone = $true
        }

        $e = $order[$i]
        $pos = $i + 1
        $prefix = if ($IsBurnin) { 'B' } else { 'R' }
        $ctx = "${prefix}${Round}_P${pos}_IDX$($e.index)"

        $g = Wait-ThermalGate $ctx $gateTrace
        $b = Invoke-Benchmark ([string]$e.file) ((Get-EntryProp $e 'role' 'candidate') -ne 'competitor')

        $rawWriter.WriteLine("===== $ctx | file=$($e.file) | macs=$($e.macs_m) | latency=$($b.latency_ms) ms =====")
        $rawWriter.WriteLine($b.raw)
        $rawWriter.Flush()

        $row = [pscustomobject]@{
            round = $Round
            order_seed = $orderSeed
            position = $pos
            index = [int]$e.index
            arch_id = [string]$e.arch_id
            file = [string]$e.file
            tflite_sha256 = [string]$e.sha256
            macs_m = [double]$e.macs_m
            blocks = [int]$e.blocks
            role = [string](Get-EntryProp $e 'role' 'candidate')
            name = [string](Get-EntryProp $e 'name' $e.file)
            latency_ms = [double]$b.latency_ms
            gpu_full_delegation = $b.gpu_full_delegation
            gpu_delegated_nodes = $b.gpu_delegated_nodes
            gpu_total_nodes = $b.gpu_total_nodes
            gpu_partitions = $b.gpu_partitions
            gate_wait_sec = [double]$g.wait_sec
            thermal_status = $g.final.status
            ap_c = $g.final.ap_c
            skin_c = $g.final.skin_c
            timestamp = (Get-Date).ToString('o')
        }

        if ($IsBurnin) {
            [void]$burninRows.Add($row)
        }
        else {
            [void]$roundRows.Add($row)
        }

        Write-Ok ("{0} P{1:D2} IDX{2:D2} {3} | {4:N5} ms" -f `
            "${prefix}${Round}",$pos,[int]$e.index,([string]$e.arch_id).Substring(0,12),$b.latency_ms)
    }

    if (-not $midDone) {
        Measure-Anchor $Round 'mid' $IsBurnin
    }
    Measure-Anchor $Round 'end' $IsBurnin
}

try {
    $initial = Wait-ThermalGate 'initial_session_gate' $gateTrace
    Write-Ok ("initial thermal gate passed after {0:N1}s" -f $initial.wait_sec)

    for ($burn = $completedBurnin + 1; $burn -le $BurnInRounds; $burn++) {
        Write-Host ''
        Write-Host "-------------------- BURN-IN $burn / $BurnInRounds --------------------"
        Measure-CandidateRound $burn $true
        Save-Evidence $burninRows $burninAnchorRows $roundRows $anchorRows $gateTrace `
            $burninCsv $burninAnchorCsv $roundsCsv $anchorCsv $gateCsv
        Save-SessionState 'IN_PROGRESS' $burn $completedRecorded
        Write-Info "checkpoint saved after burn-in $burn"
    }

    for ($round = $completedRecorded + 1; $round -le $Rounds; $round++) {
        Write-Host ''
        Write-Host "-------------------- RECORDED ROUND $round / $Rounds --------------------"
        Measure-CandidateRound $round $false
        Save-Evidence $burninRows $burninAnchorRows $roundRows $anchorRows $gateTrace `
            $burninCsv $burninAnchorCsv $roundsCsv $anchorCsv $gateCsv
        Save-SessionState 'IN_PROGRESS' $BurnInRounds $round
        Write-Info "checkpoint saved after recorded round $round"
    }
}
finally {
    $rawWriter.Close()
    Save-Evidence $burninRows $burninAnchorRows $roundRows $anchorRows $gateTrace `
        $burninCsv $burninAnchorCsv $roundsCsv $anchorCsv $gateCsv
}

# --------------------------------------------------------------- aggregate

$finalRows = @()
foreach ($e in $entries) {
    $r = @($roundRows | Where-Object { $_.arch_id -eq $e.arch_id } | Sort-Object round)
    if ($r.Count -ne $Rounds) {
        throw "Architecture $($e.arch_id) has $($r.Count) recorded measurements; expected $Rounds."
    }

    $vals = @($r | ForEach-Object { [double]$_.latency_ms })
    $mean = ($vals | Measure-Object -Average).Average
    $std = Get-StdDev $vals
    $median = Get-Median $vals
    $cv = if ($mean -gt 0) { 100.0 * $std / $mean } else { $null }

    $row = [ordered]@{
        index = [int]$e.index
        arch_id = [string]$e.arch_id
        file = [string]$e.file
        tflite_sha256 = [string]$e.sha256
        macs_m = [double]$e.macs_m
        blocks = [int]$e.blocks
        role = [string](Get-EntryProp $e 'role' 'candidate')
        name = [string](Get-EntryProp $e 'name' $e.file)
        gpu_full_delegation = if ($Mode -eq 'gpu') { [string]$r[0].gpu_full_delegation } else { $null }
        gpu_delegated_nodes = if ($Mode -eq 'gpu') { [string]$r[0].gpu_delegated_nodes } else { $null }
        gpu_total_nodes = if ($Mode -eq 'gpu') { [string]$r[0].gpu_total_nodes } else { $null }
        gpu_partitions = if ($Mode -eq 'gpu') { [string]$r[0].gpu_partitions } else { $null }
        latency_ms = [double]$median
        median_ms = [double]$median
        mean_ms = [double]$mean
        std_ms = [double]$std
        cv_pct = [double]$cv
        min_ms = ($vals | Measure-Object -Minimum).Minimum
        max_ms = ($vals | Measure-Object -Maximum).Maximum
        n_rounds = $Rounds
        mean_gate_wait_sec = ($r.gate_wait_sec | Measure-Object -Average).Average
    }

    for ($rr = 1; $rr -le $Rounds; $rr++) {
        $row["r${rr}_ms"] = [double]$r[$rr - 1].latency_ms
    }

    $finalRows += [pscustomobject]$row
}

$finalRows = @($finalRows | Sort-Object index)
$finalRows | Export-Csv -LiteralPath $finalCsv -NoTypeInformation -Encoding UTF8

# --------------------------------------------------------------- diagnostics

$macs = @($finalRows | ForEach-Object { [double]$_.macs_m })
$blocks = @($finalRows | ForEach-Object { [double]$_.blocks })
$medianLatencies = @($finalRows | ForEach-Object { [double]$_.median_ms })

$perRoundValues = @()
$perRoundTau = @()
for ($round = 1; $round -le $Rounds; $round++) {
    $rr = @()
    foreach ($f in $finalRows) {
        $r = @($roundRows | Where-Object {
            $_.round -eq $round -and $_.arch_id -eq $f.arch_id
        })
        if ($r.Count -ne 1) {
            throw "Could not reconstruct recorded round $round for $($f.arch_id)."
        }
        $rr += [double]$r[0].latency_ms
    }
    $perRoundValues += ,@($rr)
    $perRoundTau += Get-KendallTau $macs $rr
}

$pairwiseAgreement = @()
for ($i = 0; $i -lt $perRoundValues.Count; $i++) {
    for ($j = $i + 1; $j -lt $perRoundValues.Count; $j++) {
        $pairwiseAgreement += Get-KendallTau $perRoundValues[$i] $perRoundValues[$j]
    }
}

$validRoundTau = @($perRoundTau | Where-Object { -not [double]::IsNaN([double]$_) })
$tauSpread = if ($validRoundTau.Count -gt 0) {
    (($validRoundTau | Measure-Object -Maximum).Maximum -
     ($validRoundTau | Measure-Object -Minimum).Minimum)
}
else {
    [double]::NaN
}

$validAgreements = @($pairwiseAgreement | Where-Object { -not [double]::IsNaN([double]$_) })
$meanAgreement = if ($validAgreements.Count -gt 0) {
    ($validAgreements | Measure-Object -Average).Average
}
else {
    1.0
}

$aggregateTauMacs = Get-KendallTau $macs $medianLatencies
$aggregateTauBlocks = Get-KendallTau $blocks $medianLatencies
$bootstrap = Get-BootstrapKendallCI $macs $medianLatencies $BootstrapReps $BootstrapSeed

$anchorVals = @($anchorRows | ForEach-Object { [double]$_.latency_ms })
$anchorMin = ($anchorVals | Measure-Object -Minimum).Minimum
$anchorMax = ($anchorVals | Measure-Object -Maximum).Maximum
$anchorMedian = Get-Median $anchorVals
$anchorMean = ($anchorVals | Measure-Object -Average).Average
$anchorStd = Get-StdDev $anchorVals
$anchorDriftPct = if ($anchorMin -gt 0) {
    100.0 * ($anchorMax - $anchorMin) / $anchorMin
}
else {
    $null
}

$strictPass = (
    (-not [double]::IsNaN([double]$tauSpread)) -and
    ([double]$tauSpread -le $TauTolerance) -and
    ([double]$meanAgreement -ge $MinAgreement)
)

$measurementQuality = if ($strictPass) { 'stable' } else { 'noise_limited' }

Write-Host ''
Write-Host ('=' * 76)
Write-Host 'SESSION DIAGNOSTICS'
Write-Host ('=' * 76)
Write-Host ('  per-round Kendall tau (MACs vs latency): ' + (($perRoundTau | ForEach-Object { '{0:N3}' -f $_ }) -join ', '))
Write-Host ("  tau spread: {0:N3} (diagnostic gate <= {1})" -f $tauSpread,$TauTolerance)
Write-Host ("  mean inter-round rank agreement: {0:N3} (diagnostic gate >= {1})" -f $meanAgreement,$MinAgreement)
Write-Host ("  anchor drift: {0:N2}% (informational threshold {1}%)" -f $anchorDriftPct,$AnchorDriftInformationalPct)
Write-Host ('-' * 76)
Write-Host ("  aggregate Kendall tau (MACs vs median latency): {0:N3}" -f $aggregateTauMacs)
Write-Host ("  aggregate Kendall tau (blocks vs median latency): {0:N3}" -f $aggregateTauBlocks)
Write-Host ("  bootstrap 95% CI: [{0:N3}, {1:N3}] | valid={2}/{3}" -f `
    $bootstrap.low,$bootstrap.high,$bootstrap.valid_reps,$BootstrapReps)
Write-Host ("  measurement quality: $measurementQuality")
Write-Host ('=' * 76)

# --------------------------------------------------------------- provenance

$serial = (& $Adb get-serialno).Trim()
$productModel = (Invoke-AdbText 'getprop ro.product.model' -AllowFailure).Trim()
$androidRelease = (Invoke-AdbText 'getprop ro.build.version.release' -AllowFailure).Trim()
$fingerprint = (Invoke-AdbText 'getprop ro.build.fingerprint' -AllowFailure).Trim()
$benchmarkSha = ((Invoke-AdbText "sha256sum $Bench") -split '\s+')[0]

$runtimeProtocol = if ($Mode -eq 'cpu') {
    [ordered]@{
        runtime = 'TFLite benchmark_model'
        backend = 'XNNPACK CPU'
        affinity = 'taskset c0'
        allowed_cpus = '6,7'
        use_gpu = $false
        num_threads = $Threads
        warmup_runs = $Warmup
        warmup_min_secs = $WarmupMinSecs
        timed_runs = $Runs
        min_secs = $MinSecs
        batch_size = 1
    }
}
else {
    [ordered]@{
        runtime = 'TFLite benchmark_model'
        backend = 'GPU delegate'
        use_gpu = $true
        warmup_runs = $Warmup
        warmup_min_secs = $WarmupMinSecs
        timed_runs = $Runs
        min_secs = $MinSecs
        batch_size = 1
        cpu_affinity = 'not forced'
        require_full_delegation = 'anchor and LAT-FaceNAS controls: required; competitors: recorded, not required'
    }
}

$prov = [ordered]@{
    experiment = "LAT-FaceNAS $deviceName competitor validation (Stage 13)"
    schema_version = 'latfacenas-phone-competitor-validation-v1.0'
    protocol_version = $ProtocolVersion
    status = 'COMPLETE'
    measurement_scope = 'Latency only'
    measurement_quality = $measurementQuality
    strict_rank_stability_gate_passed = $strictPass
    strict_rank_stability_is_diagnostic = $true
    device = $deviceName
    serial = $serial
    product_model = $productModel
    android_release = $androidRelease
    android_fingerprint = $fingerprint
    candidate_count = $entries.Count
    gpu_preflight_excluded = @($excludedIds)
    gpu_preflight_csv = if ($Mode -eq 'gpu') { $preflightCsv } else { $null }
    recorded_rounds = $Rounds
    burn_in_rounds = $BurnInRounds
    burn_in_excluded_from_all_statistics = $true
    target_measurements = $roundRows.Count
    burn_in_target_measurements = $burninRows.Count
    anchor_measurements = $anchorRows.Count
    burn_in_anchor_measurements = $burninAnchorRows.Count
    script_sha256 = Get-Sha256Lower $PSCommandPath
    export_manifest_sha256 = Get-Sha256Lower $Manifest
    architecture_source_sha256 = if ($Architectures) { Get-Sha256Lower $Architectures } else { $null }
    benchmark_sha256 = $benchmarkSha
    runtime_protocol = $runtimeProtocol
    randomization = [ordered]@{
        base_seed = $BaseSeed
        burn_in_seed_rule = 'base_seed * 1000 - burn_in_round'
        recorded_seed_rule = 'base_seed * 1000 + recorded_round'
    }
    thermal_gate = [ordered]@{
        thermal_status = 0
        ap_max_c = $ApMaxC
        skin_max_c = $SkinMaxC
        consecutive_samples = $GateConsecutiveSamples
        sample_interval_sec = $GateSampleSec
        passive_settle_sec = $GateSettleSec
        final_recheck = $true
        max_wait_sec = $GateMaxWaitSec
        applied_before_every_target = $true
        applied_before_every_anchor = $true
    }
    anchor = [ordered]@{
        arch_id = [string]$anchor.arch_id
        file = [string]$anchor.file
        macs_m = [double]$anchor.macs_m
        sha256 = [string]$anchor.sha256
        source = if ($manifestObj.PSObject.Properties.Name -contains 'anchor_source') { $manifestObj.anchor_source } else { $Manifest }
        source_sha256 = if ($manifestObj.PSObject.Properties.Name -contains 'anchor_source_sha256') { $manifestObj.anchor_source_sha256 } else { $null }
        count = $anchorRows.Count
        min_ms = $anchorMin
        median_ms = $anchorMedian
        max_ms = $anchorMax
        mean_ms = $anchorMean
        cv_pct = if ($anchorMean -gt 0) { 100.0 * $anchorStd / $anchorMean } else { $null }
        raw_drift_pct = $anchorDriftPct
        drift_threshold_pct = $AnchorDriftInformationalPct
        drift_threshold_is_informational = $true
    }
    diagnostics = [ordered]@{
        per_round_kendall_tau_macs_latency = $perRoundTau
        tau_spread = $tauSpread
        tau_tolerance = $TauTolerance
        pairwise_round_kendall_tau = $pairwiseAgreement
        mean_inter_round_agreement = $meanAgreement
        min_inter_round_agreement = $MinAgreement
        aggregate_kendall_tau_macs_median_latency = $aggregateTauMacs
        aggregate_kendall_tau_blocks_median_latency = $aggregateTauBlocks
        aggregate_kendall_tau_macs_bootstrap95 = @($bootstrap.low,$bootstrap.high)
        aggregate_bootstrap_valid_reps = $bootstrap.valid_reps
        bootstrap_reps = $BootstrapReps
        bootstrap_seed = $BootstrapSeed
        candidate_cv_is_informational = $true
    }
    outputs = [ordered]@{
        burnin_csv = $burninCsv
        burnin_anchor_csv = $burninAnchorCsv
        rounds_csv = $roundsCsv
        anchor_csv = $anchorCsv
        final_csv = $finalCsv
        gate_csv = $gateCsv
        raw_log = $rawLog
    }
    session_start = $originalSessionStart
    current_invocation_start = $sessionStart.ToString('o')
    resumed = [bool]$Resume
    session_end = (Get-Date).ToString('o')
}

$prov | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $provJson -Encoding UTF8
Save-SessionState 'COMPLETE' $BurnInRounds $Rounds

Write-Host ''
Write-Host ('=' * 76)
Write-Host "$deviceName COMPETITOR VALIDATION COMPLETE"
Write-Host ('=' * 76)
Write-Ok "recorded target rows: $($roundRows.Count) / $($entries.Count*$Rounds)"
Write-Ok "burn-in target rows: $($burninRows.Count) / $($entries.Count*$BurnInRounds)"
Write-Ok "recorded anchor rows: $($anchorRows.Count) / $(3*$Rounds)"
Write-Info ("anchor median={0:N5} ms | raw drift={1:N2}%" -f $anchorMedian,$anchorDriftPct)
Write-Info "measurement quality: $measurementQuality"
Write-Ok "saved: $finalCsv"
Write-Ok "saved: $provJson"

if (-not $strictPass) {
    Write-Warn 'Strict rank-stability diagnostic did not pass. Evidence is complete and retained as noise_limited; do not relabel it as a strict PASS.'
}
