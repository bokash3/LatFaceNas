param(
    [string]$Checkpoint = '',
    [switch]$PreflightOnly,
    [switch]$Resume
)

. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot

$protocolPath = Join-Path $root 'measurement\final_validation_protocol.json'
Require-File $protocolPath
$protocol = Get-Content -LiteralPath $protocolPath -Raw -Encoding UTF8 | ConvertFrom-Json

Write-StageHeader 'Stage 11a - Real-hardware validation: PC-CPU candidates'

$ckpt = Resolve-Checkpoint $root $Checkpoint
Assert-RealCheckpoint $ckpt

$script = Join-Path $root 'measurement\pc\benchmark_pc.py'
$front = Join-Path $root 'results\stage03\pc_cpu.json'
$anchorPool = Join-Path $root 'frozen\diverse_archs.json'
$out = Join-Path $root 'results\stage05\pc_cpu'

Require-File $script
Require-File $front
Require-File $anchorPool
Require-Directory $out

$frontObj = Get-Content -LiteralPath $front -Raw -Encoding UTF8 | ConvertFrom-Json
$count = @($frontObj.pareto).Count
if ($count -lt 1) { throw 'PC-CPU Stage-09 front is empty.' }

$c = $protocol.common
$p = $protocol.pc

$args = @(
    $script,
    '--supernet', $ckpt,
    '--archs', $front,
    '--device', 'cpu',
    '--out-dir', $out,
    '--rounds', "$($c.recorded_rounds)",
    '--burn-in-rounds', "$($c.burn_in_rounds)",
    '--seed', "$($c.base_seed)",
    '--target-ms', "$($p.target_ms)",
    '--cool-s', "$($p.cool_s)",
    '--min-iters', "$($p.min_iters)",
    '--max-iters', "$($p.max_iters)",
    '--warmup-frac', "$($p.warmup_frac)",
    '--min-warmup', "$($p.min_warmup)",
    '--threads', "$($p.cpu_threads)",
    '--anchor-archs', $anchorPool,
    '--anchor-id-prefix', "$($c.anchor_arch_id_prefix)",
    '--tau-tol', "$($c.tau_tolerance)",
    '--min-agreement', "$($c.min_inter_round_agreement)",
    '--max-anchor-drift', "$($c.anchor_drift_informational_pct)",
    '--bootstrap-reps', "$($c.bootstrap_reps)",
    '--bootstrap-seed', "$($c.bootstrap_seed)",
    '--expect-n', "$count",
    '--no-e2e'
)

if ($PreflightOnly) { $args += '--dry-run' }
if ($Resume) { $args += '--resume' }

Write-Host "[PROTOCOL] $($protocol.protocol_version)"
Write-Host "[TARGET] PC-CPU | candidates=$count | rounds=$($c.recorded_rounds) + burn-in=$($c.burn_in_rounds)"
Invoke-Python $args
