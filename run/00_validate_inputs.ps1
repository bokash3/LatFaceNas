param(
    [string]$Checkpoint = '',
    [string]$Architectures = ''
)
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
$Checkpoint = Resolve-Checkpoint $root $Checkpoint
if (-not $Architectures) { $Architectures = Join-Path $root 'frozen\diverse_archs.json' }
Write-StageHeader 'Stage 00 - Validate frozen inputs'
Assert-RealCheckpoint $Checkpoint
Require-File $Architectures 'frozen architecture pool'
Require-File (Join-Path $root 'latfacenas\search_space.py') 'search-space code'
Require-File (Join-Path $root 'latfacenas\macs.py') 'MACs code'

$script = @'
import json, hashlib, sys
from pathlib import Path
p=Path(sys.argv[1])
obj=json.loads(p.read_text(encoding='utf-8'))
items=obj.get('pareto', obj) if isinstance(obj,dict) else obj
if not isinstance(items,list): raise SystemExit('Architecture JSON must contain a list or a pareto list')
if len(items)!=42: raise SystemExit(f'Expected 42 frozen architectures, found {len(items)}')
for i,x in enumerate(items):
    a=x.get('arch',x) if isinstance(x,dict) else x
    for k in ('depths','t','k'):
        if k not in a: raise SystemExit(f'Architecture {i} missing key {k}')
raw=p.read_bytes()
print(f'[OK] frozen architectures: {len(items)}')
print(f'[OK] diverse_archs SHA256: {hashlib.sha256(raw).hexdigest()}')
'@
$temp = Join-Path $env:TEMP 'latfacenas_validate_inputs.py'
Set-Content -LiteralPath $temp -Value $script -Encoding UTF8
Invoke-Python @($temp, $Architectures)
$sha=(Get-FileHash -Algorithm SHA256 -LiteralPath $Checkpoint).Hash.ToLower()
Write-Host "[OK] checkpoint: $Checkpoint"
Write-Host "[OK] checkpoint SHA256: $sha"
