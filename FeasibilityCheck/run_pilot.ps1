# End-to-end pilot. Usage examples:
#   .\run_pilot.ps1                                   # 10 objects, K=16, default + lowcfg
#   .\run_pilot.ps1 -K 8 -Conditions default          # smaller run
#   .\run_pilot.ps1 -Config configs\objects_100.json  # more objects (add entries to a new config)
param(
    [int]$K = 16,
    [string[]]$Conditions = @('default', 'lowcfg'),
    [string]$Config = 'configs\objects.json',
    [string]$Python = 'D:\Project\anaconda3\envs\torch\python.exe'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'

& $Python scripts\01_download_gso.py --config $Config
& $Python scripts\02_render_gt.py --config $Config
foreach ($c in $Conditions) {
    & $Python scripts\03_generate.py --condition $c --K $K --config $Config
    & $Python scripts\04_evaluate.py --condition $c --K $K --config $Config
}
& $Python scripts\05_summarize.py --conditions $Conditions
foreach ($c in $Conditions) { & $Python scripts\06_contact_sheets.py --condition $c }
