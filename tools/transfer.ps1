# Compare the same frozen policies on new paired Standard / Dread seeds, one host at a time.
[CmdletBinding()]
param(
    [Parameter(Mandatory,Position=0)][ValidateSet('Run')][string]$Action,
    [ValidateSet('full-9101','team-9701','team-9702','team-9703','convert-9701','convert-9702','convert-9703')]
    [string[]]$Models,
    [ValidateRange(1,1)][int]$Workers=1,
    [string]$Parent, [string]$Out, [switch]$Fast
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Local=Join-Path $Root '.local'
$Config=Join-Path $Local 'machine.json'
if (!(Test-Path -LiteralPath $Config)) {throw 'Run tools\setup.ps1 first.'}
$Machine=Get-Content -LiteralPath $Config -Raw -Encoding utf8|ConvertFrom-Json
if (!$Parent) {$Parent=Join-Path $Local 'published'}
if (!$Out) {$Out=Join-Path $Local 'transfer'}
if (!(Test-Path -LiteralPath (Join-Path $Parent 'train\full-9101\final.json'))) {
    throw 'First run .\tools\duo.ps1 Published -Models full-9101 -Out .local\published'
}
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:DOTNET_gcServer='0'
$env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
$env:DUO_DIST=$Machine.dist
$env:DUO_CHECKOUT=$Machine.checkout
$env:DUO_SKILL=Join-Path $Root 'skills\sts2-duo-rl'
$Extra=@()
if ($Fast) {
    $Native=Join-Path $Local 'native\duo_checks.dll'
    if (!(Test-Path -LiteralPath $Native)) {throw 'Build with .\tools\duo.ps1 Native or omit -Fast.'}
    $Extra+=@('--native',$Native)
}
if ($Models) { $Extra+='--models'; $Extra+=$Models }
& $Machine.python -B -u "$PSScriptRoot\mode_probe.py" run --parent $Parent --out $Out @Extra
if ($LASTEXITCODE) {throw "Mode transfer failed ($LASTEXITCODE)"}
