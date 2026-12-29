# Standard A10 double Silent, one CPU host. Always use tools\quiet.ps1 on a shared PC.
[CmdletBinding()]
param(
    [Parameter(Mandatory,Position=0)][ValidateSet('Run')][string]$Action,
    [Parameter(Mandatory)][ValidateSet('smoke','bank')][string]$Phase,
    [ValidateRange(1,1)][int]$Workers=1,
    [int]$Count=1024,
    [string]$Parent, [string]$Out, [switch]$Fast
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Local=Join-Path $Root '.local'
$Machine=Get-Content -LiteralPath (Join-Path $Local 'machine.json') -Raw -Encoding utf8|ConvertFrom-Json
if (!$Parent) {$Parent=Join-Path $Local 'published'}
if (!$Out) {$Out=Join-Path $Local 'acts'}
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
& $Machine.python -B -u "$PSScriptRoot\act_base.py" $Phase --parent $Parent --out $Out --count $Count @Extra
if ($LASTEXITCODE) {throw "A10 acts failed ($LASTEXITCODE)"}
