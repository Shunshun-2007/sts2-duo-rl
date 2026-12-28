# One offline host. Each of the two policy processes receives its own observation.
[CmdletBinding()]
param(
    [Parameter(Mandatory,Position=0)][ValidateSet('Run')][string]$Action,
    [ValidateSet('team-9701','convert-9701','across-9801','within-9801','within-9803')][string]$Model='convert-9701',
    [ValidateRange(1,96)][int]$Runs=4,
    [ValidateRange(1,1)][int]$Workers=1,
    [string]$Parent, [string]$Out, [switch]$Fast
)
$ErrorActionPreference='Stop'
if ($Model -eq 'within-9803' -and $Runs -ne 1) {throw 'The one historical case requires -Runs 1.'}
$Root=Split-Path -Parent $PSScriptRoot
$Local=Join-Path $Root '.local'
$Config=Join-Path $Local 'machine.json'
if (!(Test-Path -LiteralPath $Config)) {throw 'Run tools\setup.ps1 first.'}
$Machine=Get-Content -LiteralPath $Config -Raw -Encoding utf8|ConvertFrom-Json
if (!$Parent) {$Parent=Join-Path $Local 'published'}
if (!$Out) {$Out=Join-Path $Local 'adjusted'}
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
    $Extra=@('--native',$Native)
}
& $Machine.python -B -u "$PSScriptRoot\twin_extras.py" run --parent $Parent --model $Model --runs $Runs --out $Out @Extra
if ($LASTEXITCODE) {throw "Two-seat comparison failed ($LASTEXITCODE)"}
