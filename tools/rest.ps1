[CmdletBinding()]
param(
 [Parameter(Position=0,Mandatory=$true)]
 [ValidateSet('QA','Register','Run','Report','Verify')][string]$Action,
 [ValidateSet('AA','AB','BA','BB')][string[]]$Cells=@('AA','AB','BA','BB'),
 [string]$Parent,[string]$Out,[string]$Result,
 [ValidateRange(1,8)][int]$Workers=1,
 [ValidateSet(32,64,96,128,160,192)][int]$Until=192,
 [switch]$Fast
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Code=Join-Path $Root 'training\sts2-duo\route'
$Local=Join-Path $Root '.local'
$env:PYTHONUTF8='1'
if ($Action -eq 'Verify') {
  if (!$Result) {throw 'Set -Result to a numerical report directory.'}
  & python -B -S "$Code\rest_compare.py" --verify $Result
  if ($LASTEXITCODE) {throw 'Rest crossover verification failed.'}
  return
}
$Machine=Get-Content -LiteralPath (Join-Path $Local 'machine.json') -Encoding utf8 -Raw | ConvertFrom-Json
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:DOTNET_gcServer='0'
$env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
$env:DUO_DIST=$Machine.dist
$env:DUO_CHECKOUT=$Machine.checkout
$env:DUO_SKILL=Join-Path $Root 'skills\sts2-duo-rl'
if (!$Parent) {$Parent=Join-Path $Local 'published'}
if (!$Out) {$Out=Join-Path $Local 'rest'}
foreach ($key in @('full-9101','full-9102')) {
  if (!(Test-Path -LiteralPath (Join-Path $Parent "train\$key\final.json"))) {
    throw "First run .\tools\duo.ps1 Published -Models $key -Out .local\published"
  }
}
if ($Action -eq 'QA') {$Out=Join-Path $Out ('qa-'+[guid]::NewGuid().ToString('N'))}
if ($Action -eq 'Report' -and !$Result) {throw 'Specify a new -Result directory.'}
$Extra=@()
if ($Result) {$Extra+=@('--result',$Result)}
if ($Fast) {
  $Native=Join-Path $Local 'native\duo_checks.dll'
  if (!(Test-Path -LiteralPath $Native)) {throw 'Build .\tools\duo.ps1 Native or omit -Fast.'}
  $Extra+=@('--native',$Native)
}
& $Machine.python -B -u "$Code\rest_probe.py" $Action.ToLowerInvariant() --parent $Parent --out $Out --workers $Workers --until $Until --cells @Cells @Extra
if ($LASTEXITCODE) {throw "Rest crossover $Action failed ($LASTEXITCODE)"}
