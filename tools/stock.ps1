[CmdletBinding()]
param(
  [Parameter(Mandatory=$true,Position=0)]
  [ValidateSet('QA','Register','Train','Dev','Lock','Test','Audit','Report','Export','Accept','Published','Verify','Summary')]
  [string]$Action,
  [ValidateSet('team','convert')][string[]]$Arms=@('team','convert'),
  [int[]]$Reps=@(9701),
  [string[]]$Models, [string]$Parent, [string]$Out,
  [ValidateRange(1,8)][int]$Workers=1,
  [ValidateSet(4,8,12,16)][int]$Until=16,
  [ValidateSet('dev','test')][string]$Split='test',
  [string]$Result, [string]$Sha256, [switch]$Fast, [string]$Source
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Local=Join-Path $Root '.local'
$Code=Join-Path $Root 'training\sts2-duo\route'
if ($Action -in @('Verify','Summary')) {
  $env:PYTHONUTF8='1'
  if (!$Result) {throw 'Provide a portable report directory with -Result.'}
  $Opts=@()
  if ($Action -eq 'Summary') {
    if (!$Source) {throw 'Provide a local report with -Source.'}
    $Opts=@('--source',$Source,'--split',$Split)
  }
  & python -B -S "$Code\stock_portable.py" --folder $Result @Opts
  if ($LASTEXITCODE) {throw 'Stock score verification failed.'}
  return
}
$Config=Join-Path $Local 'machine.json'
if (!(Test-Path -LiteralPath $Config)) {throw 'Run tools\setup.ps1 on this machine first.'}
$Machine=Get-Content -LiteralPath $Config -Encoding utf8 -Raw | ConvertFrom-Json
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:DOTNET_gcServer='0'
$env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
$env:DUO_DIST=$Machine.dist
$env:DUO_CHECKOUT=$Machine.checkout
$env:DUO_SKILL=Join-Path $Root 'skills\sts2-duo-rl'
if (!$Parent) { $Parent=Join-Path $Local 'released' }
if (!$Out) { $Out=Join-Path $Local 'stock' }
if (!(Test-Path -LiteralPath (Join-Path $Parent 'train\full-9101\final.json'))) {
 throw 'First run .\tools\duo.ps1 Published -Models full-9101 -Out .local\released'
}
if ($Action -eq 'Published') {
  $Options=@()
  if ($Models) {$Options+=@('--models')+$Models}
  & $Machine.python -B -u "$PSScriptRoot\stock_bundle.py" --accept $Out --parent $Parent @Options
  if ($LASTEXITCODE) {throw 'Stock import failed.'}
  return
}
if ($Action -eq 'QA') {$Out=Join-Path $Out ('qa-'+[guid]::NewGuid().ToString('N'))}
$Extra=@()
if ($Models) {$Extra+=@('--models')+$Models}
if ($Result) {$Extra+=@('--result',$Result)}
if ($Sha256) {$Extra+=@('--sha256',$Sha256)}
if ($Fast) {
  $Native=Join-Path $Local 'native\duo_checks.dll'
  if (!(Test-Path -LiteralPath $Native)) {throw 'Build .\tools\duo.ps1 Native or omit -Fast.'}
  $Extra+=@('--native',$Native)
}
& $Machine.python -B -u "$Code\stock_cli.py" $Action.ToLowerInvariant() --parent $Parent --out $Out --workers $Workers --arms @Arms --reps @Reps --until $Until --split $Split @Extra
if ($LASTEXITCODE -ne 0) {throw "Stock $Action failed ($LASTEXITCODE)"}
