[CmdletBinding()]
param(
 [Parameter(Mandatory,Position=0)]
 [ValidateSet('QA','Register','Train','Dev','Lock','Test','Report','Verify','Reproduce')]
 [string]$Action,
 [ValidateSet('across','within')][string[]]$Arms=@('across','within'),
 [ValidateSet(9801,9802,9803)][int[]]$Reps=@(9801),
 [string[]]$Models,[string]$Parent,[string]$Out,[string]$Result,
 [ValidateRange(1,8)][int]$Workers=1,
 [ValidateSet(4,8,12,16)][int]$Until=16,
 [ValidateSet('dev','test')][string]$Split='test',[switch]$Fast
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Local=Join-Path $Root '.local'
$Code=Join-Path $Root 'training\sts2-duo\route'
$env:PYTHONUTF8='1'
if ($Action -eq 'Verify') {
  if (!$Result) {throw 'Pass a folder with the exported README and evidence.'}
  & python -B -S "$Code\pick_report.py" --verify $Result
  if ($LASTEXITCODE) {throw 'Paired card scores failed verification.'}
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
if (!$Out) {$Out=Join-Path $Local 'picks'}
if (!(Test-Path -LiteralPath (Join-Path $Parent 'train\full-9101\final.json'))) {
  throw 'First run .\tools\duo.ps1 Published -Models full-9101 -Out .local\published'
}
if ($Action -in @('QA','Reproduce')) {$Out=Join-Path $Out ($Action+'-'+[guid]::NewGuid().ToString('N'))}
if ($Action -in @('Report','Reproduce') -and !$Result) {throw 'Provide a report directory with -Result.'}
$Extra=@()
if ($Models) {$Extra+=@('--models')+$Models}
if ($Result) {$Extra+=@('--result',$Result)}
if ($Fast) {
  $Native=Join-Path $Local 'native\duo_checks.dll'
  if (!(Test-Path -LiteralPath $Native)) {throw 'Build .\tools\duo.ps1 Native or omit -Fast.'}
  $Extra+=@('--native',$Native)
}
& $Machine.python -B -u "$Code\pick_study.py" $Action.ToLowerInvariant() --parent $Parent --out $Out --workers $Workers --arms @Arms --reps @Reps --until $Until --split $Split @Extra
if ($LASTEXITCODE) {throw "Card study $Action failed ($LASTEXITCODE)"}
