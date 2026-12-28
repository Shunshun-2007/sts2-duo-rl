[CmdletBinding()]
param(
  [ValidateSet("Standard","Dread")][string]$Mode="Standard",
  [string[]]$Models=@("full-9101"),
  [string[]]$Seeds=@("000DU0LAB001","000DU0LAB002"),
  [ValidateRange(0,2147483647)][int]$Start=0,
  [string]$Game,[string]$Out,[string]$Dest,
  [switch]$Twin,[switch]$Fast,[switch]$Verify
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Local=Join-Path $Root '.local'
$Code=Join-Path $Root 'training\sts2-duo\route'
$env:PYTHONUTF8='1'
if ($Verify) {
  if (!$Dest) {throw 'Specify an existing diagnostic directory with -Dest.'}
  & python -B -S "$Code\local_review.py" --verify $Dest
  if ($LASTEXITCODE) {throw 'Diagnostic replay verification failed.'}
  return
}
if (!$Dest) {$Dest=Join-Path $Local ('review-'+$Mode+'-'+[guid]::NewGuid().ToString('N'))}
if (Test-Path -LiteralPath $Dest) {throw 'Choose a new destination or use -Verify.'}
if ($Models.Count -lt 1 -or $Models.Count -gt 2 -or ($Models | Sort-Object -Unique).Count -ne $Models.Count) {
  throw 'Select one or two distinct models.'
}
$Machine=Get-Content -LiteralPath (Join-Path $Local 'machine.json') -Encoding utf8 -Raw | ConvertFrom-Json
$Published=!$Out
if ($Published) {$Out=Join-Path $Local 'published'}
foreach ($key in $Models) {
  if ($key -ceq 'prior') {continue}
  if ($key -cnotmatch '^[a-z][a-z0-9]*-\d{4}$') {throw 'Invalid model name.'}
  if ($Published) {
    $Index=Get-Content -Encoding utf8 -LiteralPath (Join-Path $Root 'models\a10\index.json') -Raw | ConvertFrom-Json -AsHashtable
    if (!$Index.sha256.ContainsKey($key)) {throw "No published model $key. For local training runs specify -Out."}
    $EMA=Join-Path $Out "train\$key\final-ema.pt"
    if (!(Test-Path -LiteralPath $EMA)) {& "$PSScriptRoot\duo.ps1" Published -Models $key -Out $Out}
    if ((Get-FileHash -LiteralPath $EMA -Algorithm SHA256).Hash -ne $Index.sha256[$key]) {throw "Local $key differs from the published weights."}
  }
}
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:DOTNET_gcServer='0'
$env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
$env:DUO_DIST=$Machine.dist
$env:DUO_CHECKOUT=$Machine.checkout
$env:DUO_SKILL=Join-Path $Root 'skills\sts2-duo-rl'
$Extra=@()
if ($Twin) {$Extra+='--twin'}
if ($Fast) {
  $Native=Join-Path $Local 'native\duo_checks.dll'
  if (!(Test-Path -LiteralPath $Native)) {throw 'Build .\tools\duo.ps1 Native or omit -Fast.'}
  $Extra+=@('--native',$Native)
}
if ($Game) {$Extra+=@('--pck',(Join-Path $Game 'SlayTheSpire2.pck'))}
& $Machine.python -B -u "$Code\local_play.py" --out $Out --dest $Dest --models @Models --mode $Mode --seeds @Seeds --start $Start @Extra
if ($LASTEXITCODE) {throw "A10 diagnostic failed ($LASTEXITCODE). See the log in $Dest."}
