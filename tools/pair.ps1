[CmdletBinding()]
param(
  [Parameter(Position=0,Mandatory=$true)]
  [ValidateSet('Evaluate','Merge','Train','Pool')][string]$Action,
  [Parameter(Mandatory=$true)][ValidateSet('A','B')][string]$PC,
  [ValidatePattern('^(prior|[a-z0-9]+-910[1-8])$')][string]$Model='full-9101',
  [ValidateSet('Standard','Dread')][string]$Mode='Standard',
  [string]$Out, [string]$Peer, [switch]$Fast,
  [ValidateRange(1,8)][int]$Workers=1
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Duo=Join-Path $PSScriptRoot 'duo.ps1'
if (!$Out) {$Out=Join-Path $Root '.local\pair'}
$Out=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$Delivery=Join-Path $Out 'send'
$Part=if ($PC -eq 'A') {0} else {1}
$Rep=9104+$Part
$Other=9105-$Part
$Panel=Join-Path $Out "eval\dev\$Mode"
$Stem="$Model-$Mode-dev"
$Mine="$Stem-0$Part-of-02.json"
$Theirs="$Stem-0$(1-$Part)-of-02.json"
$Rollout=@{Out=$Out;Workers=$Workers;Fast=$Fast.IsPresent}
function Copy-DuoPublicScore([string]$Source,[string]$Name) {
    if (!(Test-Path -LiteralPath $Delivery)) {New-Item -Path $Delivery -ItemType Directory | Out-Null}
    $Target=Join-Path $Delivery $Name
    $Original=(Get-FileHash -LiteralPath $Source).Hash
    if (!(Test-Path -LiteralPath $Target)) { Copy-Item -LiteralPath $Source -Destination $Target -ErrorAction Stop }
    if ((Get-FileHash -LiteralPath $Target).Hash -ne $Original) {throw "Existing output differs. Use a new -Out folder."}
    Write-Output "SHARE $Target"
    Write-Output "SHA256 $Original"
}
function New-DuoPairResult([string]$Stem) {
    $Stamp=(Get-Date -Format 'yyyyMMdd-HHmmss-fff')
    return Join-Path $Out ("compared\"+$Stem+"-"+$Stamp+".json")
}
if ($Action -in @('Train','Pool') -and ($Mode -ne 'Standard' -or $PSBoundParameters.ContainsKey('Model'))) {
   throw 'Train and Pool cover the Standard act1/full curriculum on 9104 and 9105. Omit -Mode and -Model.'
}
if ($Action -in @('Merge','Pool')) {
   if (!$Peer -or !(Test-Path -LiteralPath $Peer -PathType Container)) {throw 'Use -Peer with the folder containing the files from the other PC.'}
}
switch ($Action) {
 'Evaluate' {
    if ($Model -ne 'prior') {
      $Index=Get-Content -LiteralPath "$Root\models\a10\index.json" -Encoding utf8 -Raw|ConvertFrom-Json -AsHashtable
      if (!$Index.sha256.Contains($Model)) {throw 'Choose prior or an entry from models/a10/index.json.'}
      & $Duo Published -Models $Model -Out $Out
    }
    & $Duo Dev -Models $Model -Mode $Mode -Part $Part -Parts 2 @Rollout
    Copy-DuoPublicScore (Join-Path $Panel "$Model\$Mine") $Mine
 }
 'Merge' {
    $inputs=@((Join-Path $Delivery $Mine),(Join-Path $Peer $Theirs))
    $Result=New-DuoPairResult $Stem
    & $Duo Merge -Inputs $inputs -Result $Result
    Write-Output "MERGED $Result"
    $Known=Join-Path $Root "docs\results-a10\scores\dev-$Mode\$Model.json"
    if (Test-Path -LiteralPath $Known -PathType Leaf) {
        $Receipt=New-DuoPairResult "$Stem-reproduced"
        & $Duo Reproduce -Inputs $Known,$Result -Result $Receipt
        Write-Output "CHECK $Receipt"
    }
 }
 'Train' {
    $Names=@("act1-$Rep","full-$Rep")
    & $Duo Train -Arms act1,full -Reps $Rep @Rollout
    & $Duo Audit -Models $Names -Out $Out
    & $Duo Dev -Models $Names -Mode Standard @Rollout
    foreach ($m in $Names) {
      Copy-DuoPublicScore (Join-Path $Panel "$m\scores.json") "$m.json"
    }
 }
 'Pool' {
    $Base=@((Join-Path $Delivery "act1-$Rep.json"),(Join-Path $Peer "act1-$Other.json"))
    $Trained=@((Join-Path $Delivery "full-$Rep.json"),(Join-Path $Peer "full-$Other.json"))
    $Result=New-DuoPairResult 'compare-9104-9105'
    & $Duo Replicas -BaseScores $Base -TreatmentScores $Trained -Result $Result
    Write-Output "COMPARISON $Result"
 }
}
