# Recreate the selected, already scored pairs with a single offline host. Requires PowerShell 7.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Game,
    [int[]]$CpuIndex,
    [switch]$Fast,
    [switch]$FloorSummaries
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Game=(Resolve-Path -LiteralPath $Game).Path
$Package=Join-Path $Game 'SlayTheSpire2.pck'
if (!(Test-Path -LiteralPath $Package -PathType Leaf)) {throw 'Missing local SlayTheSpire2.pck.'}
$Machine=Get-Content -LiteralPath (Join-Path $Root '.local/machine.json') -Raw -Encoding utf8 | ConvertFrom-Json
$Source=Join-Path $PSScriptRoot 'act_cases.py'
$Out=Join-Path $Root '.local/acts-v2'
$CasesFile=Join-Path $Root 'docs/results-acts/cases.json'
& $Machine.python -B -S $Source
if ($LASTEXITCODE) {throw 'Check the published score files and selected pairs.'}
$Items=Get-Content -LiteralPath $CasesFile -Raw -Encoding utf8 | ConvertFrom-Json
$PolicyLimit=@{}
if ($CpuIndex.Count) { $PolicyLimit.CpuIndex=$CpuIndex }
foreach ($Item in $Items) {
    $Run=@{Phase='review';Game=$Game;Split='test';Index=[int]$Item.index;Models=@($Item.a,$Item.b);Fast=$Fast.IsPresent}
    & (Join-Path $PSScriptRoot 'quiet.ps1') acts Run -Options $Run @PolicyLimit
    if ($LASTEXITCODE) {throw "Could not verify the replay for $($Item.index)."}
}
$Optional=@()
if ($FloorSummaries) {$Optional+=@('--pck',$Package)}
& $Machine.python -B -S $Source --local $Out @Optional
if ($LASTEXITCODE) {throw 'Failed to build local review page.'}
Write-Output (Join-Path $Out 'stories/selected.html')
