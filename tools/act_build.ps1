# Second, isolated host for the act study. Never modify the historical checkout or a Steam directory.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Game)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Local=Join-Path $Root '.local'
$Machine=Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $Local 'machine.json')|ConvertFrom-Json
$Patch=Join-Path $Root 'skills\sts2-duo-rl\assets\spirehost-v01150\duo.patch'
$ActualGame=(Resolve-Path -LiteralPath $Game).Path
$Pin='395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0'
$Revision='192d5c650e8156481db515c67fc5fa182e6c7a13'
$File='host\SpireHost.Obs\Vocab\Templates.cs'
$Config=Join-Path $Local 'acts-host.json'
$Folder=Join-Path $Local ('acts-host-'+[guid]::NewGuid().ToString('N').Substring(0,8))
function Assert-ActBuildExit([string]$Step) {
    if ($LASTEXITCODE) { throw "$Step failed ($LASTEXITCODE)" }
}
function Get-ActSourceHash([string]$Code) {
    $bytes=[Text.Encoding]::UTF8.GetBytes($Code.Replace("`r`n","`n"))
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
}
if ((Test-Path -LiteralPath $Config) -or (Test-Path -LiteralPath $Folder)) { throw 'Existing act host configuration or folder. Verify it first.' }
if ($Folder.StartsWith(($ActualGame+'\'),[StringComparison]::OrdinalIgnoreCase)) { throw 'Keep the training workspace outside the game.' }
if ((Get-FileHash -LiteralPath "$ActualGame\data_sts2_windows_x86_64\sts2.dll" -Algorithm SHA256).Hash -ne $Pin) { throw 'Game build must match 0.115.0.' }
if ((Get-FileHash -LiteralPath $Patch -Algorithm SHA256).Hash -ne '7dbdf7ff4dbfb4e9fe4858a5e797490212e4e63b197ad0d700195de5ae16bba9') { throw 'Duo port changed.' }
$Flags=@('-c','Release','-m:1','-nodeReuse:false','-p:UseSharedCompilation=false','--nologo','-v:q')
$env:DOTNET_PROCESSOR_COUNT='2'
$env:DOTNET_gcServer='0'
$env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
git -c core.autocrlf=false clone -q --no-hardlinks --no-checkout $Machine.checkout $Folder
Assert-ActBuildExit 'local clone'
Push-Location -LiteralPath $Folder
try {
    git -c core.autocrlf=false checkout -q --detach $Revision
    Assert-ActBuildExit 'SpireNet revision'
    git apply --check $Patch
    Assert-ActBuildExit 'port check'
    git apply $Patch
    Assert-ActBuildExit 'apply port'
    $Path=Join-Path $Folder $File
    $Old=[IO.File]::ReadAllText($Path)
    if ((Get-ActSourceHash $Old) -ne '123b149bcb6f0ee7e380ad6083cb7419ce7fb39a1776d6bb679139145a11cf03') { throw 'Unexpected template code' }
    # Whether a tooltip repeats Amount depends on the *current instance's* StackType.
    # Keep the static localization cache. Only bypass the ID-only cache for powers.
    $New=$Old.Replace('if (_byModel.TryGetValue(id, out string[]? v))',
                      'if (model is not PowerModel && _byModel.TryGetValue(id, out string[]? v))').Replace(
                      '_byModel[id] = v;', 'if (model is not PowerModel) _byModel[id] = v;')
    if ((Get-ActSourceHash $New) -ne '9abb70dd2b6ecca6ca0291f42fe04706b9a5446ba76cd85190fc162c296e13ad') { throw 'Template change was not exact' }
    [IO.File]::WriteAllText($Path,$New,[Text.UTF8Encoding]::new($false))
    & $Machine.python -B host\tools\prepare_game_dir.py $ActualGame
    Assert-ActBuildExit 'read local game'
    dotnet build host\tools\Publicizer\Publicizer.csproj @Flags
    Assert-ActBuildExit 'compile publicizer'
    dotnet host\out\bin\Publicizer\release\Publicizer.dll host\game\sts2.dll host\publicized\sts2.dll --expect-sha256 $Pin
    Assert-ActBuildExit 'compile-time references'
    dotnet build host\SpireHost\SpireHost.csproj @Flags
    Assert-ActBuildExit 'compile SpireHost'
    $Bin='host\out\bin\SpireHost\release'
    $Raw=& "$Bin\SpireHost.exe" --export-vocab host\out\vocab-export --merge host\vocab\vocab.json
    Assert-ActBuildExit 'vocabulary'
    $Export=($Raw -join [Environment]::NewLine)|ConvertFrom-Json
    if ($Export.vocab_hash_hex -ne '0xD47C2735' -or $Export.catalog_hash_hex -ne '0x19EDFBF9' -or
        $null -eq $Export.catalog_problems -or $Export.catalog_problems.Count -ne 0) { throw 'Vocab or catalog drift' }
    Copy-Item -LiteralPath 'host\out\vocab-export\vocab.json','host\out\vocab-export\catalog.json' -Destination "$Bin\vocab"
    & .\host\make-dist.ps1 -Label acts-v2 -NoBuild
    Assert-ActBuildExit 'package'
    $Candidates=@(Get-ChildItem -LiteralPath 'host\dist' -Directory)
    if ($Candidates.Count -ne 1) {throw 'Ambiguous output'}
    $Dist=$Candidates[0].FullName
    $Check=& "$Dist\SpireHost.exe" --verify-dist
    Assert-ActBuildExit 'verify'
    $Report=($Check -join [Environment]::NewLine)|ConvertFrom-Json
    if (!$Report.ok -or $Report.sts2_sha256 -ne $Pin -or $Report.driver_api_version -ne 'h5-4p' -or
        $Report.vocab_hash_hex -ne '0xD47C2735' -or $Report.catalog_hash_hex -ne '0x19EDFBF9') { throw 'Release mismatch' }
    [ordered]@{checkout=$Folder;dist=$Dist;manifest=(Get-FileHash -Algorithm SHA256 -LiteralPath "$Dist\dist.json").Hash.ToLowerInvariant()} |
        ConvertTo-Json | Set-Content -LiteralPath $Config -Encoding utf8
    Write-Output 'Ready. Independent act host configuration saved in .local.'
} finally {
    Pop-Location
}
