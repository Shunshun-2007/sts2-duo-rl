# Build in a new, disposable checkout only. No writes to the Steam installation.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Checkout,
    [Parameter(Mandatory=$true)][string]$Game,
    [string]$Python = "python",
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Label = "duo-qa"
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath $Checkout).Path
$install = (Resolve-Path -LiteralPath $Game).Path
$asset = (Resolve-Path -LiteralPath "$PSScriptRoot\..\assets\spirehost-v01150\duo.patch").Path
$pin = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
$expectedCommit = "192d5c650e8156481db515c67fc5fa182e6c7a13"
$expectedPatch = "7dbdf7ff4dbfb4e9fe4858a5e797490212e4e63b197ad0d700195de5ae16bba9"
function Assert-DuoExit([string]$Phase) {
    if ($LASTEXITCODE -ne 0) { throw "$Phase failed, exit $LASTEXITCODE" }
}
if ($root -eq $install -or $root.StartsWith(($install + '\'),[StringComparison]::OrdinalIgnoreCase)) {
    throw "Keep the dedicated checkout outside the game directory"
}
if ((Get-FileHash -LiteralPath $asset -Algorithm SHA256).Hash -ne $expectedPatch) { throw "Wrong patch or line endings" }
$source = @(Get-ChildItem -LiteralPath $install -Directory -Filter 'data_sts2_*' |
    ForEach-Object { Join-Path $_.FullName 'sts2.dll' } | Where-Object {Test-Path -LiteralPath $_})
if ($source.Count -ne 1 -or (Get-FileHash -LiteralPath $source[0] -Algorithm SHA256).Hash -ne $pin) {
    throw "Expected a single v0.115.0 assembly. Stop and re-audit any other build."
}
$flags = @('-c','Release','-m:1','-nodeReuse:false','-p:UseSharedCompilation=false','--nologo','-v:q')
Push-Location -LiteralPath $root
try {
    $version = git rev-parse HEAD
    Assert-DuoExit "git revision"
    if ($version -ne $expectedCommit) { throw "Wrong SpireNet commit" }
    $changes = git status --porcelain
    Assert-DuoExit "git status"
    if ($changes) { throw "Use a clean dedicated checkout" }
    foreach ($unused in @("host\out", "host\game", "host\publicized", "host\dist")) {
        if (Test-Path -LiteralPath $unused) { throw "Use a new checkout. $unused exists." }
    }
    git apply --check $asset
    Assert-DuoExit "patch check"
    git apply $asset
    Assert-DuoExit "patch"
    & $Python -B host\tools\prepare_game_dir.py $install
    Assert-DuoExit "prepare pinned local assemblies"
    dotnet build host\tools\Publicizer\Publicizer.csproj @flags
    Assert-DuoExit "build Publicizer"
    dotnet host\out\bin\Publicizer\release\Publicizer.dll host\game\sts2.dll host\publicized\sts2.dll --expect-sha256 $pin
    Assert-DuoExit "compile-time reference"
    dotnet build host\SpireHost\SpireHost.csproj @flags
    Assert-DuoExit "build SpireHost"
    $release = "host\out\bin\SpireHost\release"
    $raw = & "$release\SpireHost.exe" --export-vocab host\out\vocab-export --merge host\vocab\vocab.json
    Assert-DuoExit "vocabulary generation"
    $export = ($raw -join [Environment]::NewLine) | ConvertFrom-Json
    if ($export.vocab_hash_hex -ne '0xD47C2735' -or $export.catalog_hash_hex -ne '0x19EDFBF9' -or
        $null -eq $export.catalog_problems -or $export.catalog_problems.Count -ne 0) { throw "Vocabulary or catalog drift" }
    Copy-Item -LiteralPath 'host\out\vocab-export\vocab.json','host\out\vocab-export\catalog.json' -Destination "$release\vocab"
    & .\host\make-dist.ps1 -Label $Label -NoBuild
    Assert-DuoExit "local dist"
    $new = @(Get-ChildItem -LiteralPath 'host\dist' -Directory)
    if ($new.Count -ne 1) { throw "Expected one new immutable dist" }
    $folder = $new[0].FullName
    $check = & "$folder\SpireHost.exe" --verify-dist
    Assert-DuoExit "verify immutable dist"
    $status = ($check -join [Environment]::NewLine) | ConvertFrom-Json
    if (-not $status.ok -or $status.driver_api_version -ne 'h5-4p' -or $status.sts2_sha256 -ne $pin -or
        $status.vocab_hash_hex -ne '0xD47C2735' -or $status.catalog_hash_hex -ne '0x19EDFBF9') { throw "Dist mismatch" }
    Write-Output "DUO_DIST=$folder"
} finally {
    Pop-Location
}
