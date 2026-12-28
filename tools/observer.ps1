[CmdletBinding()]
param(
  [Parameter(Mandatory=$true,Position=0)]
  [ValidateSet('Build','Code','Arm','Disarm','Logs','Compare','Check')][string]$Action,
  [string]$Game, [string]$Code, [switch]$PrivatePairConsent,
  [string]$HostTrace, [string]$ClientTrace, [string]$Report, [string]$Python='python'
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Base=Join-Path $Root 'observer'
$Place=Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Sts2DuoRL\observer'
$Permit=Join-Path $Place 'allow.json'
$env:PYTHONUTF8='1'
switch ($Action) {
  'Code' { [guid]::NewGuid().ToString('N') }
  'Build' {
    if (!$Game) {throw 'Enter the local game root with -Game.'}
    $Lib=Join-Path (Resolve-Path -LiteralPath $Game).Path 'data_sts2_windows_x86_64'
    $Hash=(Get-FileHash -Algorithm SHA256 -LiteralPath "$Lib\sts2.dll").Hash
    if ($Hash -ne '395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0') {throw 'Pinned 0.115.0 required.'}
    $Dest=Join-Path $Root '.local\observer-build'
    $Deploy=Join-Path $Root '.local\mod\DuoObserver'
    & dotnet build "$Base\DuoObserver.csproj" -c Release --artifacts-path $Dest "-p:DuoLib=$Lib" -m:1 -nodeReuse:false -p:UseSharedCompilation=false --nologo -v:q
    if ($LASTEXITCODE -ne 0) {throw 'Observer could not be built.'}
    $Files=@(Get-ChildItem "$Dest\bin\DuoObserver\release" -File -Filter 'DuoObserver.dll')
    if ($Files.Count -ne 1) {throw 'Expected one local observer DLL.'}
    $null=New-Item -ItemType Directory -Force -Path $Deploy
    Copy-Item -LiteralPath $Files[0].FullName,"$Base\DuoObserver.json" -Destination $Deploy
    if (@(Get-ChildItem -LiteralPath $Deploy).Count -ne 2) {throw 'Unexpected files in local staging.'}
    Get-FileHash -Algorithm SHA256 -LiteralPath "$Deploy\DuoObserver.dll","$Deploy\DuoObserver.json"
    Write-Output "Local stage only, no game installation changes. $Deploy"
  }
  'Arm' {
    if (!$PrivatePairConsent -or $Code -cnotmatch '\A[0-9a-f]{32}\z') {
      throw 'Both participants must opt in using the same Code for a private test room.'
    }
    if ((Test-Path "$Place\$Code-Host.jsonl") -or (Test-Path "$Place\$Code-Client.jsonl")) {
      throw 'Use a fresh code for each session.'
    }
    $null=New-Item -ItemType Directory -Force -Path $Place
    $Until=[DateTimeOffset]::UtcNow.AddHours(3).ToUnixTimeSeconds()
    [ordered]@{Code=$Code;Until=$Until;PrivatePair=$true}|ConvertTo-Json|Set-Content -LiteralPath $Permit -Encoding utf8
    Write-Output "One private room, three hours. Local observer only. $Place"
  }
  'Disarm' {
    if (Test-Path -LiteralPath $Permit) {Remove-Item -LiteralPath $Permit}
    Write-Output 'Off. No log files were removed.'
  }
  'Logs' { if (Test-Path $Place) {Get-ChildItem -LiteralPath $Place -Filter '*.jsonl'} }
  'Check' {
    & $Python -B -S "$Base\test_observer.py"
    if ($LASTEXITCODE -ne 0) {throw 'Observer contract failed.'}
  }
  'Compare' {
    if (!$HostTrace -or !$ClientTrace -or !$Report) {throw 'Specify -HostTrace, -ClientTrace and -Report.'}
    & $Python -B -S "$Base\compare.py" --host $HostTrace --client $ClientTrace --out $Report
    if ($LASTEXITCODE -ne 0) {throw 'Incomplete or divergent public checkpoints, inspect the report.'}
  }
}
