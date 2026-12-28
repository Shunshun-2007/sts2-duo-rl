[CmdletBinding()]
param(
  [string]$Game, [string]$Dist, [string]$Python='python',
  [switch]$UseCurrentPython, [switch]$SkipProbe
)
$ErrorActionPreference='Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Local = Join-Path $Root '.local'
$Skill = Join-Path $Root 'skills\sts2-duo-rl'
$Base = (Get-Command $Python -ErrorAction Stop).Source
if (!(Test-Path -LiteralPath $Local)) { New-Item -Path $Local -ItemType Directory | Out-Null }
function Assert-DuoSetupSuccess([string]$Name) {
  if ($LASTEXITCODE -ne 0) { throw "$Name failed ($LASTEXITCODE)" }
}
$env:PYTHONUTF8='1'
& $Base -B -c "import sys; assert sys.version_info[:2]==(3,12),sys.version"
Assert-DuoSetupSuccess 'Python 3.12'
if (!$UseCurrentPython) {
  $Python = Join-Path $Local 'venv\Scripts\python.exe'
  if (!(Test-Path -LiteralPath $Python)) {
    & $Base -m venv (Join-Path $Local 'venv')
    Assert-DuoSetupSuccess 'virtual environment'
  }
  & $Python -m pip install -r "$Root\training\sts2-duo\a0\requirements-a0.txt"
  Assert-DuoSetupSuccess 'CPU dependencies'
} else { $Python=$Base }
& $Python -B -c "import torch,numpy,psutil;print(torch.__version__,numpy.__version__)"
Assert-DuoSetupSuccess 'Python packages'
if (!$Dist) {
  if (!$Game) { throw 'Specify -Game with your local Slay the Spire 2 installation, or -Dist with a verified local host.' }
  $Game=(Resolve-Path -LiteralPath $Game).Path
  $Library=Join-Path $Game 'data_sts2_windows_x86_64\sts2.dll'
  if ((Get-FileHash -LiteralPath $Library -Algorithm SHA256).Hash -ne '395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0') {
    throw 'This experiment requires the pinned 0.115.0 rules. Your installation was left unchanged.'
  }
  $Checkout=Join-Path $Local 'spirenet'
  if (!(Test-Path -LiteralPath $Checkout)) {
    git clone --no-checkout https://github.com/YuuLuo/spirenet.git $Checkout
    Assert-DuoSetupSuccess 'clone SpireNet'
    git -C $Checkout checkout --detach 192d5c650e8156481db515c67fc5fa182e6c7a13
    Assert-DuoSetupSuccess 'pin revision'
  }
  if (!(Test-Path -LiteralPath "$Checkout\host\dist")) {
    & "$Skill\scripts\build_host.ps1" -Checkout $Checkout -Game $Game -Python $Python -Label pair
  }
  $Candidates=@(Get-ChildItem "$Checkout\host\dist" -Directory | Where-Object {Test-Path "$($_.FullName)\dist.json"})
  if ($Candidates.Count -ne 1) { throw 'Supply -Dist with the exact build directory.' }
  $Dist=$Candidates[0].FullName
}
$Dist=(Resolve-Path -LiteralPath $Dist).Path
$Checkout=(Resolve-Path -LiteralPath "$Dist\..\..\..").Path
$env:DUO_CHECKOUT=$Checkout
$env:DUO_DIST=$Dist
$env:DUO_SKILL=$Skill
& $Python -B "$Skill\scripts\selftest.py" --checkout $Checkout
Assert-DuoSetupSuccess 'skill and protocol'
& $Python -B "$Root\training\sts2-duo\route\platform_duo.py" host
Assert-DuoSetupSuccess 'host identity'
if (!$SkipProbe) {
  $Probe=Join-Path $Local ('qa-'+[guid]::NewGuid().ToString('N'))
  & $Python -B "$Root\training\sts2-duo\route\platform_duo.py" smoke --out $Probe --runs 2
  Assert-DuoSetupSuccess 'reference episodes'
}
[ordered]@{python=$Python;dist=$Dist;checkout=$Checkout} | ConvertTo-Json | Set-Content -Encoding utf8 "$Local\machine.json"
Write-Output "Ready. Local config saved only in .local\machine.json"
