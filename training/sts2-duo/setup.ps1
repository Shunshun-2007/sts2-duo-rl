# Optional isolated setup. Does not change a system Python or the game.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Destination,
    [ValidateSet('cpu','cuda')][string]$Device='cpu'
)
$ErrorActionPreference='Stop'
if (Test-Path -LiteralPath $Destination) { throw "Choose a new path, no environment will be replaced." }
& $Python -c "import sys,platform; assert (sys.platform, sys.version_info[:2],platform.machine().lower())==('win32',(3,12),'amd64'), 'Use Windows x64 Python 3.12'"
if ($LASTEXITCODE -ne 0) { throw "Python runtime check failed" }
$OriginalTemp=$env:TEMP
$OriginalTmp=$env:TMP
$OriginalUserSite=$env:PYTHONNOUSERSITE
$Directory = New-Item -ItemType Directory -Path $Destination
try {
    $env:PYTHONNOUSERSITE='1'
    $env:TEMP = (New-Item -ItemType Directory -Path (Join-Path $Directory.FullName 'tmp')).FullName
    $env:TMP=$env:TEMP
    & $Python -m venv (Join-Path $Directory.FullName 'venv')
    if ($LASTEXITCODE -ne 0) { throw "Could not create isolated Python" }
    $RunPython = Join-Path $Directory.FullName 'venv\Scripts\python.exe'
    $Wheel = if ($Device -eq "cuda") {
        'https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp312-cp312-win_amd64.whl#sha256=473d76257636c66b22cbfac6f616d6b522ef3d3473c13decb1afda22a7b059eb'
    } else {
        'https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp312-cp312-win_amd64.whl#sha256=a6b720410350765d3d77c01a5ce098a6c45af446284e45e87a98b8a16e7d564d'
    }
    $Lock = Join-Path $Directory.FullName 'requirements.lock'
    Get-Content -LiteralPath "$PSScriptRoot\requirements.txt" | ForEach-Object {
        if ($_ -match '^torch==') { "torch @ $Wheel" } else { $_ }
    } | Set-Content -Encoding Ascii -LiteralPath $Lock
    & $RunPython -m pip --disable-pip-version-check install --retries 3 --timeout 120 --no-cache-dir -r $Lock
    if ($LASTEXITCODE -ne 0) {
        $Alternative=$Wheel.Replace("download.pytorch.org","download-r2.pytorch.org")
        (Get-Content -LiteralPath $Lock -Raw).Replace($Wheel,$Alternative) | Set-Content -Encoding Ascii -LiteralPath $Lock
        & $RunPython -m pip --disable-pip-version-check install --retries 2 --timeout 120 --no-cache-dir -r $Lock
        if ($LASTEXITCODE -ne 0) { throw "Install failed, inspect the pip output" }
    }
    & $RunPython -m pip --disable-pip-version-check check
    if ($LASTEXITCODE -ne 0) { throw "Dependency check failed" }
    Write-Output "Pass -Python $RunPython to run.ps1"
} finally {
    $env:TEMP=$OriginalTemp
    $env:TMP=$OriginalTmp
    $env:PYTHONNOUSERSITE=$OriginalUserSite
}
