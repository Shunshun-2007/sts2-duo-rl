param([Parameter(Mandatory=$true)][string]$Out, [string]$Compiler)
$ErrorActionPreference = "Stop"
if (!$Compiler) {
  $vs = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
  $root = & $vs -latest -products * -prerelease -property installationPath
  if (!$root) {throw 'Specify -Compiler with the path of cl.exe'}
  $Compiler = (Get-ChildItem -Path "$root\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe" | Sort-Object FullName | Select-Object -Last 1).FullName
}
if (!(Test-Path -LiteralPath $Compiler)) { throw 'Pass -Compiler with a local x64 cl.exe path' }
$null = New-Item -ItemType Directory -Path $Out -Force
Push-Location -LiteralPath $Out
try {
  & $Compiler /nologo /O2 /LD /GS- /TC "$PSScriptRoot\fnv.c" /Feduo_checks.dll /link /noentry /nodefaultlib /Brepro
  if ($LASTEXITCODE -ne 0) { throw 'fnv.c compilation failed' }
  Get-FileHash -LiteralPath .\duo_checks.dll
} finally {
  Pop-Location
}
