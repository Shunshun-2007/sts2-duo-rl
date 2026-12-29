# The child here only reads its own resource limits. No model or game is loaded.
[CmdletBinding()]
param([string]$Python='python')
$ErrorActionPreference='Stop'
$Live=Join-Path $PSScriptRoot 'quiet.ps1'
$Session=[Diagnostics.Process]::GetCurrentProcess()
$Priority=$Session.PriorityClass
$Mask=$Session.ProcessorAffinity
$Before=$env:DUO_SKILL
$Options=@{Arms=@('act1','full');Reps=9104;Until=4}
function Assert-DuoQuietRestored {
    $Session.Refresh()
    if ($Session.PriorityClass -ne $Priority -or $Session.ProcessorAffinity -ne $Mask -or $env:DUO_SKILL -cne $Before) {
        throw 'Parent limits or environment changed.'
    }
}
function Assert-DuoQuietRejection([scriptblock]$Test,[string]$Expected) {
    try { & $Test } catch {
        if ($_.Exception.Message -notlike $Expected) { throw }
        Assert-DuoQuietRestored
        return
    }
    throw "Expected failure $Expected"
}
$Default=& $Live duo Train -Options $Options -Preview
$First=$Default.CpuIndex[0]
$Single=& $Live duo Train -Options $Options -CpuIndex $First -Preview
if ($Single.LogicalProcessors -ne 1 -or $Single.Affinity -ne (1L -shl $First)) {throw 'Invalid single processor mask.'}
$Exact=& $Live duo Train -Options $Options -CpuIndex $Default.CpuIndex -Preview
if ($Exact.Affinity -ne $Default.Affinity) {throw 'Incorrect manual CPU selection.'}
$Mixed=& $Live duo Train -Options @{Arms='mixed'} -Preview
$Pair=& $Live pair Evaluate -Options @{PC='B'} -Preview
$Stock=& $Live stock Train -Options @{Arms='team'} -Preview
$Cards=& $Live picks Train -Options @{Arms='within'} -Preview
$Rest=& $Live rest Run -Options @{Cells='AA'} -Preview
$Seats=& $Live adjusted Run -Options @{Model='convert-9701'; Runs=4} -Preview
$Transfer=& $Live transfer Run -Options @{Models='convert-9701'} -Preview
$Acts=& $Live acts Run -Options @{Phase='dev';Models=@('merged','G-9901');Size=128} -Preview
foreach ($item in @($Default,$Pair,$Stock,$Cards,$Rest,$Seats,$Transfer,$Acts)) {
    if ($item.Workers -ne 1 -or $item.Priority -ne 'Idle' -or $item.LogicalProcessors -notin @(1,2) -or
       ($item.Affinity -band $Mask.ToInt64()) -ne $item.Affinity) { throw 'Unexpected quiet settings.' }
}
if ($Mixed.Workers -ne 2 -or $Options.ContainsKey('Workers')) { throw 'Invalid mixed worker count or changed caller options.' }
Assert-DuoQuietRestored
Assert-DuoQuietRejection { & $Live duo Train -Options @{Workers=4} -Preview } 'Unknown or managed*'
Assert-DuoQuietRejection { & $Live duo Train -Options @{Wor=4} -Preview } 'Unknown or managed*'
Assert-DuoQuietRejection { & $Live pair Train -Preview } 'Choose PC*'
Assert-DuoQuietRejection { & $Live rest Train -Preview } 'Unsupported*'
Assert-DuoQuietRejection { & $Live duo Train -CpuIndex $First,$First -Preview } 'Choose distinct*'
Assert-DuoQuietRejection { & $Live duo Train -CpuIndex 0,1,2 -Preview } 'Choose one or two*'
Assert-DuoQuietRejection { & $Live duo Train -CpuIndex 64 -Preview } 'Choose distinct*'
Assert-DuoQuietRejection { & $Live duo Train -CpuIndex -1 -Preview } 'Choose distinct*'
$TestDir=New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ('duo-quiet-'+[guid]::NewGuid().ToString('N')))
$Stub=Join-Path $TestDir.FullName 'duo.ps1'
$Probe=Join-Path $TestDir.FullName 'quiet.ps1'
$Limits=Join-Path $TestDir.FullName 'limits.py'
try {
    Copy-Item -LiteralPath $Live -Destination $Probe
    @'
import sys
from ctypes import byref, c_void_p, c_size_t, sizeof, windll
k = windll.kernel32
k.GetCurrentProcess.restype = c_void_p
me = c_void_p(k.GetCurrentProcess())
mask, hardware = c_size_t(), c_size_t()
assert k.GetProcessAffinityMask(me, byref(mask), byref(hardware))
assert mask.value == int(sys.argv[1]) % (1 << (8 * sizeof(c_void_p)))
assert k.GetPriorityClass(me) == 0x40
'@ | Set-Content -LiteralPath $Limits -Encoding utf8
    @'
[CmdletBinding()]
param([string]$Action, [int]$Workers, [string[]]$Arms, [int]$Reps, [int]$Until,[string]$Python)
$env:DUO_SKILL='test-quiet-child'
if ($Action -eq 'Dev') { throw 'Mock failure' }
if ($Workers -ne 1 -or $Action -ne 'Train' -or $Arms.Count -ne 2 -or $Reps -ne 9104 -or $Until -ne 4) { throw 'Forwarding error' }
$Self=[Diagnostics.Process]::GetCurrentProcess()
& $Python -B -S "$PSScriptRoot\limits.py" $Self.ProcessorAffinity.ToInt64()
if ($LASTEXITCODE -ne 0) { throw 'Child did not inherit CPU settings.' }
'@ | Set-Content -LiteralPath $Stub -Encoding utf8
    & $Probe duo Train -Options ($Options+@{Python=$Python})
    Assert-DuoQuietRestored
    & $Probe duo Train -Options ($Options+@{Python=$Python}) -CpuIndex $First
    Assert-DuoQuietRestored
    Assert-DuoQuietRejection { & $Probe duo Dev } 'Mock failure'
} finally {
    foreach ($f in @($Stub,$Probe,$Limits)) {
        if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f }
    }
    [IO.Directory]::Delete($TestDir.FullName,$false)
    $Session.Dispose()
}
Write-Output 'PASS quiet mode, inherited child settings, option checks and restoration.'
