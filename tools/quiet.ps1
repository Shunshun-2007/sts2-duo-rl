# Run one standard experiment command at idle priority with a small CPU affinity mask.
[CmdletBinding()]
param(
    [Parameter(Mandatory,Position=0)]
    [ValidateSet('duo','pair','stock','picks','rest','adjusted','transfer','acts')][string]$Tool,
    [Parameter(Mandatory,Position=1)]
    [ValidateSet('Smoke','Train','Dev','Test','Run','Evaluate','Reproduce')][string]$Action,
    [hashtable]$Options=@{},
    [int[]]$CpuIndex,
    [switch]$Preview
)
$ErrorActionPreference='Stop'
if (!$IsWindows) { throw 'Use PowerShell 7 on Windows.' }
$Supported=@{
    duo=@('Smoke','Train','Dev','Test')
    pair=@('Train','Evaluate')
    stock=@('Train','Dev','Test')
    picks=@('Train','Dev','Test','Reproduce')
    rest=@('Run')
    adjusted=@('Run')
    transfer=@('Run')
    acts=@('Run')
}
if ($Action -notin $Supported[$Tool]) { throw "Unsupported quiet task $Tool $Action" }
$CommandPath=Join-Path $PSScriptRoot ($Tool.ToLowerInvariant()+'.ps1')
$Accepted=(Get-Command -Name $CommandPath).Parameters
$Arguments=@{}
foreach ($Key in $Options.Keys) {
    if ($Key -isnot [string] -or $Key -in @('Action','Workers') -or !$Accepted.ContainsKey($Key)) {
        throw "Unknown or managed option $Key. Specify full parameter names. Workers is selected automatically."
    }
    $Arguments[$Key]=$Options[$Key]
}
if ($Tool -eq 'pair' -and !$Arguments.ContainsKey('PC')) { throw 'Choose PC A or PC B in -Options.' }
$Workers=1
# Mixed batches use two game modes in the same update and need a host of each type.
if ($Tool -eq 'duo' -and $Action -eq 'Train' -and 'mixed' -in @($Arguments['Arms'])) { $Workers=2 }
$Arguments['Workers']=$Workers
$Arguments['Action']=$Action
$Current=[Diagnostics.Process]::GetCurrentProcess()
$OriginalClass=$Current.PriorityClass
$OriginalMask=$Current.ProcessorAffinity
$Mask=0L
$Count=0
$Selected=@()
if ($PSBoundParameters.ContainsKey('CpuIndex')) {
    if ($CpuIndex.Count -notin 1,2) {throw 'Choose one or two logical CPU indices.'}
    foreach ($Index in $CpuIndex) {
        if ($Index -lt 0 -or $Index -ge [IntPtr]::Size*8 -or $Index -in $Selected -or
            ($OriginalMask.ToInt64() -band (1L -shl $Index)) -eq 0) {
            throw 'Choose distinct logical CPU indices currently allowed for this process.'
        }
        $Selected+=$Index
    }
} else {
    for ($i=[IntPtr]::Size*8-1; $i -ge 0 -and $Selected.Count -lt 2; $i--) {
        if (($OriginalMask.ToInt64() -band (1L -shl $i)) -ne 0) {$Selected+=$i}
    }
}
foreach ($Index in $Selected) {$Mask=$Mask -bor (1L -shl $Index)}
$Count=$Selected.Count
if (!$Count) { throw 'No eligible logical processor.' }
$Previous=@{}
foreach ($Name in @('DOTNET_PROCESSOR_COUNT','DOTNET_gcServer','DOTNET_CLI_TELEMETRY_OPTOUT',
                    'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PYTHONUTF8',
                    'DUO_DIST','DUO_CHECKOUT','DUO_SKILL','NUMEXPR_NUM_THREADS')) {
    $Previous[$Name]=[Environment]::GetEnvironmentVariable($Name,'Process')
}
$Lock=[Threading.Mutex]::new($false,'Local\Sts2DuoRL_Quiet')
$Held=$false
try {
    try { $Held=$Lock.WaitOne(0) } catch [Threading.AbandonedMutexException] { $Held=$true }
    if (!$Held) { throw 'A quiet task is already active in this Windows session.' }
    $Current.PriorityClass='Idle'
    $Current.ProcessorAffinity=[intptr]$Mask
    $env:DOTNET_PROCESSOR_COUNT=[string]$Count
    $env:OMP_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:NUMEXPR_NUM_THREADS='1'
    $env:DOTNET_gcServer='0'
    $Current.Refresh()
    if ($Current.PriorityClass -ne 'Idle' -or $Current.ProcessorAffinity.ToInt64() -ne $Mask) {
        throw 'The requested Windows process limits could not be applied.'
    }
    if ($Preview) {
        [pscustomobject]@{Tool=$Tool;Action=$Action;Workers=$Workers;Priority=$Current.PriorityClass.ToString()
                         LogicalProcessors=$Count;Affinity=$Mask;CpuIndex=$Selected}
    } else {
        Write-Host "Quiet $Tool $Action | idle priority | CPU $($Selected -join ',') | $Workers host(s)"
        & $CommandPath @Arguments
        if (!$?) { throw "$Tool $Action failed." }
    }
} finally {
    try {
        if ($Held) {
            foreach ($Name in $Previous.Keys) {
                if ($null -eq $Previous[$Name]) { Remove-Item -LiteralPath "Env:\$Name" -ErrorAction SilentlyContinue }
                else { [Environment]::SetEnvironmentVariable($Name,$Previous[$Name],'Process') }
            }
            try { $Current.ProcessorAffinity=$OriginalMask } finally { $Current.PriorityClass=$OriginalClass }
        }
    } finally {
        if ($Held) { $Lock.ReleaseMutex() }
        $Lock.Dispose()
        $Current.Dispose()
    }
}
