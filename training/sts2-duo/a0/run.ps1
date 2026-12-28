[CmdletBinding()]
param(
    [ValidateSet('Test','Baseline','QA','Register','Train','Dev','TestPanel','Validate','Replay','Risk','Thorns','Labels','Report','Verify','Package','ScopeRegister','ScopeDev','ScopeTest','RefineRegister','RefineTrain','RefineTest','Play','Numeric')]
    [string]$Action='Test',
    [string]$Python,[string]$Native,[string]$Dist,[string]$Out,[string]$Proof,[string]$Dest,
    [ValidateRange(1,4)][int]$Workers=2,[int[]]$Replicas,[string[]]$Arms,[string[]]$Names,
    [ValidateSet(8,16,24)][int]$Until=24,[switch]$SlowChecks,
    [string[]]$Seeds,[int]$Start=0,[string]$Model='focus-6201',[string]$Pck
)
$ErrorActionPreference='Stop'
$Root=(Resolve-Path -LiteralPath "$PSScriptRoot\..\..\..").Path
$Runtime=Join-Path $Root '.research\sts2-train-20261227'
$Published=Join-Path $PSScriptRoot 'evidence'
if (!$Out) { $Out=$Published }
$Out=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
if (!$Proof) { $Proof=Join-Path $PSScriptRoot 'qa-v1' }
if (!$Dest) {
    if ($Action -eq 'Play') { $Dest=Join-Path $PSScriptRoot ("diagnostics\"+(Get-Date -Format 'yyyyMMdd-HHmmss-fff')) }
    else { $Dest=Join-Path $PSScriptRoot 'results' }
}
$Proof=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Proof)
$Dest=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dest)
$Main=Join-Path $Out 'main'
$Saved=@{}
foreach ($Key in @('PYTHONUTF8','PYTHONNOUSERSITE','PYTHONPATH','PYTHONPYCACHEPREFIX','DUO_DIST','DUO_CHECKOUT','DUO_SKILL',
    'DOTNET_PROCESSOR_COUNT','DOTNET_gcServer','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')) {
    $Saved[$Key]=[Environment]::GetEnvironmentVariable($Key,'Process')
}
function Invoke-DuoA0Command {
    param([string]$File,[array]$Switches=@(),[switch]$Offline)
    $Flags=@('-B','-u')
    if ($Offline) { $Flags+=@('-S') }
    & $Python @Flags (Join-Path $PSScriptRoot $File) @Switches
    if ($LASTEXITCODE -ne 0) { throw "$File returned $LASTEXITCODE" }
}
try {
    $env:PYTHONUTF8='1'
    $env:PYTHONNOUSERSITE='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:MKL_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='1'
    $env:DOTNET_PROCESSOR_COUNT='3'
    $env:DOTNET_gcServer='0'
    foreach ($Key in @('DUO_DIST','DUO_CHECKOUT','DUO_SKILL')) {
        if ([string]::IsNullOrWhiteSpace($Saved[$Key])) {
            Remove-Item -LiteralPath "Env:\$Key" -ErrorAction SilentlyContinue
        }
    }
    if ($Dist) {
        $env:DUO_DIST=(Resolve-Path -LiteralPath $Dist).Path
        $env:DUO_CHECKOUT=(Resolve-Path -LiteralPath "$Dist\..\..\..").Path
    }
    if (!$Python) {
        if (Test-Path -LiteralPath "$Runtime\venv\Scripts\python.exe") {
            $Python="$Runtime\venv\Scripts\python.exe"
            $env:PYTHONPYCACHEPREFIX="$Runtime\compiled"
            if (Test-Path -LiteralPath "$Runtime\cpu\torch\__init__.py") { $env:PYTHONPATH="$Runtime\cpu" }
        } else { $Python=(Get-Command python).Source }
    }
    if (!$Native -and (Test-Path -LiteralPath "$Runtime\two-native\duo_checks.dll")) {
        $Native="$Runtime\two-native\duo_checks.dll"
    }
    $Ck=@()
    if ($Native -and !$SlowChecks) { $Ck=@('--native',(Resolve-Path -LiteralPath $Native).Path) }
    $Options=@('--out',$Out,'--main',$Main,'--proof',$Proof)
    $Targets=@()
    if ($Arms) { $Targets+=@('--arms')+$Arms }
    if ($Replicas) { $Targets+=@('--reps')+$Replicas }
    $Eval=@('--workers',[Math]::Min(3,$Workers))+$Options+$Ck
    $Scope=@('--dest',(Join-Path $Out 'scope'))
    $Extend=@('--dest',(Join-Path $Out 'refine'))
    switch ($Action) {
        'Test' { Invoke-DuoA0Command 'test0.py' -Offline }
        'Numeric' { Invoke-DuoA0Command 'numeric0.py' }
        'Baseline' {
            if (!(Test-Path -LiteralPath "$Out\registration.json")) { Invoke-DuoA0Command 'baseline.py' @('register','--out',$Out) }
            if (!(Test-Path -LiteralPath "$Out\baseline-qa\verified.json")) {
                Invoke-DuoA0Command 'baseline.py' (@('qa','--out',$Out)+$Ck)
            }
            Invoke-DuoA0Command 'baseline.py' (@('dev','--out',$Out,'--workers',$Workers)+$Ck)
        }
        'QA' { Invoke-DuoA0Command 'qa0.py' (@('--out',$Proof,'--workers',$Workers)+$Ck) }
        'Register' { Invoke-DuoA0Command 'fit0.py' (@('register')+$Options) }
        'Train' { Invoke-DuoA0Command 'fit0.py' (@('train','--workers',$Workers,'--until',$Until)+$Options+$Targets+$Ck) }
        'Dev' {
            if ($Names) { $Eval+=@('--names')+$Names }
            Invoke-DuoA0Command 'evaluate0.py' (@('dev')+$Eval)
        }
        'TestPanel' { Invoke-DuoA0Command 'evaluate0.py' (@('test')+$Eval) }
        'ScopeRegister' { Invoke-DuoA0Command 'scope0.py' (@('register')+$Options+$Scope) }
        'ScopeDev' {
            if ($Names) { $Eval+=@('--names')+$Names }
            Invoke-DuoA0Command 'scope0.py' (@('dev')+$Scope+$Eval)
        }
        'ScopeTest' { Invoke-DuoA0Command 'scope0.py' (@('test')+$Scope+$Eval) }
        'RefineRegister' { Invoke-DuoA0Command 'refine0.py' (@('register')+$Options+$Extend) }
        'RefineTrain' { Invoke-DuoA0Command 'refine0.py' (@('train')+$Extend+$Eval) }
        'RefineTest' { Invoke-DuoA0Command 'refine0.py' (@('test')+$Extend+$Eval) }
        'Validate' { Invoke-DuoA0Command 'validate0.py' ($Options+$Ck) }
        'Replay' { Invoke-DuoA0Command 'replay0.py' ($Options+$Ck) }
        'Risk' { Invoke-DuoA0Command 'risk0.py' ($Options+$Ck) }
        'Thorns' { Invoke-DuoA0Command 'thorns0.py' ($Options+$Ck) }
        'Labels' {
            $LabelOptions=@('--main',$Main,'--out',$Out)
            if ($Pck) { $LabelOptions+=@('--source',$Pck) }
            Invoke-DuoA0Command 'names0.py' $LabelOptions -Offline
        }
        'Play' {
            if (!$Seeds) { throw 'Pass -Seeds with at least one 12-character seed.' }
            Invoke-DuoA0Command 'play0.py' ($Options+$Ck+@('--dest',$Dest,'--model',$Model,'--start',$Start,'--seeds')+$Seeds)
            Write-Output $Dest
        }
        'Report' { Invoke-DuoA0Command 'report0.py' ($Options+@('--dest',$Dest)) -Offline }
        'Verify' { Invoke-DuoA0Command 'package0.py' @('--check') -Offline }
        'Package' { Invoke-DuoA0Command 'package0.py' -Offline }
    }
} finally {
    foreach ($Key in $Saved.Keys) { [Environment]::SetEnvironmentVariable($Key,$Saved[$Key],'Process') }
}
