[CmdletBinding()]
param(
  [Parameter(Position=0,Mandatory=$true)]
  [ValidateSet('QA','LearnQA','Smoke','Native','Train','Dev','Lock','Test','Merge','Compare','Audit','Export','Accept','Published','Twin','TwinCheck','Report','VerifyReport','Diagnose','Reproduce','Replicas')]
  [string]$Action,
  [string[]]$Arms=@('act1','full'), [int[]]$Reps=@(9101),
  [string[]]$Models=@('prior'), [ValidateSet('Standard','Dread')][string]$Mode='Standard',
  [ValidateRange(1,12)][int]$Workers=2, [int]$Until=0, [int]$Part=0, [int]$Parts=1,
  [string]$Out, [string]$Folder, [string[]]$Inputs, [string]$Result, [string]$Sha256,
  [string]$Compiler, [switch]$Fast, [ValidateRange(1,80)][int]$Runs=4,
  [switch]$Partial, [ValidateSet('dev','test')][string]$Split='dev',
  [string[]]$BaseScores, [string[]]$TreatmentScores, [switch]$CompareRuns
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Code=Join-Path $Root 'training\sts2-duo\route'
$Local=Join-Path $Root '.local'
$Config=Join-Path $Local 'machine.json'
if (!$Out) { $Out=Join-Path $Local 'runs' }
$Env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:DOTNET_gcServer='0'
$env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
$env:DUO_SKILL=Join-Path $Root 'skills\sts2-duo-rl'
$Native=Join-Path $Local 'native\duo_checks.dll'
if ($Action -eq 'Native') {
  & "$Root\training\sts2-duo\two\build_checks.ps1" -Out "$Local\native" -Compiler $Compiler
  return
}
if (Test-Path -LiteralPath $Config) {
  $Machine=Get-Content -LiteralPath $Config -Raw -Encoding utf8 | ConvertFrom-Json
  $Python=$Machine.python
  $env:DUO_DIST=$Machine.dist
  $env:DUO_CHECKOUT=$Machine.checkout
} elseif ($Action -in @('Merge','Compare','Audit','Report','VerifyReport','Diagnose','Reproduce','Replicas','TwinCheck')) {
  $Python='python'
} else { throw 'Run tools\setup.ps1 on this machine first.' }
$Extras=@()
if ($Fast) {
  if (!(Test-Path -LiteralPath $Native)) {throw 'Build the optional checks using .\tools\duo.ps1 Native or omit -Fast.'}
  $Extras=@('--native',$Native)
}
switch ($Action) {
 'LearnQA' {
   $Dest=Join-Path $Out ('learnqa-'+[guid]::NewGuid().ToString('N'))
   & $Python -B -u "$Code\check_learning.py" --out $Dest @Extras
 }
 'Diagnose' {
   if ($Models.Count -ne 1 -or !$Result) {throw 'Select one -Models entry and a new -Result file.'}
   & $Python -B -S "$Code\audit_play.py" --out $Out --model $Models[0] --mode $Mode --split $Split --result $Result
 }
 {$_ -in @('Report','VerifyReport')} {
   if (!$Folder) {throw 'Specify -Folder for the report.'}
   $Flags=@()
   if ($Action -eq 'VerifyReport') { $Flags+=@('--verify') }
   if ($Partial) { $Flags+=@('--partial') }
   & $Python -B -S "$Code\report_duo.py" --out $Out --folder $Folder @Flags
 }
 'Audit' {
   $AuditArgs=@()
   if ($Result) {$AuditArgs=@('--result',$Result)}
   & $Python -B -S "$Code\audit_training.py" --out $Out --models @Models @AuditArgs
 }
 'TwinCheck' {
   if (!$Inputs) { throw 'Specify one or more proof.json files with -Inputs.' }
   $Flags=@()
   if ($Folder) { $Flags+=@('--models',$Folder) }
   if ($CompareRuns) { $Flags+=@('--compare') }
   & $Python -B -S "$Code\twin_verify.py" --inputs @Inputs @Flags
 }
 'Twin' {
   if ($Models.Count -ne 1) {throw 'Select one model.'}
   & $Python -B -u "$Code\twin_probe.py" --out $Out --model $Models[0] --runs $Runs @Extras
 }
 'QA' {
   $Dest=Join-Path $Out ('qa-'+[guid]::NewGuid().ToString('N'))
   & $Python -B -u "$Code\verify_duo.py" --out $Dest --workers $Workers @Extras
 }
 'Smoke' {
   & $Python -B -u "$Code\run_train.py" --out $Out --arms smoke --reps @Reps --workers $Workers @Extras
 }
 'Train' {
   if ($Until) { $Extras+=@('--until',$Until) }
   & $Python -B -u "$Code\run_train.py" --out $Out --arms @Arms --reps @Reps --workers $Workers @Extras
 }
 'Merge' {
   if (!$Inputs -or !$Result) {throw 'Specify -Inputs fileA,fileB and a new -Result file.'}
   & $Python -B -S "$Code\merge_duo.py" --inputs @Inputs --out $Result
 }
 'Compare' {
   if ($Inputs.Count -ne 2 -or !$Result) {throw 'Specify -Inputs scoreA,scoreB and a new -Result file.'}
   & $Python -B -S "$Code\compare_scores.py" --inputs @Inputs --out $Result
 }
 'Reproduce' {
   if ($Inputs.Count -ne 2 -or !$Result) {throw 'Specify -Inputs scoreA,scoreB and a new -Result file.'}
   & $Python -B -S "$Code\reproduce_duo.py" --inputs @Inputs --out $Result
 }
 'Replicas' {
   if (!$BaseScores -or !$TreatmentScores -or !$Result) {throw 'Specify -BaseScores, -TreatmentScores and a new -Result file.'}
   & $Python -B -S "$Code\replicas_duo.py" --base @BaseScores --treatment @TreatmentScores --out $Result
 }
 {$_ -in @('Export','Accept','Published')} {
   if ($Models.Count -ne 1) {throw 'Select one -Models entry at a time.'}
   $Copy=@()
   if ($Folder) {$Copy+=@('--folder',$Folder)}
   if ($Sha256) {$Copy+=@('--sha256',$Sha256)}
   & $Python -B -u "$Code\exchange_duo.py" $Action.ToLowerInvariant() --out $Out --model $Models[0] @Copy
 }
 default {
   & $Python -B -u "$Code\evaluate_duo.py" $Action.ToLowerInvariant() --out $Out --models @Models --mode $Mode --part $Part --parts $Parts --workers $Workers @Extras
 }
}
if ($LASTEXITCODE -ne 0) {throw "Duo $Action failed ($LASTEXITCODE), no result accepted."}
