# Standard A10 double Silent, one CPU host. Always use tools\quiet.ps1 on a shared PC.
[CmdletBinding()]
param(
    [Parameter(Mandatory,Position=0)][ValidateSet('Run')][string]$Action,
    [Parameter(Mandatory)][ValidateSet('smoke','bank','qa','climb','boss','scout','early','train','audit','dev','test','twin','order','path-fit','path-dev','path-test','long-train','long-dev','long-test','ready-train','ready-dev','ready-test','ready-qa','rescue-qa','rescue-train','rescue-dev','rescue-test','mirror-qa','mirror-train','mirror-dev','mirror-test','visible-train','visible-dev','visible-test','focus-qa','focus-train','focus-dev','focus-test','adapt-train','adapt-dev','adapt-test','review','seat-panel','confirm-qa','confirm-run','confirm-audit','choice-qa','choice-train','choice-dev','choice-test','choice-twin','encounter-qa','encounter-train','encounter-test','encounter-twin','confirm-steps','choices-steps','encounters-steps','cross-test','cross-twin','cross-steps','factor-qa','factor-test','factor-steps','custom','custom-twin','selected-duel','selected-relative','selected-steps','practice-train','practice-test','duel-custom','duel-bank','duel-qa','duel-train','duel-selftest','duel-eval-qa','duel-dev','duel-test','duel-twin-qa','duel-twin','duel-steps','relative-selftest','relative-qa','relative-train','relative-dev','relative-test','relative-twin','relative-twin-qa','relative-steps')][string]$Phase,
    [ValidateRange(1,1)][int]$Workers=1,
    [int]$Count=1024,
    [int[]]$Reps=@(9901),[int]$Until=0,
    [string[]]$Models,[int]$Size=0,[switch]$Published,[switch]$VerifyOnly,
    [string]$Parent, [string]$Out, [switch]$Fast, [switch]$WithPath, [switch]$Continued, [switch]$Prepared,
    [switch]$Rescue,[switch]$Mirror,[switch]$Visible,[switch]$Focus,[switch]$Adapt,[switch]$Deck,[switch]$ReserveMemory,[string]$Game,[string]$Seed,[string]$Folder,[int]$Index=-1,[ValidateSet('dev','test')][string]$Split='test'
)
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$Local=Join-Path $Root '.local'
$Machine=Get-Content -LiteralPath (Join-Path $Local 'machine.json') -Raw -Encoding utf8|ConvertFrom-Json
if (!$Parent) {$Parent=Join-Path $Local 'published'}
if (!$Out) {$Out=Join-Path $Local 'acts-v2'}
if (!(Test-Path -LiteralPath (Join-Path $Local 'acts-host.json'))) {
    throw 'Build the separate instance-sensitive host with tools\act_build.ps1 -Game $Game first.'
}
if (!(Test-Path -LiteralPath (Join-Path $Parent 'train\full-9101\final.json'))) {
    throw 'First run .\tools\duo.ps1 Published -Models full-9101 -Out .local\published'
}
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:DOTNET_gcServer='0'
$env:DOTNET_CLI_TELEMETRY_OPTOUT='1'
$env:DUO_DIST=$Machine.dist
$env:DUO_CHECKOUT=$Machine.checkout
$env:DUO_SKILL=Join-Path $Root 'skills\sts2-duo-rl'
$Extra=@()
if ($Fast) {
    $Native=Join-Path $Local 'native\duo_checks.dll'
    if (!(Test-Path -LiteralPath $Native)) {throw 'Build with .\tools\duo.ps1 Native or omit -Fast.'}
    $Extra+=@('--native',$Native)
}
if ($PSBoundParameters.ContainsKey('Seed') -and $Phase -notin @('custom','duel-custom')) {throw 'Seed is only allowed in custom, unscored sessions.'}
if ($PSBoundParameters.ContainsKey('Folder') -and $Phase -ne 'custom-twin') {throw 'Folder is for an existing custom session.'}
if ($Phase -in @('custom','custom-twin','duel-custom')) {
    $Unsupported=@('Size','Count','Until','Published','Split','Reps','WithPath','Continued','Prepared','Rescue','Mirror','Visible','Focus','Adapt','Deck') |
        Where-Object {$PSBoundParameters.ContainsKey($_)}
    if ($Unsupported) {throw 'Unsupported option for an unscored custom session.'}
}
$ReserveArgs=@()
if ($ReserveMemory) {
    if ($Phase -notin @('selected-duel','selected-relative','practice-train','practice-test','duel-train','duel-dev','duel-test','duel-twin','relative-train','relative-dev','relative-test','relative-twin')) {
        throw 'ReserveMemory supports resumable duel and relative training, evaluation, and seat checks.'
    }
    $ReserveArgs+=Join-Path $PSScriptRoot 'act_reserve.py'
}
if ($Phase -in @('practice-train','practice-test')) {
    if ($Models -or $Size -or $Published -or $Game -or $PSBoundParameters.ContainsKey('Split')) {throw 'Use the fixed practice comparison.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u @ReserveArgs "$PSScriptRoot\act_practice.py" ($Phase.Substring(9)) --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -in @('selected-duel','selected-relative')) {
    if ($Models -or $Size -or $Published -or $Game -or $PSBoundParameters.ContainsKey('Split') -or $PSBoundParameters.ContainsKey('Index')) {
        throw 'Choose one frozen source for the selected-policy ablation.'
    }
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u @ReserveArgs "$PSScriptRoot\act_selected.py" run --panel ($Phase.Substring(9)) --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -in @('relative-dev','relative-test')) {
    if ($Models -or $Size -or $Published -or $Game -or $PSBoundParameters.ContainsKey('Split')) {throw 'Use the fixed comparison of both formulas.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u @ReserveArgs "$PSScriptRoot\act_relative_eval.py" ($Phase.Substring(9)) --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -in @('relative-selftest','relative-qa','relative-train')) {
    if ($Models -or $Size -or $Published -or $Game -or $PSBoundParameters.ContainsKey('Split')) {throw 'Use the fixed relative training protocol.'}
    if ($Phase -eq 'relative-selftest') {
        if ($Until -or $VerifyOnly) {throw 'Numerical self-test takes no study options.'}
        & $Machine.python -B -u "$PSScriptRoot\test_act_relative.py" --model -v
    } else {
        if ($VerifyOnly) {$Extra+='--audit'}
        $Operation=$Phase.Substring(9)
        & $Machine.python -B -u @ReserveArgs "$PSScriptRoot\act_relative.py" $Operation --parent $Parent --out $Out --until $Until @Extra
    }
} elseif ($Phase -in @('duel-steps','relative-steps','selected-steps')) {
    if ($Phase -eq 'relative-steps') {$Extra+='--relative'}
    if ($Phase -eq 'selected-steps') {$Extra+='--selected'}
    if (!$Game -or $Size -or $Until -or $VerifyOnly -or $Published -or $Split -ne 'test') {throw 'Local test replay needs the Game folder.'}
    if ($Models -or $Index -ge 0) {
        if ($Models.Count -ne 2 -or $Index -lt 0) {throw 'Choose one test index and two different test deployments.'}
        $Extra+=@('--index',$Index,'--keys')
        $Extra+=$Models
    }
    & $Machine.python -B -u "$PSScriptRoot\act_duel_book.py" --parent $Parent --out $Out --pck (Join-Path $Game 'SlayTheSpire2.pck') @Extra
} elseif ($Phase -in @('duel-twin','duel-twin-qa','relative-twin','relative-twin-qa')) {
    if ($Phase -like 'relative-*') {$Extra+='--relative'}
    if ($Models -or $Size -or $Published -or $Game -or $PSBoundParameters.ContainsKey('Split') -or ($Phase -like '*-twin-qa' -and $VerifyOnly)) {throw 'Choose the registered offline duel replay.'}
    $Operation=if ($Phase -like '*-twin-qa') {'qa'} elseif ($VerifyOnly) {'export'} else {'run'}
    & $Machine.python -B -u @ReserveArgs "$PSScriptRoot\act_duel_twin.py" $Operation --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -in @('duel-eval-qa','duel-dev','duel-test')) {
    if ($Models -or $Size -or $Published -or $Game -or $PSBoundParameters.ContainsKey('Split')) {throw 'Use the locked Standard A10 evaluation protocol.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    $Operation=if ($Phase -eq 'duel-eval-qa') {'qa'} else {$Phase.Substring(5)}
    & $Machine.python -B -u @ReserveArgs "$PSScriptRoot\act_duel_eval.py" $Operation --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -eq 'duel-selftest') {
    if ($Until -or $VerifyOnly -or $Models -or $Size -or $Published -or $Game) {throw 'Numerical self-test takes no study options.'}
    & $Machine.python -B -u "$PSScriptRoot\test_act_duel.py" --model -v
} elseif ($Phase -in @('duel-qa','duel-train')) {
    if ($Models -or $Size -or $Published -or $Game -or $PSBoundParameters.ContainsKey('Split')) {throw 'Use the fixed Standard A10 training protocol.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    $Operation=$Phase.Substring(5)
    & $Machine.python -B -u @ReserveArgs "$PSScriptRoot\act_duel.py" $Operation --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -eq 'duel-bank') {
    if ($Models -or $Size -or $Published -or $Game -or $PSBoundParameters.ContainsKey('Split')) {throw 'Use the fixed Standard A10 training bank.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    if ($VerifyOnly -and (Test-Path -LiteralPath (Join-Path $Root 'models\acts-v2\duel\bank.json'))) {
        & $Machine.python -B -u @ReserveArgs "$PSScriptRoot\act_duel.py" compare-bank --parent $Parent --out $Out --until $Until @Extra
    } else {
        & $Machine.python -B -u "$PSScriptRoot\act_duel_bank.py" run --parent $Parent --out $Out --until $Until @Extra
    }
} elseif ($Phase -eq 'custom-twin') {
    if (!$Folder -or $Game -or $PSBoundParameters.ContainsKey('Index') -or ($PSBoundParameters.ContainsKey('Models') -and $Models.Count -ne 1)) {
        throw 'Choose a custom Folder and optionally a single model from the same session.'
    }
    $Operation=if ($VerifyOnly) {'verify'} else {'run'}
    if ($Models) {$Extra+=@('--model',$Models[0])}
    & $Machine.python -B -u "$PSScriptRoot\act_custom_twin.py" $Operation --parent $Parent --out $Out --folder $Folder @Extra
} elseif ($Phase -in @('custom','duel-custom')) {
    if (!$Seed -or !$Game -or $VerifyOnly -or ($PSBoundParameters.ContainsKey('Index') -and $Index -lt 0) -or ($PSBoundParameters.ContainsKey('Models') -and !$Models)) {
        throw 'Choose Game, a 12-symbol Seed, and optionally one or two fixed Models and a nonnegative Index.'
    }
    if ($Index -eq -1) {$Index=0}
    if ($Models) {$Extra+='--keys';$Extra+=$Models}
    $ScriptName=if ($Phase -eq 'duel-custom') {'act_duel_custom.py'} else {'act_custom.py'}
    & $Machine.python -B -u (Join-Path $PSScriptRoot $ScriptName) run --parent $Parent --out $Out --pck (Join-Path $Game 'SlayTheSpire2.pck') --seed $Seed --index $Index @Extra
} elseif ($Phase -like '*-steps') {
    if (!$Game -or $Size -or $Until -or $VerifyOnly -or $Published -or $Split -ne 'test') {throw 'Follow-up replays require Game and the published test split.'}
    if ($Models -or $Index -ge 0) {
        if ($Models.Count -ne 2 -or $Index -lt 0) {throw 'Specify two distinct models and a team index.'}
        $Extra+=@('--index',$Index,'--keys')
        $Extra+=$Models
    }
    $Part=$Phase.Substring(0,$Phase.Length-6)
    & $Machine.python -B -u "$PSScriptRoot\act_followup_steps.py" $Part --pck (Join-Path $Game 'SlayTheSpire2.pck') --parent $Parent --out $Out @Extra
} elseif ($Phase -like 'factor-*') {
    if ($Models -or $Size -or $Published) {throw 'Use the six fixed removal-study deployments.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u "$PSScriptRoot\act_factor.py" $Phase.Substring(7) --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -eq 'cross-test') {
    if ($Models -or $Size -or $Published) {throw 'Use the four registered cross comparisons.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u "$PSScriptRoot\act_cross.py" test --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -eq 'cross-twin') {
    if ($Models -or $Size -or $VerifyOnly -or $Published) {throw 'Use the fixed rest-combat replay.'}
    & $Machine.python -B -u "$PSScriptRoot\act_cross_twin.py" run --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -eq 'encounter-twin') {
    if ($Models -or $Size -or $VerifyOnly -or $Published) {throw 'The registered vs-early replay runs all five specialists.'}
    & $Machine.python -B -u "$PSScriptRoot\act_encounter_twin.py" run --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -like 'encounter-*') {
    if ($Models -or $Size -or $Published) {throw 'Use the registered five specialists and fixed test panel.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u "$PSScriptRoot\act_encounter.py" $Phase.Substring(10) --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -eq 'choice-twin') {
    if ($Models -or $Size -or $VerifyOnly -or $Published) {throw 'Choose the fixed joint deployment or verify its receipts directly.'}
    & $Machine.python -B -u "$PSScriptRoot\act_choice_twin.py" run --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -like 'choice-*') {
    if ($Models -or $Size -or $Published) {throw 'Use the registered arms and sample sizes for choice experiments.'}
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u "$PSScriptRoot\act_choice.py" $Phase.Substring(7) --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -like 'confirm-*') {
    if ($Models -or $Size -or $VerifyOnly) {throw 'All three fixed policies are required. Use confirm-audit for raw checks.'}
    & $Machine.python -B -u "$PSScriptRoot\act_confirm.py" $Phase.Substring(8) --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -eq 'seat-panel') {
    if ($Models.Count -ne 1 -or $Models[0] -notin @('ready-both','deck-E')) {
        throw 'Choose exactly one published panel, ready-both or deck-E.'
    }
    & $Machine.python -B -u "$PSScriptRoot\act_seat_panel.py" run --model $Models[0] --parent $Parent --out $Out --until $Until @Extra
} elseif ($Phase -eq 'review') {
    if (!$Game -or !$Models -or $Index -lt 0) {throw 'Review requires Game, Models and Index.'}
    $Extra+=@('--pck',(Join-Path $Game 'SlayTheSpire2.pck'),'--keys')
    $Extra+=$Models
    & $Machine.python -B -u "$PSScriptRoot\act_replay.py" --parent $Parent --out $Out --split $Split --index $Index @Extra
} elseif ($Phase -like 'adapt-*') {
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u "$PSScriptRoot\act_adapt.py" $Phase.Substring(6) --parent $Parent --out $Out --until $Until --size $Size @Extra
} elseif ($Phase -eq 'focus-qa') {
    & $Machine.python -B -u "$PSScriptRoot\test_act_focus.py" --live --parent $Parent --out $Out @Extra
} elseif ($Phase -like 'focus-*') {
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u "$PSScriptRoot\act_focus.py" $Phase.Substring(6) --parent $Parent --out $Out --until $Until --size $Size @Extra
} elseif ($Phase -like 'visible-*') {
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u "$PSScriptRoot\act_visible.py" $Phase.Substring(8) --parent $Parent --out $Out --until $Until --size $Size @Extra
} elseif ($Phase -eq 'mirror-qa') {
    & $Machine.python -B -u "$PSScriptRoot\test_act_mirror.py" --live --parent $Parent --out $Out @Extra
} elseif ($Phase -like 'mirror-*') {
    if ($VerifyOnly) {$Extra+='--audit'}
    & $Machine.python -B -u "$PSScriptRoot\act_mirror.py" $Phase.Substring(7) --parent $Parent --out $Out --until $Until --size $Size @Extra
} elseif ($Phase -eq 'rescue-qa') {
    & $Machine.python -B -u "$PSScriptRoot\test_act_rescue.py" --live --parent $Parent --out $Out @Extra
} elseif ($Phase -like 'rescue-*') {
    if ($VerifyOnly) {$Extra+='--audit'}
    if ($Models) {$Extra+='--keys'; $Extra+=$Models}
    & $Machine.python -B -u "$PSScriptRoot\act_rescue.py" $Phase.Substring(7) --parent $Parent --out $Out --until $Until --size $Size @Extra
} elseif ($Phase -eq 'ready-qa') {
    & $Machine.python -B -u "$PSScriptRoot\test_act_prep.py" --live --parent $Parent --out $Out @Extra
} elseif ($Phase -like 'ready-*') {
    if ($Published) {$Extra+='--published'}
    if ($VerifyOnly) {$Extra+='--audit'}
    if ($Models) {$Extra+='--keys'; $Extra+=$Models}
    & $Machine.python -B -u "$PSScriptRoot\act_prep.py" $Phase.Substring(6) --parent $Parent --out $Out --until $Until --size $Size @Extra
} elseif ($Phase -like 'long-*') {
    if ($Published) {$Extra+='--published'}
    if ($VerifyOnly) {$Extra+='--audit'}
    if ($Models) {$Extra+='--keys'; $Extra+=$Models}
    & $Machine.python -B -u "$PSScriptRoot\act_continue.py" $Phase.Substring(5) --parent $Parent --out $Out --until $Until --size $Size @Extra
} elseif ($Phase -like 'path-*') {
    if ($Published) {$Extra+='--published'}
    if ($VerifyOnly) {$Extra+='--audit'}
    if ($Models) {$Extra+='--keys'; $Extra+=$Models}
    & $Machine.python -B -u "$PSScriptRoot\act_path_eval.py" $Phase.Substring(5) --parent $Parent --out $Out --size $Size @Extra
} elseif ($Phase -eq 'order') {
    & $Machine.python -B -u "$PSScriptRoot\act_order.py" --out $Out @Extra
} elseif ($Phase -eq 'twin') {
    if ($Reps.Count -ne 1) {throw 'Choose exactly one trained stream for the offline two-worker check.'}
    if ($WithPath) {$Extra+='--route'}
    if ($Continued) {$Extra+='--continued'}
    if ($Prepared) {$Extra+='--prepared'}
    if ($Rescue) {$Extra+='--rescue'}
    if ($Mirror) {$Extra+='--mirror'}
    if ($Visible) {$Extra+='--visible'}
    if ($Focus) {$Extra+='--focus'}
    if ($Adapt) {$Extra+='--adapt'}
    if ($Deck) {$Extra+='--deck'}
    & $Machine.python -B -u "$PSScriptRoot\act_twin.py" run --parent $Parent --out $Out --rep $Reps[0] @Extra
} elseif ($Phase -in 'dev','test') {
    if ($Published) {$Extra+='--published'}
    if ($VerifyOnly) {$Extra+='--audit'}
    if ($Models) {$Extra+='--keys'; $Extra+=$Models}
    & $Machine.python -B -u "$PSScriptRoot\act_eval.py" $Phase --parent $Parent --out $Out --size $Size @Extra
} elseif ($Phase -in 'smoke','bank') {
    & $Machine.python -B -u "$PSScriptRoot\act_base.py" $Phase --parent $Parent --out $Out --count $Count @Extra
} else {
    & $Machine.python -B -u "$PSScriptRoot\act_train.py" $Phase --parent $Parent --out $Out --until $Until --reps @Reps @Extra
}
if ($LASTEXITCODE) {throw "A10 acts failed ($LASTEXITCODE)"}
