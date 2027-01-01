[CmdletBinding()]
param([string]$Python='python')
$ErrorActionPreference='Stop'
$Root=Split-Path -Parent $PSScriptRoot
$env:PYTHONUTF8='1'
foreach ($Script in @('skills\sts2-duo-rl\scripts\selftest.py','training\sts2-duo\a0\test0.py',
                      'training\sts2-duo\route\test_exchange.py','tools\test_twin.py','tools\test_adjusted.py',
                      'tools\test_transfer.py','tools\test_act_scores.py','tools\test_act_path.py','tools\test_review.py',
                      'tools\test_act_mirror.py','tools\test_act_encounters.py','tools\test_progress.py',
                      'tools\test_act_choices.py','tools\test_act_batch.py','tools\test_act_adapt.py','tools\test_act_compare.py',
                      'tools\test_act_demonstrations.py','tools\test_act_cases.py','tools\test_act_seat_panel.py','tools\test_act_robust.py',
                      'tools\test_act_confirm.py','tools\test_act_choice.py','tools\test_act_encounter.py',
                      'tools\test_act_duel.py','tools\test_act_duel_eval.py','tools\test_act_relative.py','tools\test_act_duel_custom.py','tools\test_act_duel_flow.py','tools\test_act_reserve.py','tools\test_act_teacher_probe.py','tools\test_act_selected.py','tools\test_act_practice.py','tools\test_act_cross.py','tools\test_act_factor.py','tools\test_act_library.py','tools\test_act_accounting.py','tools\test_act_custom.py',
                      'observer\test_observer.py')) {
  & $Python -B -S (Join-Path $Root $Script)
  if ($LASTEXITCODE -ne 0){ throw "Test failed for $Script" }
}
& $Python -B -S (Join-Path $Root 'training\sts2-duo\route\platform_duo.py') offline
if ($LASTEXITCODE -ne 0){throw 'Policy lineage check failed'}
if ($IsWindows) { & (Join-Path $PSScriptRoot 'test_quiet.ps1') -Python $Python }
