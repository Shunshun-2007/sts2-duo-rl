# 固定三份权重，在另外 2,048 个开局上复验

可直接用[逐步复盘命令](ACTS-STEPS.md)从已公开的种子及权重重打指定两组，检查当时的局面和行动，不需要原始日志。

[完整成绩和两项检验](results-acts-confirm/)已发布。6,144 次自然终局共 2,496,099 次受理决策，原始日志复查通过。第一幕首领策略的增益在新开局上复现。第二幕开头连胜仍看不出明确变化。用 `python -B -S tools/act_confirm_report.py` 可复算。

原来的 [640 个开局](results-acts/JOURNEY.md)已经看过。这项复验在读取新开局成绩前锁定[方案](evidence/acts-confirmation.json)与[全部种子](evidence/acts-confirmation-seeds.json)。保持 `ready-deck`、`deck-B`、`deck-E` 已发布的权重、调度、观察与评分规则。复验结果单列，不改变原来 32 份策略的成绩，不混入新旧分母。没有再训练或根据新成绩挑模型。

## 两个问题

| 只替换的战斗策略 | 从哪一份到哪一份 | 主指标 | 必须相同的前置条件 |
|---|---|---|---|
| 第一幕首领 | ready-deck → deck-B | 从第一层进入第二幕 | 首领开场前的操作、观察与开场状态 |
| 第二幕前两场 | deck-B → deck-E | 从第一层走到第二幕并连赢开头两战 | 第二幕首战前的操作、观察与开场状态 |

每个比较以 2,048 支队伍的开局为单位计算配对变化。每份权重按一样的测试顺序逐局从头打到自然胜负，优先席按索引奇偶交替。双静默猎手，标准 A10，游戏版本 0.115.0。每步只对当席合法动作前向一次并选最高分。没有搜索、编辑局面或选最好的一次。没有遇到目标战的开局必须逐局相同。即使全部操作都相同也保留在分母里。

- 样本量预定为原评测的三倍多，增加第二幕实际遇战次数，同时限制占用。程序在开局前对照此前所有登记的训练、开发、正式与调试种子。初始化必须没有交集。
- 两个主指标使用精确双侧 McNemar 检验，按这两项做 Holm 校正。差值为正且校正后 p 小于 0.05 才判为有正向证据。另报告单项 Wilson 95% 区间和 5,000 次按开局配对重抽的边际 95% 区间。重抽随机种子为 117923。报告同开场的条件胜率以及全开局比例。
- 这次只能复核同一份权重换开局后的效果。重新训练一遍能否重复收益，仍需在另一次独立训练中检验。复验不涉及真实联机。

## 如何复跑

标准库即可核对登记，准备阶段只使用已有调试种子的前四个，独立于上述样本。新结果默认在 `.local\acts-v2\confirmation-v1`。

```powershell
python -B -S tools\test_act_confirm.py
python -B -S tools\act_confirm.py verify
```

需要重新执行游戏时，先按[环境准备](ACTS.md#先跑两局自检)导入父模型并构建独立宿主。只保留一个离线宿主。每一批按顺序分别跑三种策略，固定每种 32 个开局。首批核对完成再执行不带 `Until` 的命令，会检查已有批次后继续。最后一行可从原始记录重新查每局的计分、首次不同的动作和宿主回执。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='confirm-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='confirm-run';Until=32;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='confirm-run';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='confirm-audit';Fast=$true}
```

需要在批次间停止时，在 `.local\acts-v2` 中创建 `STOP` 文件。中断时保留现场，恢复仍按原索引完整重做未提交批次。原生拒绝、截断或回执不符不会折算成失败，更不能用其他种子补位。

三份成绩全部完成后，负责首次生成报告的机器可用 `python -B -S tools/act_confirm_report.py --export .local\acts-v2`。报告里的采样计时属于该机器。公开报告就位后，用 `python -B -S tools/act_confirm_report.py` 核对公开数字即可。其他电脑重跑时请另保留其本机计时。

## 浏览独立开局

公开成绩就位后，可用 `python -B -S tools/act_followup.py --through confirm --write` 生成首轮与战斗复验两张分开的表。两种菜单评分器的[另一批结果](ACTS-CHOICE.md)也就位后，省略 `--through confirm` 即可同时生成三张表。浏览器直接打开 `docs/results-acts/followup.html`，切换比较项，可按新增达标、失去达标、最远楼层和开局编号查找。

有本机复验数据和游戏中文资源时，可运行以下命令生成最远的一局以及首领和二幕专训的正反例。

```powershell
python -B -S tools\act_followup_book.py confirm --pck "$Game\SlayTheSpire2.pck"
```

打开 `.local\acts-v2\stories\confirm\index.html`。同一种子下，两组会各有一份按楼层排列的战斗和菜单记录。最早不同的动作按第 1 步开始编号。
