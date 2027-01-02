# 预选组合的两项开关消融

[开发集](results-acts-relative/dev.md)在 384 个共同开场上选出了原评分精英和拆分评分首领。第一批原实验考察是否启用原评分。第二批原实验比较两种评分公式。两批都缺少“完全关闭精英、只开拆分首领”这一项，所以单看原实验不能精确回答预选组合分别关掉一个模块会怎样。

[补充登记](evidence/acts-selected-test.json)在第一批正式试验已经开始、未查看正式胜负时写入。它沿用已经冻结的权重，不调整之前两份主要结果和检验计划。它利用两个相互分离的测试集，复用已有轨迹，合并分析总共 4,096 个开局。补充分析没有新增独立开局。

## 各组怎样组成

| 本表用名 | 第一幕精英 | 第一幕首领 | 第一批 2,560 局 | 第二批 1,536 局 |
|---|---|---|---|---|
| 原策略 | 无新增 | 无新增 | 沿用原策略 | 沿用原策略 |
| 只开精英 | 原评分 | 无新增 | 沿用只改精英 | 补跑 |
| 只开首领 | 无新增 | 拆分评分 | 补跑 | 补跑 |
| 预选组合 | 原评分 | 拆分评分 | 补跑 | 沿用首领拆分 |
| 原评分合并 | 原评分 | 原评分 | 沿用两项合并 | 沿用全原评分 |

每批只新增表中两种部署，共补 8,192 局，仍从第一层到自然胜负。每个开局的另外三种部署须逐局重读原始动作、开场、公开生命记录及原生计数。核验包括六条单模块对照的首次分歧、闭合的四组开关对照、两次测试开局无重叠。没有按输赢替换开局，也没有把重读算成新对局。训练、开发、两席重放和老师样例不进入计分。

## 解释边界

- 每个结果只计一次团队胜负。首次精英或首领的局部对照须有相同开场。精英改变牌组与后续路线后，遇到首领的队伍可能不同，因此首领模块同时在“精英关”和“精英开”两个条件下分别衡量。
- 事先列明十项成对比较。包括以实际过幕为目标的五项开关比较、只开精英的首场精英胜率、两个条件下的首领 12 回合内胜率，以及预选组合相对全原评分的过幕率和 12 回合内首领胜率。双侧精确 McNemar 检验在这十项内部做 Holm 校正。配对重采样区间是逐项区间。
- 另看固定 128 开局一段的波动、两批分开统计、两个席位优先时的结果。补充统计用于描述已选模型。不利用表格改动预选模型，也不把与原报告共用的开局当成新的独立确认。

## 复现

先按[精英与首领](ACTS-DUEL.md)和[评分拆分](ACTS-RELATIVE.md)准备对应批次的完整本地测试轨迹并核验。仅有 GitHub 上的摘要可做数字复核，无法取代重放用的本机逐步记录。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='selected-duel';Fast=$true;ReserveMemory=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='selected-duel';Fast=$true;ReserveMemory=$true;VerifyOnly=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='selected-relative';Fast=$true;ReserveMemory=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='selected-relative';Fast=$true;ReserveMemory=$true;VerifyOnly=$true}
python -B -S tools\act_selected.py verify
```

两个批次可以独立运行。脚本支持 `Until=32` 的整批小样本复现，只有全量完成后才能导出相应证据。对照原始记录后，第一批和第二批新证据分别写入 `docs/results-acts-selected/duel.json` 和 `relative.json`。

两份证据齐全后，在仓库根目录执行 `python -B -S tools/act_selected_report.py` 可仅用 Python 标准库重新计算并逐字节比对报告。首次从本地轨迹生成报告时可加 `--write`，已有文件会做一致性检查。

下载仓库后可双击打开 `docs/results-acts-selected/index.html`。图表可切换两批开局和三种首领对照，包含各精英对手的胜负、首领累计击杀率以及结果改变的开局。页面只读取文件内的汇总，不发送任何网络请求。逐局表保留原始批次和批内序号，同一个开局占一行。

## 逐步复盘预选组合

生成图表只需公开摘要。要看手牌、意图以及每个候选的分数，需按[本机配置](ACTS-DUEL.md)准备自己的游戏和独立宿主。用 PowerShell 7 把 `$Game` 设为本机游戏目录，然后运行下方命令。第一条挑出预选组合最远的一局、两类战斗的正反例和整局胜负逆转。第二条查看指定的一个开局，示例中只切换首领模块。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='selected-steps';Fast=$true;Game=$Game}
.\tools\quiet.ps1 acts Run -Options @{Phase='selected-steps';Fast=$true;Game=$Game;Index=0;Models=@('elite','selected')}
```

编号从 0 开始。第一批沿用批内编号，第二批用 2,560 加批内编号。两种策略可从 `rest-combat`、`elite`、`split-boss`、`selected`、`absolute` 中选择。自动挑例时，精英部分仅切换精英模块，首领部分仅切换首领模块，其余部分对比原策略与预选组合。优先展示走得最远的一局，再从未展示的开局中找其他例子。没有符合条件的开局时跳过那类例子。

脚本检查重放与公开测试摘要一致，并核对已登记的单模块对照首次动作分歧。打开命令末尾给出的 `pages/index.html`，每张卡片会列出首次不同动作的两列分数。只在各自列内比较，点进去可以逐步查看整局。此步骤只做演示，生成的记录、名称和复盘留在本地，排除在胜率和样本量之外。

预选组合的首次行动差异也能按[动作分组说明](ACTS-DUEL.md#第一次出手哪里不同)复核。去掉命令中的 `--first` 即可同时读取两批记录。请留意 `--local` 需要完整保留两批原试验和补充试验的本机逐步记录。

复盘目录还会生成 `pages/turns.html`。这个页面追踪第一次选择不同的那场战斗，以同一回合两队第一次有操作记录时的生命值为准，汇总该回合的出牌与药水。遇到隐藏生命时保留缺失。已有复盘可在仓库根目录用 `python -B -S tools/act_duel_turns.py --folder $Book --write` 补生成页面，`$Book` 指含有 `receipt.json` 的本机复盘目录。去掉 `--write` 可核对页面与每份已校验的逐步记录。参见[四个具体例子](HOW-WE-TRAIN.md#训练后两名猎手到底改了什么)。
