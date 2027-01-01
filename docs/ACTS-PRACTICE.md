# 追加同样多的练习，应该集中练最难的敌人吗

首批完整消融中，原评分合并使标准 A10 双静默猎手的过幕率从 19.06% 提高到 21.64%。旧日雕像的首场精英胜率提高约 10 个百分点，但花园幽灵鳗仍只赢了 99/297 场。同族神官和信徒在单开原评分首领模块后也只赢了 28/220 场。为分清额外练习和改变练习对手的影响，另开一次独立对照。

这是看过[第一批结果](results-acts-duel/README.md)后登记的探索实验。它沿用[开发集预选组合](results-acts-relative/dev.md)，没有使用第一批或第二批测试轨迹更新模型。两批原试验和补充开关对照均按原设计继续。

## 训练两份模型

[训练及分析登记](evidence/acts-practice-train.json) · [独立开局清单](evidence/acts-practice-seeds.json) · [原始训练开场](../models/acts-v2/duel/bank.json)

用旧基线在训练区的 2,560 局，按敌人种类和数量归组。每类房间用训练开场胜率最低的两个组合，保留这些敌人的所有胜负记录。没有用测试集计算排序。每项训练都固定进行 128 次更新，每次从四个不同开场各采三路，完成所有队局。

| 房间 | 常规组可选开场 | 难例组可选开场 | 训练开场中最难的两类对手及旧策略胜局 |
|---|---:|---:|---|
| 首次精英 | 1,658 | 537 | 花园幽灵鳗四只 94/267，异蛙寄生虫 116/270 |
| 首领 | 1,355 | 449 | 同族神官与两名信徒 31/239，乐加维林族母 53/210 |

- 两份模型都从开发集选定的第 384 次更新的 EMA 权重开始，精英沿用原评分，首领用拆分评分。每组各自重置优化器、独立价值估计和训练开场顺序，梯度与训练数据互相隔离。
- 每组的两个房间各练 1,536 条完整队伍轨迹。练习时沿用原来的抽样算法和随机流编号。在本组开场用尽后重新排列。难例组首领会重复 63 次开场。按相同更新次数和模拟队局数控制预算，实际步数和时间可以不同。
- 同一个战斗头供两席共用。药水与选牌、路线和整备参数固定。只有目标战斗里的出牌评分参与梯度更新，其他时刻仍按原训练协议使用旧策略。两个房间分别训练，部署时合并。详见[同开场三路训练与团队信用](ACTS-DUEL.md)。
- 每份模型都只取最后一次更新的滑动平均。所有模型在本幕的所有精英和首领触发相应模块。没有看见特定敌人就换模型的规则。没有加入单人老师。

## 五种配置如何区分原因

新测试区有 1,024 个开局，检查与之前的训练、开发、正式评估和已知诊断种子分离。每个开局五种配置全打，共 5,120 局。标准 A10，两名 AI 共享权重，各看各自的合法信息，从第一层单步贪心出手直到自然胜负。每个开局每种配置只记一次团队结果，不搜索，不回滚。过幕要求实际进入第二幕。

| 配置 | 精英 | 首领 |
|---|---|---|
| `selected` | 预选组合 | 预选组合 |
| `uniform` | 常规追加 | 常规追加 |
| `hard-elite` | 难例追加 | 常规追加 |
| `hard-boss` | 常规追加 | 难例追加 |
| `hard` | 难例追加 | 难例追加 |

预先确定五项比较。前三项比较实际过幕率，依次为预选组合对双难例、预选组合对双常规、双常规对双难例。第四项固定常规首领，比较两种精英练法在目标对手上的首次精英胜率。第五项固定常规精英，比较两种首领练法在目标对手上的 12 回合内胜率。局部比较只用同场开战的队伍。双侧精确 McNemar 检验在五项内一起做 Holm 校正。其余敌人的成绩和逐个敌人的成绩用于观察是否遗忘。

本轮只比较一种追加预算和一套训练随机数。即使过幕差异明确，其范围也仅限给定训练配方和权重。每个结果都要公布，包括难例训练让过幕变差的情况。

## 两台电脑如何复核

按[原实验准备](ACTS-DUEL.md)把训练开场库复现到各自电脑，沿用已发布的权重、冻结记录和同一版本的独立宿主。依次运行下列命令。两台电脑可各自独立复现同一结果，不要把同样的开局相加。正式评估前先登记最终四份权重。

```powershell
python -B -S tools/test_act_practice.py
python -B -S tools/act_practice.py register
.\tools\quiet.ps1 acts Run -Options @{Phase='practice-train';Fast=$true;ReserveMemory=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='practice-train';Fast=$true;ReserveMemory=$true;VerifyOnly=$true}
python -B -S tools/act_practice.py verify
python -B -S tools/act_practice_report.py train
python -B -S tools/act_practice.py register-test
.\tools\quiet.ps1 acts Run -Options @{Phase='practice-test';Fast=$true;ReserveMemory=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='practice-test';Fast=$true;ReserveMemory=$true;VerifyOnly=$true}
python -B -S tools/act_practice.py verify-test
python -B -S tools/act_practice_report.py test
```

加上 `Until=4` 可对四份训练做最小批次验证，测试时用 `Until=32`。去掉限制后从已完成批次继续。复核须使用完整预算。只核对公开记录时可在普通 Python 环境直接执行带 `verify` 的命令和两条报表命令，无需游戏、训练日志和 PyTorch。首次从已核验的数字生成报告时可在报表命令后加 `--write`，不覆盖已有文件。
