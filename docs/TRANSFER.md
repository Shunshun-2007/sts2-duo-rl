# 把标准 A10 学出的药水策略带进恐惧模式

[已锁定的方案](evidence/potion-transfer-plan.json) · [评测与核验脚本](../tools/mode_probe.py) · [原标准模式实验](STOCK.md)

原实验里，额外奖励本席实际用药的模型在 192 个标准 A10 留出种子上的第四战达标率较对照组高 7.12 个百分点。这次追问同一个方法在恐惧模式是否仍然有效。这个问题在看过原结果后提出，下面的比较方案在新评测开始前锁定。

## 如何比较

1. 固定父模型 `full-9101`，另取三对已经发布的 `team` 与 `convert` 权重。每对共用同一批训练种子，唯一计划差异是训练时是否额外奖励本席成功用药。两组都能使用药水。
2. 新取 128 个种子，排除主训练和评测、药水、选牌、休息处、历史实验和诊断面板。七份策略都在标准和恐惧 A10 各跑这 128 局。每个种子同一席先动。两个模式的敌人、数值及后续路线可能变化。
3. 单次前向取最高分，走到自然结束。每席只读自己的合法输入，决策不读取回报。全程没有训练、重抽、回滚或模型选择。每局统计为一个双人队伍。
4. 主要比较恐惧模式下同一局赢下至少四场战斗的比例，取 `convert` 减 `team`。先把相同种子和训练编号配对，再取三次训练的平均。按种子自助抽样 5,000 次，两个模式和所有训练编号一起重采样。区间只反映游戏种子的变化。
5. 同时报告标准复验、两个模式的收益之差、平均楼层、精英战、首领、各幕、整局胜利和用药。它们用于探索，未作多重比较校正。第四战达标是过程指标，整局通关单独统计。

## 一台电脑复现

先按[安装说明](../README.md)完成本机配置。默认只用一个离线宿主。以下命令按顺序运行，`-Fast` 仅在本机编译过校验加速件时使用。

```powershell
.\tools\duo.ps1 Published -Models full-9101 -Out .local\published
.\tools\quiet.ps1 transfer Run
python -B -S tools\mode_probe.py report --inputs .local\transfer\share --result .local\transfer-report
python -B -S tools\mode_probe.py check --result .local\transfer-report
```

所有命令从仓库根目录运行。每 32 局记录一个完整区块。中断后原命令会检查完整区块的文件摘要、逐局动作统计及宿主日志，再补跑剩余部分。报告的输出目录请用空目录。已有报告直接用 `check` 重算表格。

## 两台电脑分工

两台电脑先各自导入相同的 `full-9101`。在同一提交上各执行分配给自己的那一行，替代上一段的完整评测。

```powershell
# 甲
.\tools\quiet.ps1 transfer Run -Options @{Models=@('full-9101','team-9701','convert-9701')}
# 乙
.\tools\quiet.ps1 transfer Run -Options @{Models=@('team-9702','convert-9702','team-9703','convert-9703')}
```

乙只把 `.local\transfer\share` 下的 8 个小型 JSON 发给甲。甲将它们放入独立目录 `.local\peer-transfer`，保留自己的 6 个文件。不要复制整个实验目录。来源不同的同名文件应先查明原因。

```powershell
python -B -S tools\mode_probe.py report --inputs .local\transfer\share .local\peer-transfer --result .local\joint-transfer
python -B -S tools\mode_probe.py check --result .local\joint-transfer
```

汇总会拒绝错模式、换权重标识、重复或缺少策略、种子错位、异常宿主计数及不一致的轨迹摘要文件。数字报告能重算配对统计，无法单独证明另一台机器实际执行了每个动作。需要独立复验时，双方应各自重跑相同模型并比对 `share` 文件。这里不需要启动 Steam 联机房间。
