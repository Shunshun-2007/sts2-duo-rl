# 药水决策 · 两台电脑复现实验

另有[标准和恐惧的同种子复验](TRANSFER.md)。在 128 个新种子上沿用这里的七份策略。额外学习用药的组相对对照组，第四战达标率分别提高 6.77 和 8.59 个百分点，所有模型通关数仍为零。

[独立留出集报告](results-stock-test/) · [开发集报告](results-stock-dev/) · [六份推理增量](../models/stock/) · [权重与报告校验](../tools/stock_bundle.py)

**三次训练都提高了第四战达标数和平均楼层。** 用 192 个不同于开发集的游戏种子，分别测试三对训练结果。每对从同一份父模型开始，训练时共同使用对应的种子流。每个种子每个模型只跑一局。

| 训练编号 | 赢下第四战的局数 | 胜过精英的局数 | 平均楼层 | 首领战用药次数 |
|---|---:|---:|---:|---:|
| 9701 | 103 → 119 | 16 → 26 | 8.65 → 9.22 | 0 → 29 |
| 9702 | 110 → 122 | 20 → 27 | 8.99 → 9.26 | 13 → 28 |
| 9703 | 107 → 120 | 18 → 27 | 8.78 → 9.25 | 0 → 28 |

箭头左侧只用团队目标，右侧额外奖励本席实际用药。按种子配对后，第四战达标率平均从 55.56% 提高到 62.67%，差为 +7.12 个百分点，95% 区间为 +3.12 至 +11.28 个百分点。平均楼层差为 +0.43 层，区间为 +0.25 至 +0.62 层。至少赢过一次精英的比例提高 4.51 个百分点，区间为 +1.74 至 +7.47 个百分点。每局确认消耗药水平均从 1.32 次增至 4.98 次。三次重复共用同一批游戏种子，区间不包含换一个父模型重新训练的波动。

三份额外奖励组各有 20、19、19 局到达首领，都没有打赢。三份对照和父模型也均未进入第二幕。观察到的提升集中在前期推进，主指标整局通关依然是 0/192。所有其余比较均为探索性指标。

**只比较并行安排相同的训练。** 9702 的团队对照一直使用两个宿主，额外奖励组在第 4 批后降到一个宿主。另算 9701 和 9703 这两对并行数一致的模型，仍用全部 192 个留出种子，第四战达标率差为 +7.55 个百分点，95% 区间为 +2.86 至 +12.50 个百分点。平均楼层差为 +0.52，区间为 +0.31 至 +0.74。这个事后检查没有重选权重，主表保留三对模型。[并行记录与统计](evidence/worker-sensitivity.json)

开发集只测试 9701。在 96 个开发种子上，只用团队目标的模型确认消耗药水 43 次，额外学习用药的模型为 510 次。两组赢下第四战的队局分别是 60 局和 58 局，平均楼层差 +0.29 层，配对 95% 区间为 −0.05 至 +0.65 层。两组均未进入第二幕。开发集与留出集的第四战差值方向不同。

本实验独立于主体 A10 留出集。两台电脑都从 `full-9101` 开始，冻结它的战斗、选牌和路线参数。在它的一次前向打分之上增加 2,144 个初值为零的参数。它们只调整当前席可见的用药、丢弃、领取药水和购买药水的分数。所有合法候选都保留。两席共用这份增量，推理过程不读取回报。

## 只改变一项信用分配

两组都采用完整队局采样。独立的团队价值网络只看公开状态。`team` 组的优势含原生胜利、整局进度、当前或下一战是否获胜及离场血量。`convert` 额外使用一条仅供训练的延迟标签。对于本席可选药水动作的每个时点，检查直至该战结束，或菜单后下一战结束，本席是否至少有一次原生接受的使用动作，且对应药水实际离开物品栏。没有后续战斗时止于原生终局。满足记 1，否则记 0，进入优势的系数为 0.65。

同一席先留药、稍后使用也能得到该项信用。同伴用药不算本席使用。当前合法候选来自宿主，一次决策最多调用一次主策略。训练和评测都不按规则选药，不试走，不撤销，不代投票。该标签可能让模型过早使用药水。即使用量明显增加，也必须结合团队通关、到达楼层和第四战等独立结果判断。

## 准备

从公开仓库根目录操作。先按主手册完成 `setup.ps1`。同一批实验两边要用相同提交和相同父模型。每台机器都运行以下命令，已有导入目录可用 `-Parent` 指定。

```powershell
.\tools\duo.ps1 Published -Models full-9101 -Out .local\released
.\tools\stock.ps1 QA
.\tools\stock.ps1 Register
```

`QA` 会分别检查交换席位、隐藏信息扰动、分支初始输出、梯度、恢复、非法权重和真实贪心局。`Register` 的实验指纹必须一致。以下命令支持 `-Fast`，先使用 `.\tools\duo.ps1 Native` 构建本机加速件。内存紧张时用 `-Workers 1`。复现同一次训练时并发数也需要一致。

## 直接复现已发布的药水模型

每台电脑完成上面的安装和父模型导入后，可以跳过重新训练，直接在独立的推理目录复现。下面的 `Published` 读取[六份增量文件](../models/stock/)，核对登记计划、父模型、参数、各批样本数和文件摘要，再通过和同伴传文件时相同的接口导入。它不启动游戏宿主。只想导入其中一份时可加 `-Models convert-9701`。

```powershell
python -B -S .\tools\stock_bundle.py
.\tools\stock.ps1 Published -Out .local\stock-released
```

`Audit` 会读取每个训练区块的原始日志，只适用于在本机亲自训练的分支。`Published` 导入后会核对收到的推理权重和训练摘要，报告里标记为 `remote_summary_only`。

复跑开发评测需要 `team-9701`、`convert-9701` 和父模型。先执行上面不带 `-Models` 的完整导入，随后可运行下面这组命令。`Dev` 会用本机宿主独立完成 288 局，按队局记录，两名决策者合计只算一局。

```powershell
.\tools\quiet.ps1 stock Dev -Options @{Out='.local\stock-released'}
.\tools\stock.ps1 Report -Out .local\stock-released -Split dev -Result .local\stock-replay-dev
python -B -S .\tools\stock_bundle.py --compare-local .local\stock-released --split dev
```

也可以只复现一份药水增量。以下命令在已导入六份增量的目录里只评测 `convert-9701`，共 96 局。第二行只读本地日志，逐个检查种子、行动轨迹摘要、用药与终局，并和公开记录比对。已完成的批次会复用。

```powershell
.\tools\quiet.ps1 stock Dev -Options @{Out='.local\stock-released'; Models='convert-9701'}
python -B -S .\tools\stock_bundle.py --compare-local .local\stock-released --models convert-9701
```

需要复现公开留出结果时，在同一输出目录先 `Lock` 再 `Test`。必须同时导入六份模型，留出集共 7 份策略各 192 局。导入和完整训练请使用不同运行目录。推理文件没有优化器状态。

```powershell
.\tools\stock.ps1 Lock -Out .local\stock-released
.\tools\quiet.ps1 stock Test -Options @{Out='.local\stock-released'}
.\tools\stock.ps1 Report -Out .local\stock-released -Split test -Result .local\stock-replay-test
python -B -S .\tools\stock_bundle.py --compare-local .local\stock-released --split test
```

## 电脑甲

甲先对第一份独立重复跑 4 批，随后恢复并完成三次。主机也负责收齐两个分支、锁定和评测。

```powershell
.\tools\stock.ps1 Train -Arms team -Reps 9701 -Workers 2 -Until 4
.\tools\stock.ps1 Train -Arms team -Reps 9701,9702,9703 -Workers 2
.\tools\stock.ps1 Audit -Models team-9701,team-9702,team-9703
```

## 电脑乙

乙跑同样三个种子流的另一种训练目标。在乙机上复核原始证据后，导出三个小型 JSON 文件并保留终端显示的摘要。

```powershell
.\tools\stock.ps1 Train -Arms convert -Reps 9701,9702,9703 -Workers 2
.\tools\stock.ps1 Audit -Models convert-9701,convert-9702,convert-9703
foreach ($i in 9701,9702,9703) {
  .\tools\stock.ps1 Export -Models "convert-$i" -Result ".local\share\convert-$i.json"
}
```

将三份 JSON 交给甲，另行核对每个 SHA256。目录名可自行安排。不要传宿主、账号、原始游戏数据、优化器或训练进程状态。

## 甲汇总

把乙的三个文件放到甲机 `.local\inbox`。下面导入时逐个粘贴乙提供的摘要。若只用一台电脑，直接在本机训练两组即可，省略导入。

```powershell
foreach ($i in 9701,9702,9703) {
  $hash=Read-Host "convert-$i SHA256"
  .\tools\stock.ps1 Accept -Models "convert-$i" -Result ".local\inbox\convert-$i.json" -Sha256 $hash
}
.\tools\stock.ps1 Dev
.\tools\stock.ps1 Report -Split dev -Result .local\stock-dev
.\tools\stock.ps1 Lock
.\tools\stock.ps1 Test
.\tools\stock.ps1 Report -Split test -Result .local\stock-test
.\tools\stock.ps1 Summary -Split dev -Source .local\stock-dev -Result .local\stock-dev-tables
.\tools\stock.ps1 Summary -Split test -Source .local\stock-test -Result .local\stock-test-tables
.\tools\stock.ps1 Verify -Result .local\stock-test-tables
```

`Summary` 从逐局统计重算配对差，核对原始分析后写入新目录。`Verify` 只用 Python 标准库即可检查该目录中模型标识、种子顺序、队局统计、区间与文件摘要。核对原生动作和训练过程仍需各自保留的本机日志。

甲能在本地重新评测乙的推理权重。乙的训练摘要会标记为 `remote_summary_only`，原始训练日志与检查点仍由乙保留。不可用小型 JSON 继续原优化器。`Report` 只写入新目录。每个结果目录内的 `changes.json` 记录逐种子配对效应，`training.json` 给出训练成本和逐批变化。遇到中断可用原命令恢复，程序先核对已提交批次的内容和模型指纹。

## 读数

每次训练 16 批，每批 24 局。两组内分别用 9701、9702 和 9703 三个独立的训练流，组间相同编号一一对应。单一父模型的选择仍是局限。96 个开发种子只对比父模型及 9701 的两份模型。另留 192 个新种子，锁定后对父模型与所有六份最终 EMA 做完整贪心评测。首要结果始终为整局胜率。配对区间按种子重抽 5,000 次，同一游戏种子上的所有训练重复一起采样，不能把 192 个种子算成 576 个独立样本。

本机 `9701` 两组与 `team-9702` 均用两个模拟器。`convert-9702` 前四批用两个，第五批开始改为一个。`9703` 两组全程用一个。调整只涉及离线并发，与用户同时使用电脑时的负载有关。每个实验都有相同的计划队局数和种子分配。
