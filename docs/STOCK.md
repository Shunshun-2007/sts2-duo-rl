# 药水决策 · 两台电脑复现实验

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
