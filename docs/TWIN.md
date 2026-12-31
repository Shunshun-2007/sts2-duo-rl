# 双静默猎手的离线双进程验证

希望先在一台电脑验证推荐策略时，可以[只重打一局](ACTS-STEPS.md#只重打一局检查两名猎手能否分开推理)。这条流程使用已发布的 `rest-combat` 权重，不用下载作者的原始对局，运行结果只留在本机。

标准与恐惧均为 A10。一个本地无头宿主维护整局，调度器把当前席可用的信息交给对应的 Python 子进程。两个子进程分别加载同一份冻结 EMA，各自做一次前向，返回本席动作下标。训练用的团队价值网络不参与选动作。没有联网、Steam、私房测试或远程操作。

## 结果

每个模式各跑相同的 16 个保留 QA 种子。单进程和双进程分别从头跑至自然终局。下表按双进程执行的一次队局计数，对照重跑不重复累计。各条轨迹摘要涵盖每个观测帧、实际提交的合法动作编号和终局帧。分席动作计数、所有提示的计数、结果和原生宿主计数也必须一致。

| 共享模型 | 模式 | 轨迹一致 | 席 0 决策 | 席 1 决策 | 战斗决策 | 菜单决策 | 总决策 |
|---|---|---:|---:|---:|---:|---:|---:|
| [full-9101](evidence/twin-full-9101.json) | 标准 | 16/16 | 2,464 | 2,396 | 3,761 | 1,099 | 4,860 |
| full-9101 | 恐惧 | 16/16 | 2,130 | 2,116 | 3,256 | 990 | 4,246 |
| [dread-9101](evidence/twin-dread-9101.json) | 标准 | 16/16 | 2,805 | 2,731 | 4,340 | 1,196 | 5,536 |
| dread-9101 | 恐惧 | 16/16 | 2,364 | 2,282 | 3,662 | 984 | 4,646 |
| [mixed-9101](evidence/twin-mixed-9101.json) | 标准 | 16/16 | 2,525 | 2,417 | 3,886 | 1,056 | 4,942 |
| mixed-9101 | 恐惧 | 16/16 | 2,183 | 2,052 | 3,356 | 879 | 4,235 |

| 模型与席位 | 请求数 | P50 毫秒 | P95 毫秒 | P99 毫秒 |
|---|---:|---:|---:|---:|
| full-9101 席 0 | 4,594 | 3.131 | 5.041 | 5.891 |
| full-9101 席 1 | 4,512 | 3.180 | 5.092 | 5.905 |
| dread-9101 席 0 | 5,169 | 2.973 | 4.837 | 5.692 |
| dread-9101 席 1 | 5,013 | 2.989 | 4.969 | 5.770 |
| mixed-9101 席 0 | 4,708 | 3.522 | 5.341 | 6.032 |
| mixed-9101 席 1 | 4,469 | 3.495 | 5.332 | 5.976 |

延迟从调度器打包本席输入开始，到收到并核对合法下标为止。它包含进程通信、序列化与 CPU 推理。两种模式合并计算每席分位数。同期本机运行其他训练，未计入宿主推进或真实网络时延。战斗中的选牌请求也走战斗网络，故战斗决策数会超过原始 `COMBAT` 提示数。

这些轨迹专用于执行一致性验证，未计入开发或留出成绩。模型即使选错策略，两种执行方式仍可完全一致。胜率和推进能力见[正式评测](results-a10/)。

## 同机独立构建复验

在同一台电脑另建匿名克隆，使用独立 Python 环境和另一套本地宿主构建，从仓库导入 `full-9101`。两套构建标识前缀分别为 `f3d7c259e82f`、`9c27607d8745`，均通过相同的宿主规则校验。重跑两种模式后，标准 16 局、恐惧 16 局仍与第一套结果全部一致。[第二份原始记录](evidence/twin-rebuild-full-9101.json) 中两席请求的 P95 分别为 5.652 和 5.713 毫秒。复验沿用相同的 16 个种子，不能把两次构建当成独立的胜率样本。

## 先复核已发布记录

仅需 PowerShell 7 和 Python 3.12，在仓库根目录执行。

```powershell
.\tools\duo.ps1 TwinCheck -Inputs .\docs\evidence\twin-full-9101.json -Folder .\models\a10
.\tools\duo.ps1 TwinCheck -Inputs '.\docs\evidence\twin-full-9101.json','.\docs\evidence\twin-rebuild-full-9101.json' -Folder .\models\a10 -CompareRuns
```

`TwinCheck` 检查两次运行的逐局摘要、诊断种子、分席计数、原生计数和时序统计。指定 `-Folder` 时还会重算本地权重文件 SHA-256 并比对模型指纹。它无法从摘要还原原始帧。需要独立复现时，按下面的流程重新运行。`.\tools\check.ps1` 还会测试调换轨迹、改写种子和计数、错误标注联机等异常能否被拒绝。

## 在各自的电脑上重跑

按[安装说明](../README.md)完成本机构建。双方都在仓库根目录运行以下命令。可把 `$model` 换成仓库中已发布的另一份 A10 模型。首次运行可将 `-Runs` 调成 1 做简短检查，正式比较时双方必须使用同一个值。

```powershell
$model = 'full-9101'
$out = '.local\published'
.\tools\duo.ps1 Published -Models $model -Out $out
.\tools\duo.ps1 Twin -Models $model -Runs 16 -Out $out
$dir = Get-ChildItem $out -Directory -Filter "twin-$model-*" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$proof = Join-Path $dir.FullName 'proof.json'
.\tools\duo.ps1 TwinCheck -Inputs $proof -Folder .\models\a10
```

如已成功运行 `.\tools\duo.ps1 Native`，可给 `Twin` 加 `-Fast`。各自保存本轮生成的 `proof.json`。只交换这份小文件，避免交换整个运行目录。把合作同伴的文件单独存为 `.local\peer-proof.json` 后比较以下内容。

```powershell
.\tools\duo.ps1 TwinCheck -Inputs $proof,'.local\peer-proof.json' -Folder .\models\a10 -CompareRuns
```

`-CompareRuns` 要求相同模型、训练方案、QA 种子和逐局结果，允许延迟随机器变化。用仓库里的同模型记录替代同伴文件时，比较的是本机和发布记录。

## 独立重跑药水和选牌

从公开仓库单独拉取代码和权重，在同一台电脑的另一份构建中重跑。两个增量实验有各自的 96 个开发种子。另有一局已经发布的留出案例。三次都是独立推理后对照，控制进程没有给两席提供录好的动作。

| 模型及回执 | 轨迹完全一致 | 一号决定 | 二号决定 | 总决定 | 适用增量的决定 |
|---|---:|---:|---:|---:|---:|
| [药水 convert-9701](evidence/seats-convert-9701.json) | 96/96 | 15,841 | 16,356 | 32,197 | 5,155 |
| [选牌 within-9801](evidence/seats-within-9801.json) | 96/96 | 15,692 | 15,598 | 31,290 | 843 |
| [第 21 层案例 within-9803](evidence/seats-within-9803.json) | 1/1 | 452 | 438 | 890 | 27 |

这 193 次复现共 64,377 个决定。各进程单次请求的中位耗时为 3.41 至 3.48 毫秒，第 95 百分位为 4.32 至 4.46 毫秒。计时包含局部投影的封装、进程间通信和模型推理，不含游戏宿主推进或真实网络。以上都是对原轨迹的核验，不能加入胜率统计。

还在这份独立构建上重跑了通常的单进程推理。药水组使用[导入的增量模型](STOCK.md)，选牌组使用[开发报告导入的增量](PICKS.md)。逐局比对开局、种子、首动席、原生动作序列、轨迹摘要、结局与步数。两组共 192 局、63,487 步均与最初评测相同。药水组还核对了七份策略的评测锁。两次构建都在一台实体电脑完成。

无需本机游戏也能核对绑定的模型、轨迹摘要、席位计数和宿主计数。以下命令检查发布的三份回执。

```powershell
python -B -S tools\twin_extras.py check docs\evidence\seats-convert-9701.json
python -B -S tools\twin_extras.py check docs\evidence\seats-within-9801.json
python -B -S tools\twin_extras.py check docs\evidence\seats-within-9803.json
```

先按前面的步骤导入 `full-9101`。控制进程读取公开的开发集编号和轨迹摘要。两个子进程分别载入相同的父模型和增量，只收到自己的候选与局部输入。药水组额外接收两个可见整数，表示本席已有药水数和容量。请求中不含种子、参考动作、其他席位的候选、奖励或未来牌序。控制进程只在对局结束后比对轨迹。每个决定都由当前席的模型独立前向一次。

下面三条命令逐条运行。前两条可先把 `Runs` 改为 4，只复现开发集开头四局。最后一条只开放已发布的第 21 层历史案例，编号 27，种子 `T0WQ2N6HDQNP`。它使用锁定的 `within-9803` 重新推理，限定 `Runs=1`，不把重跑加进评测分母。

```powershell
.\tools\quiet.ps1 adjusted Run -Options @{Model='convert-9701';Runs=96}
.\tools\quiet.ps1 adjusted Run -Options @{Model='within-9801';Runs=96}
.\tools\quiet.ps1 adjusted Run -Options @{Model='within-9803';Runs=1}
```

生成的每次运行都在 `.local\adjusted\seats-模型名-随机编号` 下。若已构建本机加速件，可在 `-Options` 中加入 `Fast=$true`。两个策略进程使用独立内存，内存紧张时先结束其他训练。以下命令从仓库根目录检查刚生成的回执。要对照同伴的机器，只交换相应的 `proof.json`，双方各自在本地执行同一项检查。

```powershell
$dir = Get-ChildItem .local\adjusted -Directory -Filter 'seats-within-9803-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -B -S tools\twin_extras.py check (Join-Path $dir.FullName 'proof.json')
```

## 本轮十份权重的抽查

下面各行从正式成绩中取索引 0 和 1，以及最早见首领、最早在第二幕遇战、最早赢第二幕首战的记录，去重后复跑。共涉及 9 个不同开局、31 条策略轨迹。第一席独立作出 7,160 个决定，第二席作出 6,905 个。各局的完整轨迹和最终分数与各自原始记录一致。不能把 31 条轨迹当作 31 个独立开局。

| 策略与回执 | 索引 | 第一席 | 第二席 |
|---|---|---:|---:|
| [E-9901](evidence/acts-seats-E-9901.json) | 0、1、6、11 | 898 | 901 |
| [P-9901](evidence/acts-seats-P-9901.json) | 0、1、35 | 691 | 695 |
| [long-E](evidence/acts-seats-long-E.json) | 0、1、43 | 670 | 677 |
| [ready-both](evidence/acts-seats-ready-both.json) | 0、1、6 | 692 | 621 |
| [ready-sil-E](evidence/acts-seats-ready-sil-E.json) | 0、1、6 | 692 | 621 |
| [mirror-B](evidence/acts-seats-mirror-B.json) | 0、1、28 | 750 | 731 |
| [visible-B](evidence/acts-seats-visible-B.json) | 0、1、28 | 699 | 737 |
| [ready-deck](evidence/acts-seats-ready-deck.json) | 0、1、28 | 695 | 632 |
| [focus-deck](evidence/acts-seats-focus-deck.json) | 0、1、17 | 608 | 620 |
| [deck-E](evidence/acts-seats-deck-E.json) | 0、1、8 | 765 | 670 |

可用 `python -B -S tools/act_release.py` 核对公开记录。要在本机重新推理，用[对应命令](ACTS.md#发布与复核)。

## 分席重跑全部 640 局

[两份公开回执](results-acts/seats/)中，`ready-both` 的 267,724 次决策和 `deck-E` 的 267,400 次决策均与单进程参照一致。每份各复现 640 局，同一批种子仍只有 640 个。两份分别有 94、104 局进第二幕，73、76 局连赢开头两战。每个工作进程只答本席的动作下标。

首次运行在第一批结束后发现协调进程重复初始化 PyTorch 的问题。第一批 32 局已完成校验，后一批尚未开始出牌。调整为逐批独立初始化后从第 33 局继续，保留原预设顺序。最终重新核验全部 40 批，未替换任何开局。用 `python -B -S tools/act_seat_panel.py verify` 可在未安装游戏的电脑上复算回执。

同一批标准 A10 种子在每个模型上只有一份成绩。分席复跑用来发现单进程与双进程决策的分歧。对照选择两条已有路线，一条同时改战后选牌、休息处和商店，另一条只改选牌并重新训练第一幕首领和第二幕前两战。该检查不训练新模型，也不增加评测样本。须先有对应模型发布的完整成绩。

按[环境准备](ACTS.md#先跑两局自检)构建独立宿主。首行只检查第一批。第二行先核对已有的 32 局，再按编号继续。第三行重跑另一条路线。每批用新的协调进程初始化 PyTorch，只开一个宿主和两个策略子进程。上一批退出并核对回执后再启动下一批。可用内存低于 1,260 MiB 时等待。批次完成后可通过创建 `.local\acts-v2\STOP` 停止后续计算。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='seat-panel';Models='ready-both';Until=32;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='seat-panel';Models='ready-both';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='seat-panel';Models='deck-E';Fast=$true}
```

回执保存在 `.local\acts-v2\seat-panel`。父进程检查每次回复的席位、序号和动作范围，每局结束后核对轨迹摘要、完整的公开分数以及原生计数。每个开局按原优先权进入一次，脚本会拒绝批次错位、重复回执和额外字段。

## 菜单与专训策略的全量复跑

[三份部署的详细结果和延迟](results-acts/WORKERS.md)已发布。共 4,096 局、1,710,989 步，逐局完整轨迹与单进程结果一致。去掉共用的开局后共有 2,560 个不同种子。推荐策略 `rest-combat` 的甲、乙两席在本机往返的每批 P95 中位数分别为 3.907 和 3.901 毫秒。

菜单实验固定复跑 `joint` 的 1,024 局。五种遭遇固定复跑 `vs-early`，补充实验复跑 `rest-combat`，这两份共用 1,536 个开局。按顺序执行，每次只启用一个离线宿主。先加 `Until=32` 可以检查第一批，去掉后继续。原始测试和回执发布后即可独立复核。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-twin';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-twin';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='cross-twin';Fast=$true}
python -B -S tools\act_seat_report.py
```

最后一条仅从仓库中的公开成绩与两席回执重新计算，核对独立开局数、每席决策与分批延迟。发布者在本机按[菜单](ACTS-CHOICE.md)、[遭遇](ACTS-ENCOUNTER.md)及[补充比较](ACTS-CROSS.md)分别导出后，使用 `python -B -S tools\act_seat_report.py --write` 写首次汇总。

## 边界

- 传给子进程的内容由 [seat_worker.py](../training/sts2-duo/route/seat_worker.py) 明确列举。本席合法候选、可见特征、模式和本席菜单历史均先投影。原始游戏帧、种子、未来随机数、对面候选和奖励信号不进请求。两个推理进程不互发策略分数。
- 参考与双进程按同一调度规则串行提交动作。对所有已提交动作的对照采用滚动摘要。不会在评测中咨询另一个策略、采样重试、回滚或合并多个答案。
- 请求解析会拒绝错席、错误序号和多余字段。检查这些错误路径时调用同一个解析函数，不往正式轨迹里插入无效指令。
- 两套本机构建、两台机器分片评测和两个真正的游戏客户端是不同实验。真实联机另见[只读观察方案](OBSERVER.md)，本批没有做这项测试。
