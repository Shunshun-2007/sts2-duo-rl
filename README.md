# sts2-duo-rl

《杀戮尖塔 2》双静默猎手的共享策略训练与评测。两名 AI 各操作一席，使用同一份策略参数和分开的局部观察。训练时团队价值网络只接收公开输入。正式推理不搜索、不回滚、不自动拿钱或代投票。一次完整队局只计一次结果。

本仓库用于两台电脑独立分工。先让每台电脑在自己的环境中跑通同一份校验，再并行训练不同种子或评测不同分片。各自保留游戏、宿主和运行目录，不共享登录信息。

## 实测进展

[A10 评测与消融](docs/results-a10/) · [A0 评测与消融](docs/results-a0/) · [下载离线看板](https://raw.githubusercontent.com/Shunshun-2007/sts2-duo-rl/main/docs/results-a10/index.html) · [模型目录](models/a10/) · [协作手册](docs/COOP.md) · [双进程复现](docs/TWIN.md) · [自选种子复盘](docs/PLAY.md)

**标准 A10 已能更稳定地赢下第四战，五组贪心策略都还没打过第一幕首领。** 下面的五个模型在开测前统一锁定，逐一跑完相同的 256 个留出种子。每局走到游戏自然结束，最高到第 16 层。各列为达到条件的队局数，平均楼层除外。

| 策略 | 赢下第四战 | 赢过精英 | 打到首领 | 进入第二幕 | 整局胜利 | 平均楼层 |
|---|---:|---:|---:|---:|---:|---:|
| 历史策略 `prior` | 74 | 15 | 5 | 0 | 0 | 7.71 |
| 第一幕课程 `act1-9101` | 129 | 14 | 17 | 0 | 0 | 9.17 |
| 整局 PPO `full-9101` | 152 | 23 | 18 | 0 | 0 | 9.01 |
| 恐惧专项 `dread-9101` | 150 | 17 | 20 | 0 | 0 | 9.18 |
| 双模式混训 `mixed-9101` | 146 | 14 | 11 | 0 | 0 | 8.43 |

整局 PPO 相比历史策略，赢下第四战的比例从 28.91% 提高到 59.38%，同种子配对差为 +30.47 个百分点，95% 区间为 +22.66 至 +37.89 个百分点。平均到达楼层提高 1.30 层，区间为 +0.85 至 +1.75 层。相比第一幕课程，整局 PPO 赢下第四战的队局多了 23 局，平均楼层差为 −0.16 层，区间跨零。

`full-9101` 的 152 局四胜中，有 89 局止步第五战，其中普通战 52 局、精英战 35 局、首领战 2 局。另有 83 局止步第四战。战斗编号按队伍实际打了几场来算，同一层可能是不同队伍的不同场次。

### 离线双进程和单局复盘

本机已验证 `full-9101`、`dread-9101` 和 `mixed-9101`。两个独立策略进程各控制一席。三份模型分别在标准和恐惧 A10 上使用相同的 16 个 QA 种子。共 96 条轨迹、28,465 次决策，全部与单进程参考一致。未进行真实联机测试。

想先看对局，可复现[两局打到第一幕首领的记录](docs/PLAY.md#先看两局打到首领的记录)。相同种子、不同模型各跑一次，再用两个独立策略进程复核。标准 A10 这局共 913 次操作，恐惧 A10 这局共 663 次，四条轨迹都与开发评测一致。

### 开发集与独立实验

在相同的 128 个标准 A10 开发种子上，历史策略有 36 局赢下第四战。第一幕课程三次训练分别有 70、63、52 局，继续整局 PPO 后分别有 77、59、72 局。整局模型相对历史策略平均提高 26.04 个百分点，按同种子配对的 95% 区间为 16.93 至 34.90 个百分点。相对第一幕课程平均提高 5.99 个百分点，但平均楼层差为 −0.14 层，区间跨零。这里的三次重复共用评测种子。所有上述模型都未进入第二幕。

其中 `full-9101` 打到第一幕首领 11 次，首领战全部战败，战中没有使用药水。全程记录到菜单丢药 188 次、战斗丢药 183 次，战斗用药 145 次。基于这一观察，我们另设[药水信用分配实验](docs/STOCK.md)。这些行为统计本身不能解释失败原因。

两份冻结模型在休息处分别倾向于各自休息和帮助队友。[交叉对照](docs/REST.md)在另外 192 个种子上互换了这一个界面的决策。两种全局策略下分别有 99 局和 57 局的动作改变，双方首次选完后每个人的生命都相同。仅 1 局的最终楼层有变化。

只用通关奖励的训练对照在 384 局中没有取得通关，策略更新为零。其后 128 个开发种子的 27,079 次动作与初始策略完全相同。另设[战后选牌信用分配实验](docs/PICKS.md)，用独立种子检验同种子进度差能否带来额外收益。

在 128 个恐惧 A10 开发种子上，初始策略、整局模型、恐惧专项、双模式混训分别有 13、47、44、40 局赢下第四战。专项模型在标准和恐惧的平均楼层均高于混训，差值分别为 1.12 层和 0.87 层。这两种迁移配方各做了一次训练，开发集不用于判断最终胜率。

[标准 A0](docs/results-a0/) 另做了 5,760 局训练和 7,424 局固定模型评测。主评测中两份模型各有 2/256 局进入第二幕，均没有通关。最远的训练样本到第 29 层，固定模型主评测最远第 23 层。通过 `python -B -S tools/a0_summary.py` 可用公开表格复核各组结果和配对区间。

## 第一步　两台电脑分别准备

Windows x64，PowerShell 7，Git，Python 3.12。先做无需游戏和第三方 Python 依赖的检查。

```powershell
git clone https://github.com/Shunshun-2007/sts2-duo-rl.git
Set-Location sts2-duo-rl
.\tools\check.ps1
python -B -S .\tools\release_check.py
```

正式运行还需 .NET 9 SDK 及本机合法安装的 0.115.0 游戏。把下面的路径改为各自的游戏安装根目录。

```powershell
.\tools\setup.ps1 -Game "D:\SteamLibrary\steamapps\common\Slay the Spire 2"
```

脚本在 `.local` 下创建 Python 环境，获取固定版本的 [SpireNet](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13)，应用仓库内的补丁，并在本机独立生成宿主。无需启动 Steam 或操作游戏存档。已有相同构建的电脑可用 `-Dist` 直接指向包含 `dist.json` 的构建目录，已有 Python 环境可传 `-Python <可执行文件> -UseCurrentPython`。

默认安装检查会在标准 A0 用两个 QA 种子分别运行原模型和第一份新模型，并逐动作核对原模型轨迹。两台电脑各自保存 `.local/qa-*/proof.json`，先对照规则标识、种子、步数与轨迹摘要。构建时间和绝对路径不要求相同。游戏版本或词表不一致时分开研究，不混合成绩。

## 第二步　两台电脑分别试跑

在 PowerShell 7 的仓库根目录运行。所有命令只启动离线宿主。训练、评测、模型导入和导出都使用 `.local` 目录。

如果还要用这台电脑做其他事，可以用[低负载运行](docs/COOP.md#边用电脑边训练)。默认只启一个模拟器，整个命令共用至多两个逻辑处理器，Windows 优先级为最低。下面第一行只检查设置，第二行才开始小规模试跑。

```powershell
.\tools\quiet.ps1 duo Smoke -Preview
.\tools\quiet.ps1 duo Smoke
```

普通方式的 QA 与试跑命令如下。两种方式任选其一试跑即可。

```powershell
.\tools\duo.ps1 QA -Workers 1
.\tools\duo.ps1 Smoke -Workers 1
```

QA 检查两种模式下的分席隔离、原生计数、回放、梯度与断点恢复。Smoke 在单独的 8 个标准 A10 训练种子上执行两次采样更新，作为安装测试。带 Visual Studio x64 C++ 工具的电脑可先执行 `.\tools\duo.ps1 Native`，之后运行训练和评测时加 `-Fast`。该选项只加速通信表校验。

## 第三步　两人分工

### 初次协作只做一次分片评测

两台电脑各跑 64 个完整队局，默认使用已发布的 `full-9101`。电脑甲执行第一行，电脑乙执行第二行。两台电脑不必同时在线。

```powershell
.\tools\pair.ps1 Evaluate -PC A
.\tools\pair.ps1 Evaluate -PC B
```

乙把终端输出 `SHARE` 后的单个 JSON 文件交给甲。甲保存到 `.local\inbox`，保留文件名，执行以下命令。

```powershell
.\tools\pair.ps1 Merge -PC A -Peer .local\inbox
```

### 独立训练新重复

两边各执行自己的一行。甲训练 9104，乙训练 9105。中断时重新运行原命令，已核验的区块会被复用。训练完成后各自评测第一幕与整局模型，打印两个可交换的成绩文件。

```powershell
.\tools\pair.ps1 Train -PC A -Workers 2
.\tools\pair.ps1 Train -PC B -Workers 2
```

乙把两个成绩文件发给甲，甲保留文件名存入 `.local\inbox`，运行 `.\tools\pair.ps1 Pool -PC A -Peer .local\inbox`。输出保留每次独立训练的变化，并按相同游戏种子做配对汇总。`Train` 生成的两个模型各自保留。推理权重交换请看[操作手册](docs/COOP.md)。

两人想在同一个冻结模型上分工对照时，也可以运行[药水决策实验](docs/STOCK.md)。甲乙分别训练一个目标，操作相同的三个种子流。只交换新增参数的 JSON 和摘要。该实验使用单独的训练、开发和留出种子。

### 逐阶段复现仓库实验

**电脑甲**在独立重复 9101 先练第一幕，再从第一幕最终 EMA 迁移到整局。

```powershell
.\tools\duo.ps1 Train -Arms act1,full -Reps 9101 -Workers 2
```

**电脑乙**使用另一份训练种子。为方便合并，建议两台电脑使用相同的 Git 提交和相同的并发数。

```powershell
.\tools\duo.ps1 Train -Arms act1,full -Reps 9102 -Workers 2
```

两台电脑也可以各评一半的同一模型。详细命令、检查点交换、消融、故障处理与计分口径见 [双机操作手册](docs/COOP.md)。新实验建议使用 9104 至 9108，避免与本仓库报告所用的 9101 至 9103 重复。

**已在同一台电脑的两套独立构建上验证分片流程。** 标准 A10 每套构建各评 64 局，再与一次串行评完 128 个种子的记录比较。[历史策略](docs/evidence/serial-vs-split.json)共 27,079 步，[正式整局模型](docs/evidence/full-serial-vs-split.json)共 42,535 步。两份对照各有 128/128 局完全一致。整局模型使用上文默认的 `pair.ps1` 命令。两台实体电脑与 Steam 联机仍待分别验证。

## 取用已发布的模型

从 [模型索引](models/a10/index.json) 选择已有条目。先执行安装检查，再按下面的示例导入。建议给已发布的模型单独设置输出目录，避免和自己正在训练的编号冲突。仓库内训练记录是采样过程的摘要。冻结后用新种子贪心评测的结果单独列出。

```powershell
.\tools\duo.ps1 Published -Models act1-9101 -Out .local\released
.\tools\duo.ps1 Published -Models full-9101 -Out .local\released
.\tools\duo.ps1 Dev -Models prior,act1-9101,full-9101 -Out .local\released -Workers 1
```

| 名称 | 内容 | 训练核验 |
| --- | --- | --- |
| `prior` | 已包含的首战和两战 A10 历史策略 | 由 `tools\check.ps1` 校验依赖 |
| `act1-9101` | 标准 A10 第一幕课程的第 32 批 EMA | [384 局训练摘要](docs/evidence/act1-9101-training.json) |
| `full-9101` | 从 `act1-9101` 继续标准 A10 整局 PPO 的第 40 批 EMA | [480 局训练摘要](docs/evidence/full-9101-training.json) |

`act1` 表示训练目标。是否已经通过第一幕或整局，需看评测中的到达次数和通关次数。模型目录仅含推理权重和必要元数据，依赖仓库中固定的历史模型与词表，不能单独丢进游戏目录运行。

## 训练路线与材料

| 阶段 | 代码和依据 |
| --- | --- |
| 标准 A10 首战与连续两胜 | [共享策略](training/sts2-duo/model.py) · [两战采样器](training/sts2-duo/two/rollout.py) · [选牌与路线](training/sts2-duo/credit/residual.py) |
| 标准 A0 整局迁移 | [可见输入](training/sts2-duo/a0/visible.py) · [团队回报](training/sts2-duo/a0/objectives.py) · [PPO](training/sts2-duo/a0/learner0.py) · [配方](training/sts2-duo/a0/schedule.json) |
| 标准 A10 第一幕、整局和增强实验 | [研究路线](skills/sts2-duo-rl/references/training.md) · [分机入口](training/sts2-duo/route/) |
| 恐惧与真双客户端 | [只读观察与分进程验证](docs/OBSERVER.md) · [环境协议](skills/sts2-duo-rl/references/environment.md) · [验收规则](skills/sts2-duo-rl/references/evaluation.md) |

`training/sts2-duo` 下的历史实验使用当时的精确构建签名。可迁移的入口放在 `tools` 和 `training/sts2-duo/route`。仓库保留训练源码、必要的父模型、配方、短程 QA 和研究记录，省略大批原始日志、进程状态和中间优化器文件。公开原始种子只适合复现，评价后续新方法请另留独立样本。

## 协作边界

同伴可直接克隆。无写入权限时可先 Fork，在自己分支上提交更改并发起拉取请求。不要把游戏程序集、宿主、游戏资源、个人存档、系统账户、访问令牌、机器配置或原始诊断日志提交到公开仓库。两台电脑的本地训练可以完全独立，真实客户端联机测试另需双方同意并明确约定私有测试房。

补丁遵循上游 [MIT 许可证及版权声明](skills/sts2-duo-rl/assets/spirehost-v01150/SpireNet-LICENSE.txt)。本仓库不分发游戏、游戏程序集、图像、音效或音乐。相关名称归各自权利人所有。
