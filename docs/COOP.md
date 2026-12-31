# 双静默猎手 · 两台电脑怎么分工

先看 [安装说明](../README.md)。命令在 Windows x64 的 PowerShell 7 中从仓库根目录执行。以下简称电脑甲和电脑乙。所有运行文件默认写进各自的 `.local`，不需要开端口、互传账号或运行远程控制。

## 边用电脑边训练

本机用空闲优先级、一个离线宿主、单线程 CPU 前向，限制在 20 个逻辑处理器中的 2 个。以下是进程都在运行时的短窗口抽测，供分配任务参考。整机 CPU 占比按采样窗口内的 CPU 时间计算，内存为宿主和 Python 进程工作集之和，可能重复计算共享页面。表中范围只代表采到的窗口，无法保证峰值。没有使用 GPU 训练或推理。

| 阶段 | 抽测窗口 | 占整机 CPU | 工作集合计 |
|---|---:|---:|---:|
| 菜单与五种遭遇训练 | 9 | 4.83% 至 6.66% | 360 至 464 MiB |
| 菜单、遭遇、补充和药水选牌复验 | 14 | 4.61% 至 5.65% | 323 至 484 MiB |
| 三份策略的分席复跑 | 7 | 4.57% 至 5.68% | 821 至 886 MiB |

可先[只跑一个种子](ACTS-STEPS.md#用任意种子试跑推荐策略)，内存宽裕时再做[同一局的分席核对](ACTS-STEPS.md#只重打一局检查两名猎手能否分开推理)。想暂停当前系列，在相应输出目录创建空文件 `STOP`，程序会在下一处批次边界检查。再次运行前移除自己创建的停止文件。

本轮[标准 A10 第一幕和第二幕训练](ACTS.md)使用 `acts` 入口。先把 `$Game` 设成本机游戏目录，在每台电脑上各运行一次 `.\tools\act_build.ps1 -Game $Game`。新宿主保存到 `.local` 的独立目录，训练默认写入 `.local\acts-v2`。两台电脑都从 `full-9101` 和已发布的两项局部权重开始，分别指定 `Reps=9901` 和 `Reps=9902,9903`。双方各自准备已核验的 1024 局训练库，整条训练流在同一台电脑完成。`Out` 是本地目录，不要把原始开局、运行日志或优化器断点提交到公开仓库。

若只想分担本轮评测，可以在测试登记发布后，让一台电脑运行主实验 `test` 和 `long-test`，另一台运行 `path-test` 及其他补充实验。各机都用相同登记和同一套公开权重，从各策略自己的第一个种子开始。每组最终只交付 `test-样本量/share/策略名.json` 中的成绩文件。收到重复记录时应逐项比对，两次不一致就停下查版本和首个轨迹分歧。不要取分数较高的一份，也不要让它们重复计入总局数。

自模仿训练本身需要各项原始败局记录。分机训练时若一台没有所需记录，优先复现已发布权重的配对测试。离线推理回环仍在同一台机器的两个策略进程中完成。

### 分别复跑菜单和五种遭遇

选任务前先看[训练与正式评测的工作量](results-acts/BUDGET.md)。每个阶段标了本机实际打过多少局、采样步数和批次总时长。首轮和补充对照中的参照局已去重。两台机器速度可能不同，先以小批次实测。

等各项冻结权重发布后，甲复跑[菜单五组消融](ACTS-CHOICE.md)，乙复跑[五种遭遇的逐项消融](ACTS-ENCOUNTER.md)。两批种子不同，同名的 `deck-E`、`joint` 各有独立成绩。先各自跑 32 个开局核对宿主与环境，再续跑完整面板。互相核对时比对同一面板、同一组、同一编号的种子、轨迹摘要与动作数，保留各自的耗时。用两台电脑重放同一局只能计一个独立样本。

如果还要复跑[菜单和专训的补充消融](ACTS-CROSS.md)，由已保留五种遭遇原始记录的乙执行。甲可独立跑[药水与选牌复验](ACTS-FACTOR.md)，只用已发布的权重即可。这批新的 2,048 个开局与之前战斗复验的 2,048 个不同，按各自登记的种子核对。

### 两台电脑各复现 16 份策略

双方先核对 `git rev-parse HEAD` 一致，按[准备步骤](ACTS.md#先跑两局自检)各自完成版本校验、父模型导入、原生校验库和独立宿主构建。以下命令针对同一份测试登记，均使用公开权重。复现时无需重新训练。两边各自选一行分工，之后运行同一段循环。慢的电脑可以只跑一个阶段，结果按策略名合并核对。

```powershell
# 甲机，主对照 13 份与续训 3 份
$Stages = @('test','long-test')
# 乙机请用下一行替换上面的赋值
# $Stages = @('path-test','ready-test','rescue-test','mirror-test','visible-test','focus-test','adapt-test')
foreach ($Stage in $Stages) {
    .\tools\quiet.ps1 acts Run -Options @{Phase=$Stage;Fast=$true}
}
python -B -S tools\act_compare.py --local .local\acts-v2
```

对方只需把各个 `test-样本量\share` 下的策略成绩 JSON 放进同一个空目录，例如 `.local\partner`。也可以把同名文件放在不同目录传给核对程序。程序只读取指定目录第一层的 JSON。每份成绩必须包括该策略全套开局。以下第一条逐组核对双方登记、种子、动作摘要、计数和专训前缀。第二条在本仓库发布统计后，再比对每局的公开成绩。

```powershell
python -B -S tools\act_compare.py --local .local\acts-v2 .local\partner --complete
python -B -S tools\act_compare.py --local .local\acts-v2 .local\partner --complete --published
```

只验证某个文件时，传入文件名即可，无需 `--complete`。相同成绩只计一次。两个各自通过校验的版本若有分歧，程序报出首个不一致的种子索引和字段，保留两边原件。遇到差异后可用[逐局复盘](ACTS.md#本机复盘两份策略的首个分歧)检查。核对工具不会上传文件、改登记或写入排行榜。公开成绩只保存逐局指标及轨迹摘要，不能代替对原始操作的复核。

**做消融时，两边尽量保持相同的宿主数和切换时点。** 同样的起点、开局和更新次数不保证浮点计算逐位一致。实测终局奖励对照在训练改为单宿主后，若另一组也在同一批切换，192 局的 56,694 步与最终权重全部相同。若对照组一直用两个宿主，有 15 局动作或轨迹发生变化。[原始对照](evidence/crn-original.json) · [统一并行数的复验](evidence/crn-matched.json)

各实验的 4 个区块分别覆盖第 1–4、5–8、9–12、13–16 批。药水 9702 和选牌 9801 各有一边在首个区块后切换并行数。将这两对分别排除后，余下两对的平均楼层差和四胜率差仍为正。原始主表不变。可用 `python -B -S tools/matched_workers.py` 从[数字摘要](evidence/worker-sensitivity.json)复算。若持有原实验的两份完整目录，用 `--stock <药水运行目录> --pick <选牌运行目录> --result <新的文件名.json>` 从区块记录重新提取并行数。

在 Windows PowerShell 7 中，用 `quiet.ps1` 运行一个任务。先执行 `-Preview` 查看限制。常规训练与评测只用一个模拟器，在一个 Windows 会话里同时只能运行一条通过这个入口启动的任务。普通命令行已经启动的任务不受此限制。双模式 `mixed` 训练需要两个模式同时采样，这一项会使用两个模拟器。

还做了两次独立续训检查。两次都保留最初 4 批的原始存档，复制到新目录后把后 12 批改成单宿主，同时保留全程两个宿主的原运行。

| 对照 | 新采样局数 | 与原记录完全一致的局数 | 逐步操作 | 最终权重 |
|---|---:|---:|---:|---|
| [药水 team-9702](evidence/resume-team-9702.json) | 288 | 288 | 90,081 | 2,144 个数中 216 个有差异，最大绝对差约 0.00000432 |
| [选牌 across-9801](evidence/resume-across-9801.json) | 384 | 384 | 125,200 | 1,049 个数全部相同 |

可用 `python -B -S tools/continuity.py` 核对发布的摘要、分批计数和原模型标识。持有本机两份完整目录时，`python -B -S tools/resume_compare.py --original <原目录> --resumed <续训目录> --model team-9702 --result <新文件名.json>` 会从逐步记录重算，选牌对照改用 `across-9801`。仅凭动作一致无法推断存档参数逐位一致。比对最终模型时请保留模型指纹。

进程使用 Windows 的 `Idle` 优先级，在当前进程允许使用的处理器中选至多两个逻辑处理器。脚本退出时恢复调用它的 PowerShell 设置。此限制没有指定内存上限。训练与评测分时执行，内存不够时先停在完整批次。

默认选编号最高的两个可用逻辑处理器。如果它们持续繁忙，可在下一次启动时加 `-CpuIndex` 手动选一个或两个空闲编号。下面仅示范在允许使用 3 和 7 的电脑上怎样预览，编号从 0 开始。实际使用时按本机的负载和允许范围选择。改动处理器编号不会提高优先级或增加宿主数。

```powershell
.\tools\quiet.ps1 duo Train -Options @{Arms='act1'; Reps=9104; Until=4} -CpuIndex 3,7 -Preview
```

以下命令以电脑甲的 9104 为例。乙改为 9105。两台电脑使用不同的编号和各自的本机目录。`progress.py` 只读已经提交的进度。若训练中途调整过模拟器数量，它会列出各段的批次和数量，按最近一段的速度估算剩余时间。加 `--json` 可在 `worker_history` 中读取各段并发数和用时。

```powershell
.\tools\quiet.ps1 duo Train -Options @{Arms='act1'; Reps=9104; Until=4} -Preview
.\tools\quiet.ps1 duo Train -Options @{Arms='act1'; Reps=9104; Until=4}
python -B -S tools\progress.py .local\runs
.\tools\quiet.ps1 duo Train -Options @{Arms='act1'; Reps=9104; Until=8}
```

`Until` 是从开头累计的批次上限。标准训练每 4 批提交一次，第一次到 4，第二次到 8。要继续到完整训练，可省略上限。突然中断后，重跑相同命令会从已核验的检查点恢复。没有完整进度标记的区块会保留并重算。先前使用多个采样进程时，记下切换处的区块和并行数，核对动作是否一致。

```powershell
.\tools\quiet.ps1 duo Train -Options @{Arms=@('act1','full'); Reps=9104}
.\tools\quiet.ps1 duo Dev -Options @{Models=@('act1-9104','full-9104')}
.\tools\quiet.ps1 pair Evaluate -Options @{PC='A'}
```

也可把 `duo` 换成已登记的 `stock`、`picks`，或用 `rest Run`。把原脚本支持的参数放在 `-Options` 里，参数名写全。`Action` 放在工具名后，`Workers` 由入口管理。不想启动游戏宿主时，可运行 `.\tools\test_quiet.ps1` 测试参数转发、子进程限制和异常退出后的恢复。

### 两台电脑分担独立复验和单次干预实验

甲可以复跑[三份战斗权重的独立复验](ACTS-CONFIRM.md)。乙可以复跑[选路和休息处的单次干预训练](ACTS-CHOICE.md)。两项采用独立种子和独立目录，不能合并成功率。每台电脑最多开启一个低优先级宿主。运行前先确认同一 Git 提交、本机游戏版本和宿主清单。

复验的三份权重必须按批次相互核对。乙若只想跑新菜单模型的测试，可等公开的训练权重与部署登记同步后，直接从 `tools/act_choice.py model` 开始。比对两台机器时，以开局索引、模型、公开计数及轨迹摘要为准，保留各自的计时。不要把游戏文件或逐步原始记录上传。

## 先统一版本

只看发布结果时，两台电脑都可以运行 `python -B -S .\tools\release_check.py`。它逐个核对 A10 权重、训练统计、两席回执和已发布的逐种子分数，不依赖游戏或 PyTorch。若要观察具体操作，完成安装后再按[自选种子复盘](PLAY.md)运行。

两边分别执行并对照 Git 提交、规则指纹和两份 QA 轨迹。用户目录、构建时间、本地发行目录摘要可能不同。只要更换了游戏版本、词表、协议、补丁或模型，就要另开实验。机器之间优先使用相同的 CPU 依赖和并行数。

```powershell
git rev-parse HEAD
.\tools\check.ps1
.\tools\setup.ps1 -Game "D:\SteamLibrary\steamapps\common\Slay the Spire 2"
.\tools\duo.ps1 QA -Workers 1
.\tools\duo.ps1 LearnQA
.\tools\duo.ps1 Smoke -Workers 1
Get-ChildItem .local\qa-*\proof.json | ForEach-Object { Get-Content -Raw $_.FullName }
```

安装脚本先检查 `sts2.dll`，只接受固定规则版本 0.115.0。在本地独立目录构建 SpireNet，保留已有游戏目录和存档。仓库不含游戏、游戏素材、宿主发行包或 Steam 账号。本人拥有不同游戏版本时，请在自己合法可用的匹配版本上重做安装检查。不要改哈希跳过检查。

`QA` 会同时检验 Standard 与 Dread、分席可见性、同种子四次采样、致死战前缀、门控初值、价值分布、有限差分、微批梯度和断点恢复。`Smoke` 仅检查训练链路。默认 CPU 单线程推理和更新，`-Workers` 控制并行离线宿主数。有 Visual Studio C++ x64 工具可选用下列本机编译的传输校验加速，模型和奖励不变。

```powershell
.\tools\duo.ps1 Native
.\tools\duo.ps1 Smoke -Fast -Workers 1 -Out .local\fast-smoke
```

## 任务一　并行训练独立重复

先确定谁负责哪个编号。电脑甲、乙用不同的 `-Reps`。9101 至 9103 用于仓库内的预定实验。9104 至 9108 给后续独立复核。两台电脑共享策略架构与初始历史模型，各自训练一个完整副本。每局内两席永远使用同一版本。请保留每个重复的结果，不能把两个独立优化器或其权重逐元素平均。

| 运行 | 电脑甲 | 电脑乙 |
|---|---|---|
| 复现前两个重复 | 9101 | 9102 |
| 新增两个重复 | 9104 | 9105 |
| 电脑甲处理标准强化，电脑乙处理恐惧 | 甲先交付同一编号的 `full` EMA | 乙校验后从该 EMA 开始 |

电脑甲的快速起步先跑 4 个批次。检查 `.local\runs\train\act1-9104\completed-000.json` 的原生计数和内存，再继续。电脑乙将下列 9104 全部换为 9105。

```powershell
.\tools\duo.ps1 Train -Arms act1 -Reps 9104 -Workers 2 -Until 4
.\tools\duo.ps1 Audit -Models act1-9104
.\tools\duo.ps1 Train -Arms act1,full -Reps 9104 -Workers 2
.\tools\duo.ps1 Audit -Models act1-9104,full-9104 -Result .local\verified-9104.json
.\tools\duo.ps1 Dev -Models prior,act1-9104,full-9104 -Workers 1
```

`Audit` 只读已提交的区块，可以和训练同时进行。它会核对每局的原生成绩、模型版本、初始状态、分组、操作归属、重试前缀和累计有效动作数。`False` 表示训练还没有产生最终权重，`True` 表示该阶段完整。导入的精简权重不带原始轨迹，只能在训练端执行这项核验。

每 4 批提交一次完整进度，Smoke 每 2 批一次。重新运行同一条命令会校验并恢复上个完整进度。若上次意外中断，未提交的区块留作排错，重跑该区块。请不要同时启动两个进程写同一个实验目录和编号。换配置或切换代码版本请用新 `-Out`，例如 `-Out .local\study2`，之后所有命令带相同参数。

### 查看本机进度

在另一个 PowerShell 终端中执行以下任一条命令，目录取实际使用的 `-Out`。只读取已完整提交的批次，不加载优化器、不启动游戏、不写入实验目录。

```powershell
python -B -S .\tools\progress.py .local\pair
python -B -S .\tools\progress.py .local\runs
python -B -S .\tools\progress.py .local\stock
python -B -S .\tools\progress.py .local\picks --json
python -B -S .\tools\progress.py .local\rest
```

显示的剩余分钟按该模型已提交批次的均速估算，独立评测分片只计算本片的工作量。休息处交叉对照仅统计局数和决策数。正在处理的批次尚未计入，崩溃后也可能留下完整的旧记录。要判断进程是否还在运行，请看原终端。两人可互发这个简短快照核对分工，正式合并仍需用 `send` 目录下的评分文件。

## 任务二　传一个模型，分头验证

电脑甲在训练完成后导出一个模型。

```powershell
.\tools\duo.ps1 Export -Models full-9104
```

把 `.local\runs\share\full-9104` 里的 `final.json` 和 `final-ema.pt` 交给乙，其他文件不需要传。另行告知终端打印的 SHA-256。只交换可信来源的权重。SHA-256 用来核对文件一致性，无法证明发送者身份。乙把该文件夹放到 `.local\inbox\full-9104` 后执行下面命令，替换占位字符串。已导入的 EMA 可用于评估或初始化下个阶段，同阶段断点续训需要原机有完整状态。

```powershell
.\tools\duo.ps1 Accept -Models full-9104 -Folder .local\inbox -Sha256 "甲提供的64位摘要"
```

随后甲执行第一行，乙执行第二行。若只想验证两台电脑能否配合，两台均将模型改为 `prior`，无需先训练或传权重。

```powershell
.\tools\duo.ps1 Dev -Models full-9104 -Mode Standard -Part 0 -Parts 2 -Workers 1
.\tools\duo.ps1 Dev -Models full-9104 -Mode Standard -Part 1 -Parts 2 -Workers 1
```

各自会打印 `SHARD` 和一个 JSON 路径。每两个相邻种子分配到同一台电脑，平衡先行动的席位。不要把某个角色、某场战斗或同一局的中途轨迹拆给另一台。甲把自己的文件和乙发来的文件放在同一文件夹，例如 `.local\inbox`，按下例汇总。

```powershell
$a = ".local\inbox\full-9104-Standard-dev-00-of-02.json"
$b = ".local\inbox\full-9104-Standard-dev-01-of-02.json"
.\tools\duo.ps1 Merge -Inputs $a,$b -Result .local\combined-9104.json
(Get-Content -Raw .local\combined-9104.json | ConvertFrom-Json).report
```

汇总只读取 JSON。验证模型和代码指纹、宿主规则、模式、难度、角色、先手、种子分区、独立队局数、原生决策总数、终局状态和异常计数。摘要用于发现差错，不能代替两边保留原始日志。`-Parts 1` 的完整评测自动产生 `scores.json`。两台电脑分别训练的模型可在同一批开发种子上做配对差分，不能合并成同一个模型的成绩。

要比较两个不同模型，给出两份完整 `scores.json` 或分片合并结果，以第二份减第一份。仅在同模式、同版本、同一批种子内比较。脚本会重新核对每个来源分片并按种子配对，给出 5,000 次重采样的差值区间。两个模型均未通关时，差值全为零不能证明两者能力相同。

```powershell
$a = ".local\runs\eval\dev\Standard\prior\scores.json"
$b = ".local\runs\eval\dev\Standard\full-9104\scores.json"
.\tools\duo.ps1 Compare -Inputs $a,$b -Result .local\delta-9104.json
```

同一策略如果既有整份单机成绩，又有两机合并成绩，可核对每个种子的完整轨迹摘要、先手、步数和结局。该检查要求模型权重和推理设置相同。两份输出即使胜率相同也可能有动作差异，遇到差异会保留记录并返回失败。

```powershell
.\tools\duo.ps1 Reproduce -Inputs $b,.local\combined-9104.json -Result .local\reproduce-9104.json
```

若甲乙分别训练了 9104 和 9105，可把双方的四个完整开发成绩另存为对应模型名，放到 `.local\inbox`。只交换小型 JSON 即可，文件顺序任意。下面的命令计算从第一幕课程到整局训练的平均变化。同时保留每个重复各自的变化，独立游戏种子仍为 128 个。

```powershell
$left = ".local\inbox\act1-9104.json", ".local\inbox\act1-9105.json"
$right = ".local\inbox\full-9104.json", ".local\inbox\full-9105.json"
.\tools\duo.ps1 Replicas -BaseScores $left -TreatmentScores $right -Result .local\change-both.json
```

可以把 `-BaseScores` 换成一份共同的 `prior` 成绩。每侧必须使用同一种训练配置，不允许重复编号、漏掉一侧的对应模型、混入不同难度或将两种算法当成独立重复。区间只反映评测种子的不确定性。

若两台电脑的 `git rev-parse HEAD` 不同，先保存自己的修改，再同步到相同的实验提交。已有可用镜像或代理时可按所在网络配置。只有当前机器的 Git 代理已经失效且允许直连时，才用 `git -c http.proxy= -c http.https://github.com.proxy= pull --ff-only` 对此次命令临时禁用代理。

## 任务三　逐项比较和迁移

从同一编号的 `full` 最终 EMA 启动，所有组都重新初始化独立团队价值网络和优化器。每组用相同的训练预算和预先指定的采样流。额外重试单独报告。下面以 9104 为例，甲乙可按行拆分。

```powershell
.\tools\duo.ps1 Train -Arms plain,gate,gauss,decouple,higher -Reps 9104
.\tools\duo.ps1 Train -Arms crn0,rloo,retry0,sil -Reps 9104
.\tools\duo.ps1 Train -Arms dread,mixed -Reps 9104 -Workers 2
.\tools\duo.ps1 Dev -Models full-9104,dread-9104,mixed-9104 -Mode Dread
.\tools\duo.ps1 Dev -Models full-9104,dread-9104,mixed-9104 -Mode Standard
```

| 对照组 → 实验组 | 实际改变 |
|---|---|
| `prior` → `act1` | 从前两战历史模型出发，训练 384 局，进入第二幕计第一幕达标。仍跑到原生终局，第二幕后不参与该阶段更新 |
| `prior` → `pure` | 同样 384 局，仅整局胜负。批内全败且无其他目标时不更新策略 |
| `act1` → `full` | 继续 480 局，目标改为原生整局通关，同时保留逐步降权的辅助项 |
| `plain` → `gate` | 战斗注意力在输出投影前逐头、投影后逐通道加门，初值恒等 |
| `plain` → `gauss` | 三个团队价值标量改为各 101 箱，HL-Gauss，标准差 0.75 个箱宽 |
| `plain` → `decouple` → `higher` | 使用滞后一版的采样策略与截断权重，再单独将上裁剪从 0.20 改为 0.28 |
| `crn0` → `rloo` | 同种子 4 条完整队局，宏观优势的留一项系数 0 → 0.25。若四局同胜负，该项为零 |
| `retry0` → `sil` | 两组同样重试每批最先符合条件的至多三场致死战，各尝试两次。只有 SIL 组从同一场获胜片段学习 |
| `dread` → `mixed` | 每批 12 局恐惧改为 8 局恐惧和 4 局标准。需要至少两个宿主，分模式报告 |

标准 A10 与恐惧 A10 计分独立。开发集各 128 个种子，测试集各 256 个种子。完整实验的测试名额预定给编号 9101。所有五个文件就位时先统一锁定，再分别运行。后续开发不要把这些公开种子当作新的盲测集。

```powershell
.\tools\duo.ps1 Lock
.\tools\duo.ps1 Test -Models prior,act1-9101,full-9101,dread-9101,mixed-9101 -Mode Standard
.\tools\duo.ps1 Test -Models prior,full-9101,dread-9101,mixed-9101 -Mode Dread
```

### 核对同种子实验

训练同一对消融时，尽量让两边每个阶段的 `Workers`、库版本和 CPU 设置一致。如果中途调整过并发数，也记录调整发生的批次。`compare_crn.py` 读取两份本地训练记录，按每个种子、采样编号和起始局面逐局对齐，检查每四次采样有没有胜负差异，比较动作、轨迹和推理权重。命令只读训练目录，结果用新文件名。

```powershell
python -B -S .\tools\compare_crn.py --control .local\runs --rep 9104 --result .local\crn-9104.json
```

如果两个实验分开存放，加上 `--treatment` 指向包含 `rloo` 的运行根目录。需要原始训练轨迹，只有推理权重时可直接查阅[本机对照摘要](evidence/crn-original.json)。本机 9101 每组 48 个种子，各独立采样四次，全败使通关留一项恒为零。前 14 批的 168 局完全相同，最后两批有 15 局动作或轨迹不同。对照组四段并发均为 2，实验组从第 5 批起降为 1，最终权重出现差异。不能把差异归因于通关留一奖励。

## 学习检查的预期结果

`LearnQA` 用一个隔离的恐惧模式 QA 种子检查梯度是否真正作用于模型。检查会完整运行原局，按同一前缀重试一次，再做正负对照。此过程不会导出可评测的策略。可对照 [实测 JSON](evidence/learn-qa.json)。

1. 原局第三战全灭。重试赢下第三战，两局最终都没有通关。拒绝篡改前缀，重复来源只记一次。
2. 只有恒定失败标签、关闭辅助项时，策略更新为 0。两次 PPO 更新使用相同主样本，其中一份加入获胜片段。战斗参数出现差异，菜单和团队价值参数差异均为 0。
3. 在 33 个可选动作上单独做拟合检查。平均负对数似然从 1.350 降至 1.141，最初 24 次更新的降幅没有达到 20%。将训练拉长到 128 次仍采用同一标准，最终为 0.362。该结果只确认这批数据可以被学习，泛化能力见独立种子上的 `retry0` 与 `sil` 对照。

## 核验一次完整的本地实验

已有本机整组数据时可以复核原生计数和贪心推理记录。下面的 `Diagnose` 要求 `full-9101` 已在同一台电脑跑完 128 个开发种子。它会读取每批原始记录，比对操作数、席位、难度、敌人、结束原因与采样摘要。输出文件和报告目录使用新名字。

```powershell
.\tools\duo.ps1 Diagnose -Models full-9101 -Mode Standard -Split dev -Result .local\full-diagnostics.json
.\tools\duo.ps1 Report -Partial -Folder .local\report-first
.\tools\duo.ps1 VerifyReport -Folder .local\report-first
```

`Report -Partial` 只收入本机完整结束的分支和评测，至少需要一份完整训练与一份整组评测。`Report` 去掉 `-Partial` 后会要求 18 个训练分支、23 组开发评测与 9 组留出评测全部齐备。两者都只适用于 `plan_duo.json` 中本轮 9101 至 9103 的本地计划。用 `-Out` 指定包含 `schedule.json` 的本机运行目录，`-Folder` 是生成的报告目录。打开 `index.html` 查看模型、分模式曲线、第四战和局部指标的配对差。同一行的主采样局数和额外重试分开列出。

`VerifyReport` 无需游戏或 PyTorch，能从 `scores` 重算主要指标、配对区间并核对文件摘要。它无法从简表恢复每帧操作或证明一台远程电脑的运行经过。两人各有一半或只交换模型时，用前文 `Merge` 和 `Compare` 合并逐种子成绩即可，分机成绩不强行补齐成本和行为字段。

## 读结果和协作提交

- 主指标是从正常新局到 `WIN` 的团队通关率。两席共用一次团队结果。进入第二幕、战胜第四战、打赢至少一场精英、平均与最远楼层只表示局部进展。没有通关样本时仍给分母和区间。
- 训练使用采样，正式评测每个种子只做一次贪心推理。辅助目标来自已发生的伤害、消除的防御缺口、实际掉血、战斗结束血量、进度和资源变化。只训练时使用，同样不能保证提升通关率。
- 同一主机的 `Workers` 增多时可能遇到内存不足。先降到 1，混训至少为 2。基础实现为 CPU，显卡全局显存占用不能解释为本程序的显存。看到 `abort`、`cap`、`unmapped`、重复种子或轨迹校验失败就隔离该次结果。
- 同伴可以 Fork、建分支、提交代码或脱敏汇总，再发起拉取请求。先用 `git status --short` 和 `git diff --cached --stat` 核对。不要将 `.local`、`host`、`.env`、游戏文件、Steam ID、机器路径、令牌、完整训练记录或中间状态推送到公开仓库。
- 真双客户端联机需要两位知情参与者、真实客户端、合法解锁和受控私有房间。离线双席、两台训练电脑、通信协议回环均不能证明真联机已经通过。

详细参数见 [实验配置](../training/sts2-duo/route/plan_duo.json)、[策略输入](../training/sts2-duo/route/shared_duo.py)、[信用分配](../training/sts2-duo/route/signal_duo.py)、[训练器](../training/sts2-duo/route/trainer_duo.py) 和 [评测规则](../skills/sts2-duo-rl/references/evaluation.md)。
