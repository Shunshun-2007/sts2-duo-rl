# 双静默猎手怎样更稳定地过第一幕

本实验限定游戏 0.115.0、标准 A10、双静默猎手和本机无头协议回环。用真实开局衡量第一幕通过率。训练时重复同一个首领只用于学习，不能算作多次独立过关。

## 训练库中第一次打进第二幕

修复后合并策略采集了 1,024 个训练开局，累计 356,787 次受理决策，单宿主约每秒 212 次。696 局至少赢下四场，159 局击败过精英，104 局打到第一幕首领，1 局通过第一幕。0 局整局通关。32 个批次均通过宿主计数核对。[训练集摘要](../models/acts-v2/bank.json)用于定位训练起点，正式成绩另用留出种子。

索引 969，种子 `58AK3SVUXQF4`。第 16 层两名猎手带着 51 和 70 点血进场，14 回合后还剩 5 和 7 点，击败第一幕首领。进入第二幕后连赢三场。第 25 层战斗结束时只剩 1 和 3 点血，随后抵达休息处。第 31 层在第二幕首领战的第 9 回合落败。整局一共打赢 9 场，没有击败精英。

在本机完成训练库采集后，可以重建这局中文复盘。将 `$Game` 设为本机游戏安装目录。程序仅从自己的游戏文件中读取对应短名称，生成的离线网页保存在 `.local/acts-v2/stories`。

```powershell
python -B -S tools\act_story.py --split train --index 969 --pck "$Game\SlayTheSpire2.pck"
```

## 如何处理不同对局间的缓存

初版在 9901 首领训练第 7 轮发现训练索引 1195 的开场摘要不一致。复放同一串动作时，如果进程先跑过训练局 1168 至 1194，旧宿主在第 188 至 220 步的 33 帧会漏掉一个显示变量或多出该变量，连带后续行的位置也改变。原因是「缩小」既有计数型实例，也有单次型实例。只以状态名称缓存显示字段，会把之前某一局的字段选择带进当前局。

在独立目录创建的宿主按当前状态实例确定显示字段，保留原生动作、游戏规则、完整的状态摘要和前缀核验。修复后重新从零跑相同训练种子，一律不把旧批次并入新统计。原版本的首个通用模型和采集摘要留在 [初版归档](../models/acts/)。原始部署继续用于此前的历史实验。

完成 9901 的通用训练后，运行 `.\tools\quiet.ps1 acts Run -Options @{Phase='order';Fast=$true}`，可分别对旧版和修复版做冷启动、先跑 27 局两种检查。每次都把第 1195 号训练局打到结算，并核对每帧观察及全部原生操作。[对照记录](evidence/acts-order.json)只含计数和摘要。

### 修复后有没有改变打牌

逐局重新采集的 1,024 个训练开局中，54 局的全程观察摘要发生变化，5,408 个战斗开场中有 136 个前缀摘要变化。两次采集的 356,787 个操作、座次、合法候选数量、战斗记录、菜单选择和最终战果逐项相同。若本机保留两个版本的原始目录，运行 `python -B -S tools\act_migration.py --phase bank` 可重算。此比较不会将两个版本的成绩合并，训练仍然要求当前版本内的回放摘要完全一致。

又按完全相同的顺序重跑了 9901 通用训练 576 局、首领训练最初 48 次尝试。两个版本都已提交的这部分共有 221,113 次操作，动作和战斗结果仍逐项相同。通用训练最终的 1,126 个参数也完全一致。之前中断的第 7 轮已在修复版通过，训练索引 1195 的三次尝试都逐步验证了前面 435 次操作。可查看[两版配对结果](evidence/acts-migration.json)和[重训的数值权重](../models/acts-v2/9901/climb/final.json)。

## 合并方法

两席使用同一个 `full-9101`，各自只看当席投影。对当前合法候选计算一次基础分数，再应用已训练好的局部修正。

| 开关 | 权重 | 作用范围 |
|---|---|---|
| 药水 | `convert-9701` | 使用、丢弃、领取、购买药水 |
| 选牌 | `within-9801` | 本席战后卡牌奖励的拿牌与跳过 |
| 合并 | 两者同时启用 | 同一决策最多命中以上一类，其余分数保持原样 |

取各方法第一条训练流，避免跨流挑最高分。动作仍由网络单步出分，双席各自作答。局面恢复、同局重复、搜索和代买代选都不参与正式推理。训练、开发、测试各自隔离，预留容量分别为 8192、256、640 个全新种子，实际完成量按阶段报告。[种子和版本登记](evidence/acts-panel-v2.json)可用标准库重算。

## 先跑两局自检

按 [协作手册](COOP.md) 完成机器准备。在 PowerShell 7 的仓库根目录执行下列命令。已有本机宿主和权重时可跳过对应步骤。没有本地校验加速库时可去掉 `Fast=$true`。

```powershell
python -B -S tools\act_base.py verify
.\tools\duo.ps1 Published -Models full-9101 -Out .local\published
.\tools\duo.ps1 Native
.\tools\act_build.ps1 -Game $Game
.\tools\quiet.ps1 acts Run -Options @{Phase='smoke';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='bank';Count=1024;Fast=$true}
```

`bank` 阶段从训练集索引 0 开始，每 32 局一个完整批次。`Count` 是累计数量。每局都从标准开局打到自然胜负。程序核对每次行动回执、进入战斗的状态摘要、药水库存变化和宿主计数器。验证后才写入完成标记。原始局面和本机路径留在 `.local\acts-v2` 下。

为降低负载，入口只开一个宿主，使用空闲优先级、至多两个逻辑处理器、单线程 CPU 推理。可追加 `-CpuIndex 3` 限为一个允许的处理器。每批前可用物理内存不足 768 MiB 时等待。需在批次间停止时创建 `.local\acts-v2\STOP` 文件。移除自己创建的该文件，重跑相同命令会逐批校验并续接，未完成批次保留供排查。

## 三段训练

新一轮数值权重保存在 [models/acts-v2](../models/acts-v2/)。发布通用战斗权重后，复制命令 `.\tools\quiet.ps1 acts Run -Options @{Phase='dev';Models='G-9901';Size=128;Published=$true;Fast=$true}` 可以直接使用公开的第一份通用评分器。仍需本机已准备好的 `full-9101`、游戏和宿主。

每段只更新一份两席共用的战斗评分器。基础 Transformer、药水头和选牌头始终冻结。评分器有 1024 个卡牌偏置和 102 个公开特征系数，初值为零。它读取当前席的可见费用、卡面数值、生命、格挡、公开意图、状态和敌人血量等。没有固定出牌顺序。只有当前战斗中可打出的牌获得增量分数，药水、结束回合等仍在同一个合法候选集内竞争。

| 阶段 | 训练来源 | 每次更新 | 更新次数 | 部署时的作用 |
|---|---|---:|---:|---|
| 通用战斗 G | 每条训练流另开 576 局，在第一幕首领前探索 | 12 个种子 | 48 | 第一幕及第二幕头两场 |
| 首领 B | 从合并基线和本次通用训练中找出第一幕首领开战记录 | 4 个种子，各 3 次 | 56 | 仅替换第一幕首领的 G |
| 第二幕 E | 从以上训练局和补充开局中找出自然到达的第二幕首战 | 最多 3 个种子，各 4 次 | 24 | 仅替换第二幕头两场的 G |

B 和 E 都从 G 的最终指数移动平均权重开始。每个种子在同一轮只使用一个开战状态。跨轮允许重复。补充开局使用 G 和 B 贪心推理，从 128 局开始。所有训练来源合计仍没有第二幕战斗时，每次再加 128 局，最多 1024 局。如果仍无样本就停止并报告缺口。不会借用开发和测试样本。

### 一次失败如何产生学习信号

1. 从正常开局重放训练记录中的已接受操作。逐帧核对原生动作、座次和可选数量，在目标战开场核对所有前置战斗的摘要、当前合法动作与优先权。分歧会中止整个批次。
2. 只在目标战斗含有可打出的牌且存在选择时采样。两席有独立随机流。目标之外按合并策略的最高分行动，整局走到真实胜负。
3. 回合信用来自敌方总血量的实际变化、双方玩家血量的净变化和战斗结算。另算整场战斗和后续进度。单独的团队价值模型使用此前批次的公开状态做岭回归。B 和 E 再与同一开场其余尝试的平均结果比较，每次尝试都参与学习。
4. 用带上下界裁剪和 KL 检查的 PPO 更新评分器，更新后保存移动平均。每四次更新核对宿主计数和所有回执，保存数值断点。[完整登记](evidence/acts-training-v2.json)包含训练流、分组和代码摘要。

### 复现训练

```powershell
.\.local\venv\Scripts\python.exe -B tools\test_act_learning.py
.\tools\quiet.ps1 acts Run -Options @{Phase='qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='climb';Reps=9901;Until=4;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='train';Reps=9901;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='audit';Reps=9901;Fast=$true}
```

`qa` 独立验证零初始化、完整前缀、梯度和断点，不产生正式权重。`climb` 及后续训练需要先完成 1024 局 `bank`。`Until` 必须是 4 的倍数，只适用于指定训练阶段。`train` 自动核对并续接以前的阶段。两台电脑可分别指定 `9901` 和 `9902,9903`，不共享本机路径和运行目录。

训练中可在另一个 PowerShell 窗口执行 `python -B -S tools\act_progress.py`。它只读已结束的批次，显示更新进度、来源种子数量、近期成绩和速度，不加载模型，也不会占用模拟器。每完成四轮更新一次进度。

## 同一开场练了多少次

第一条训练流的[首领权重与曲线](../models/acts-v2/9901/boss/final.json)由 198 个候选开场中实际抽到的 135 个开场训练得到。共 672 次尝试，47 胜集中在 10 个种子上。同一开场每组三次，一共 224 组，只有 9 组既有胜也有败。若只比较同组胜负，其余 215 组无法给出相对高低。开场、回合损益和后续进度的统计口径见上文。

用 `python -B -S tools\act_exposure.py --reps 9901 --goals boss` 可从[分组记录](../models/acts-v2/9901/boss/exposure.json)核对种子数、确切前缀数、每轮胜场和轨迹摘要。这些重试全部属于训练。

9901 的[第二幕训练](../models/acts-v2/9901/early/final.json)有 12 个来源种子和 50 个可用开场。实际抽到全部 12 个种子、36 个开场。288 次首战均获胜，263 次继续打赢第二场。每组四次尝试的首战结果完全相同。与之前的战斗策略相比是否有提升，只看相同留出开场下的配对成绩。下载这条流的数值权重后，可以执行下方两条命令复核。

```powershell
python -B -S tools\act_proof.py --reps 9901
python -B -S tools\act_exposure.py --reps 9901
```

## 怎么看结果

完整留出成绩发布后，下载 `docs/results-acts/index.html` 在本机打开。可以在 20 组策略中自选两组，筛出同种子下只有一组过幕的记录，按最高层或楼层差排序。检索框支持种子片段，也可输入 `#` 加测试索引。页面完全离线。报告与逐局成绩保留后运行 `python -B -S tools\act_board.py` 可核对文件。

以所有新开局为分母，分别记录到达第一幕首领、进入第二幕、在第二幕至少赢一战和至少赢两战的局数。单独列出已经到达首领的队伍有多少打赢，进入第二幕后有多少实际遇到战斗。低到达率会限制整体通过率。重复训练、开发集筛选和正式整局成绩分开报告。

### 第一条训练流的开发对照

在[第一批开发对照](results-acts-dev/first.md)的 128 个新开局里，合并策略 15 局见到第一幕首领，通用战斗训练后有 28 局。两者都没有过幕。在 28 个完全相同的首领开局里切换到专门训练的首领权重，全部 28 局的动作轨迹都发生了变化，仍然没有击败首领。双方都有剩余血量读数的 25 局中，13 局敌方残血变少，12 局变多，平均多剩 2.56 点。第二幕没有可比较样本。正式成绩使用另一个分区。

### 配对消融

`base`、`potion`、`card` 和 `merged` 分别为无修正、仅药水、仅选牌和两者合并。`G-9901`、`B-9901`、`E-9901` 依次启用通用、首领、第二幕专用评分器。每一步保留前面的改进，仅替换指定阶段的评分器。其余训练流将末尾的编号换成 `9902` 或 `9903`。

```powershell
python -B -S tools\test_act_scores.py
.\tools\quiet.ps1 acts Run -Options @{Phase='dev';Size=128;Models=@('merged','G-9901','B-9901','E-9901');Fast=$true}
```

开发集可以用于选方案。正式测试必须先有独立的模型与样本量登记，使用已发布的数值权重。每局只跑一次，核对每次宿主回执和基础策略调用总数。先比较所有开局，再比较完全相同的开战状态。若换首领头导致首领前有任何偏差，或换第二幕头导致第一幕有任何偏差，整组配对会被拒绝。没到目标战斗的队伍也必须保留，完整轨迹摘要应逐局相同。

首领残血是一项辅助诊断。仅当一对模型都能读到终局信息时比较。胜局记 0，败局看最后一个已接受动作之前所有存活敌人的可见生命总和，包括召唤物。它不能代替实际击败首领的局数。

### 补充消融　改变第一幕选路

原来的四种开关和三条 G、B、E 训练流都保留。额外运行四组策略，沿用主实验的留出种子和正式样本量。`M` 在合并策略上启用选路，`P-9901` 至 `P-9903` 在对应的 E 上启用选路。比较 P 与 E 时，唯一改变的是第一幕同一席在多个合法路线间的排序。`L-9901` 只看眼前节点，仅作开发诊断。

1. 只使用修复后合并策略的 1,024 个训练开局。按两席投票与实际到达位置配对，只给实际走到的房间算一次回报。问号始终按问号训练，不能提前利用它后来解析成的敌人或事件。
2. 训练目标为能否活到下次投票、两人血量变化除以 140、能否到达首领三者之和，另加两倍的第一幕通过标记。每个实际到访的非首领房间产生一条记录。按整局分四折，比较只看公开血量和楼层、再加公开节点类型时的预测误差。用全部训练记录拟合最终的岭回归。房间选择可能有偏，预测误差不能直接当作胜率提升。
3. 评分器根据公开血量和地图，分别对当前、下一层和下两层已显示的可达节点类型计算平均分，权重为 1、0.85 和 0.72。只给本席合法路线重排，不改变最高路线分数与药水分数。没有额外运行游戏、搜索牌序或查看未来房间。
4. M 和 P 的评测从正常开局重新打到自然胜负，四个原始对照来自主实验，结果单独保存。换路线后打到首领的队伍可能不同，主要看全开局的通过率。

`path-fit` 只需本机已核验的 `bank/summary.json` 和完整训练记录。复用已发布权重时可跳过拟合，在 `path-dev` 加上 `Published=$true`。正式测试须等路线模型、主实验和补充登记均已发布。

```powershell
python -B -S tools\test_act_path.py
.\tools\quiet.ps1 acts Run -Options @{Phase='path-fit'}
.\tools\quiet.ps1 acts Run -Options @{Phase='path-dev';Models=@('L-9901','P-9901','M');Size=128;Fast=$true}
python -B -S tools\act_path_eval.py verify
.\tools\quiet.ps1 acts Run -Options @{Phase='path-test';Fast=$true}
python -B -S tools\act_path_report.py
```

### 路线训练记录

[路线权重与训练统计](../models/acts-v2/path.json)包含 8,678 次实际到访，按队局分组的四折预测均方误差从 0.4129 下降到 0.2301。只在训练库上增加房间类型后，能更准确地估计这项综合回报。要判断是否更常进入第二幕，仍需整局配对消融。用 `python -B -S tools\act_path_eval.py verify` 可以不加载游戏重算全部回归系数。

### 相同开发开局的三种走法

先看[逐项干预核对和操作统计](results-acts-dev/audit/README.md)。首领策略在 28 个开场改变了动作，另外 100 局的完整轨迹均未改变。P-9901 相对 E-9901 有 126 局首先在路线投票上分歧，余下 2 局完全一致。该表还记录了每席操作数、可升级时的选择、首领入场资源、用药和 P50、P95、P99 延迟。使用 `python -B -S tools\act_audit.py --pilot` 可从公开记录复算总数。本机持有完整运行目录时可再加 `--export .local\acts-v2` 重做动作核对。

[七组开发对照](results-acts-dev/path.md)中，给 E-9901 增加选路得到的 P-9901 有 68 局见首领，4 局过幕，4 局都赢下第二幕前两战。只加选路的 M 有 45 局见首领，3 局过幕，1 局赢下第二幕前两战。两种方法的过幕数仅差 1 局，仍需独立评测。

以开发集索引 67、种子 `SSK0LM7V73AE` 为例。E-9901 在第 8 层普通战落败。M 在第 16 层用 8 回合打赢首领，队伍还剩 2、8 点血，最后走到 21 层。P-9901 的两名猎手以满血进入首领战，11 回合后剩 7、8 点血，止步第 29 层精英战。该例按 P-9901 走得最远挑选，不代表平均成绩。做过本机开发评测后，可以生成按楼层展开的中文复盘。

```powershell
foreach ($Model in @('E-9901','M','P-9901')) {
    python -B -S tools\act_story.py --split dev --size 128 --key $Model --index 67 --pck "$Game\SlayTheSpire2.pck"
}
```

### 换路线后继续训练

先固定第一条训练流 `P-9901`，不以开发分数选初始权重。让它沿新路线练习，在[单独登记](evidence/acts-continue.json)的训练索引 6144 至 7679 上再开 1,536 局。三段都从各自的已训练参数出发，重置优化器和价值回归。药水、选牌和选路在续训中始终冻结。

| 实验组 | 相对上一组的改动 | 续训数据 |
|---|---|---|
| `P-9901` | 参照策略 | 已完成的三段训练与路线拟合 |
| `long-G` | 只加练首领前的战斗 | 128 轮，每轮 12 个新开局 |
| `long-B` | 换用加练后的首领策略 | 上述开局里的第一幕首领，128 轮，每轮最多 4 个种子各 3 次 |
| `long-E` | 换用加练后的第二幕策略 | 前两段成功到达的第二幕开场，64 轮，每轮最多 3 个种子各 4 次 |

每次只训练目标范围，非目标阶段沿用原来冻结的 P 策略。正式测试依次叠加各阶段的最终权重，检查替换首领或第二幕策略之前所有观察和操作是否一致。这是单独一次续训，不能当成三条流都复现过。补充评测仍用主实验的配对种子。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='long-train';Until=4;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='long-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='long-train';VerifyOnly=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='long-dev';Size=128;Fast=$true}
```

以上训练用同一个本机输出目录中的 9901 和路线模型。下载已发布的续训权重后，`python -B -S tools\act_continue.py verify` 可单独核对，`long-dev` 可加 `Published=$true`。正式登记后用 `long-test` 复现三组成绩。

### 追加消融　第一幕首领前的选牌与整备

[整备训练登记](evidence/acts-ready.json)预留了 768 个独立训练种子。原生 QA 已核对两组开局的零初始化结果和冻结参照，轨迹均一致。8 次 QA 尝试中共受理 3,894 次操作，参与更新的 166 次菜单操作中，甲贡献 81 次，乙贡献 85 次。更新前重算分数与行为记录最大差为 0。QA 权重不参与正式训练。

在首批 B-9901 的开发记录中，休息处有 322 次可升级的选择，全部选择自疗，其中 23 次没有增加自身血量。28 个首领开场中，双人合计平均还留有约 285 金币。这些现象不能直接说明应该买什么或什么时候升级。为检验战前决策的影响，单独进行整备实验。

固定 `long-E` 的全部参数。增加一组两席共享的 5,627 个数值参数，只在第一幕首领前、基础策略本来要在该类菜单中操作时，重排可选项。可用特征有公开血量、自己的牌组、卡牌文字、价格和剩余金币等。保留本席的用药和弃药决策，保持事件、路线、首领战和后续战斗策略不变。没有加入优先购买、必选卡、满血禁休息等规则。

每轮使用 8 个没有参与过前面训练的新种子。每个种子从正常开局运行 4 次，其中 1 次使用冻结参照，3 次只在指定菜单采样。每条采样轨迹的团队回报减去同种子另外三条轨迹的均值，作为该队菜单动作的相对收益。最主要的单项奖励为进入第二幕，另考虑过层、首领战进度与后续存活。进度仅采用当前可见的敌方总血量，可能受增援、回血和多阶段机制影响，不能替代实际胜负。96 轮后保留最后的 EMA。

| 部署组 | 奖励选牌与跳过 | 休息处与商店 |
|---|---|---|
| `long-E` | 原策略 | 原策略 |
| `ready-deck` | 新策略 | 原策略 |
| `ready-camp` | 原策略 | 新策略 |
| `ready-both` | 新策略 | 新策略 |

训练与测试分开登记。只用非评测种子做 `ready-qa`，检查零初始化和对照轨迹完全一致、采样动作合法以及一次更新可恢复。它只依赖已有的 P-9901。正式训练需要本机的续训结果，或加 `Published=$true` 读取已发布的模型。请依次执行，勿与其他训练共用宿主。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='ready-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='ready-train';Until=1;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='ready-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='ready-train';VerifyOnly=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='ready-dev';Size=128;Fast=$true}
```

只在整备测试登记、模型和结果发布后运行 `ready-test` 或 `python -B -S tools\act_prep_report.py`。使用与其他组完全相同的测试开局，报告关闭选牌、关闭整备、同时开启相对全部关闭的变化和交互效应。新实验不参与最初三条训练流的平均值。

在[整备开发集](results-acts-dev/ready.md)的 128 个相同开局上，原策略有 7 局进入第二幕。只换选牌后有 23 局，其中原先能过的 7 局全部保留。只改休息处和商店有 8 局，同时改两项也有 23 局。两种 23 局的方案各有 2 个对方未过的种子。判断泛化需要独立留出评测。

### 训练回执的顺序核对

自模仿首次训练的第一个批次包含 4 个种子，每个种子 8 次，共 16,201 次操作。宿主正常结束后，采集器按种子索引及尝试编号排序。原程序按任务提交顺序连接回执，遇到乱序时触发 `bad training game` 并中止。没有写入完成批次、更新参数或计入评测。

修正后按两个字段唯一匹配，恢复原任务顺序。缺失、重复、跨分区或种子不一致时拒收。对每条轨迹仍逐项核对开场、动作和原生回执。运行 `python -B -S tools/test_act_batch.py` 可检查 32 条乱序记录和 8 种错误。第一批从头运行。

旧版[自模仿](evidence/acts-rescue.json)、[成对扰动](evidence/acts-mirror.json)、[血量修正](evidence/acts-visible.json)仍保留。成对扰动会遇到同类乱序，血量修正引用同一个训练记录读取模块。三个实验都在任何参数更新前另行登记。新版核对旧版摘要，限定可修改的源码清单，逐项验证训练设置、种子、抽样、评分和比较方案不变。

### 追加消融　从打输了的战斗中学习

[自模仿训练登记](evidence/acts-rescue-v2.json)给出了采样温度、来源、目标和更新上限。原生 QA 复现了 8 次同一开场，每次严格重放前 459 步，再独立采样。8 次都没打赢，示范数和梯度更新数因此均为 0。另用合成输入测试了胜场筛选、按种子等权、正向更新和错误回执拒绝。

一场队伍已经输掉的战斗，换一套出牌顺序能否打赢？这个问题只用训练记录来研究。门槛是原生结算确认为团队死亡，最后一战恰好是第一幕首领或第二幕头两场之一。

1. 从整备训练中取真实败局。第二幕也使用三条原训练流及续训的第二幕战斗记录。每个阶段、每个种子只取一个致死开场。首领最多 448 个开场，前半名额按失败时可见的敌方剩余生命从低到高排列，余下按固定散列顺序取样。第二幕最多 64 个。
2. 从正常开局复现全部操作，包括死亡前已经打赢的第二幕首战。进入目标战时核对完整前缀、当前合法动作与两席执行顺序。同一开场采用八组独立采样流，只在该战可出牌的决策上采样。战后继续到自然终局，统计包括前缀在内的全部操作。
3. 只有确实赢下原致死战时才保留该场的示范。每个种子最多两场，选择不取决于后面又走了几层。对各个种子等权，再在种子内对示范等权，最后在一场示范内对受理动作等权。使用梯度受限的负对数似然与 KL 约束，最多更新 12 次。没有合格示范就沿用原参数并记录零次更新。
4. 固定两套战前准备方式。以 `long-E` 为参照依次换成 `sil-B` 和 `sil-E`。以 `ready-both` 为参照依次换成 `ready-sil-B` 和 `ready-sil-E`。前一次只替换首领，后一次再替换第二幕前两场。推理时没有重试、挑局和搜索。两套结果单列。

测试程序 `rescue-qa` 使用专用 QA 种子和已发布的第一条完整训练流，与训练和留出分开。自模仿的实际训练要求本机具备与已发布权重对应的整备及第二幕训练原始记录。只复现冻结模型的评测不需要这些记录。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='rescue-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='rescue-train';Until=1;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='rescue-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='rescue-train';VerifyOnly=$true;Fast=$true}
```

训练权重发布后才能用 `rescue-dev` 在开发集复查。独立评测登记后才能运行 `rescue-test`。训练中已有明确记录的死亡会被刻意重复，不能据此推断新局胜率。

[示范来源](ACTS-DEMONSTRATIONS.md)中有 448 个首领败局和 64 个第二幕前两战败局。两组中分别有 55 和 37 个开场至少赢回一次，得到 91 和 69 场示范。首领的 68 个同族神官组合开场均未赢回。第二幕的 69 场示范有 58 场来自地道虫。只反映选出的训练败局。

[开发集消融](results-acts-dev/rescue.md)的 128 个相同开局中，替换原续训模型的首领策略后多过 2 局，同时失去 2 局。替换新整备模型的首领策略后，过幕从 23 局减为 22 局。只替换第二幕策略，在上述两组中分别多了 0 和 1 局第二幕开头连胜。不能由此断定自模仿普遍有利。

运行 `python -B -S tools/act_demonstrations.py` 可复核。该脚本按第一幕首领、第二幕第一战和第二战拆分，检查每个种子八次尝试、胜局中哪些动作能参与训练、保留哪两条示范以及两席各自的训练动作。无胜局也保留记录。生成这些数字时需有原始训练目录，在命令后加 `--export .local\acts-v2`。

### 追加消融　训练时也只取最高分动作

在最初三条训练流的首领战里，同一开场各试三次，672 组中只有 28 组的胜负不完全相同。把随机性放到参数上，能否直接改善正式使用时的贪心表现？另设一组 `mirror-B`，以 `long-E` 为固定参照，不与自模仿叠加。

1. 从 1,536 次续训开局中提取到达首领的所有真实开场，胜局、败局都要。每轮用 16 个不同种子，从普通开局复放到首领。轮内每个种子只有一对尝试。遍历全部来源后，才能在新一轮使用同一个开场。
2. 两位猎手共用 102 个首领战特征系数。从相同参数出发，一局加上扰动向量，另一局减去同一向量。两局都按当前最高分行动。每场仅用一份权重，没有游戏内重试或多模型投票。卡牌偏置、药水、选牌、选路和其他战斗不参与更新。
3. 打赢得 2 分，另加全队剩余生命比例乘以 0.2。打输时，根据最后一个动作前仍可见的敌人总生命，计算相对开场时减少的比例，最低取零。只要一边缺少可见读数，两边都只按胜 2 分、败 0 分比较，保留整对样本。训练只看这场首领战，双方仍继续到全局自然结束。每轮用 16 对分差估计更新方向，执行一次 Adam 更新。只保留第 96 轮的移动平均。
4. 公开文件仅保留复核所需的数值。无需游戏即可重新构造全部扰动方向、重算每轮的两个动量和最终推理权重。原生轨迹和合法动作在本机逐组核对。

`test_act_mirror.py` 使用合成输入检查方向、同分、断点、权重篡改拒绝和 96 轮数值重算。真实开场自检使用独立 QA 种子，依赖 `smoke`。正式训练要有本机的续训原始记录。需要按阶段等登记、模型和成绩发布后，再分别复现训练、推理和统计。

```powershell
python -B -S tools\test_act_mirror.py
.\tools\quiet.ps1 acts Run -Options @{Phase='mirror-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='mirror-train';Until=1;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='mirror-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='mirror-train';VerifyOnly=$true;Fast=$true}
python -B -S tools\act_mirror.py verify
```

[成对训练登记](evidence/acts-mirror-v2.json)在正式训练前记录了初始化方式和比较方法。独立 QA 从同一开场各重放 459 步，两边共 1,171 次受理操作。两份扰动权重一胜一负，说明同一开场的单步贪心行为可以产生不同结果。这两次没有更新正式权重。

### 追加消融　血量暂时不可读时如何算伤害

原训练里，敌方可见总生命为负时，计算伤害进度的函数把它截到零。核查三条基础训练流的第一幕首领原始记录，2,016 次尝试有 30 次在致死动作前记录到不可读的敌方血量，均出现在 `WATERFALL_GIANT`。这只是最后一步的计数，同一战中更早的动作也可能有该情况。这可能抬高局部伤害奖励，不会把实际失败改判成胜利。既有阶段仍保留原来的训练方法及完整记录。

`visible-B` 重做 `long-B` 对应的首领训练，保留相同起点和全部训练开场。唯一区别在整局采样结束后。学习器处理事件副本时，若敌方最小生命或总生命为负，沿用此前最后一次完整可见的总生命。若开场就不可读，该战全程不计敌方血量进度。策略、采样器和胜负判定没有接到修正值。单独检验这一改动时，以 `long-E` 为参照，只替换首领策略。它与 `mirror-B` 分开计分。

以下测试覆盖读数连续缺失、恢复、开场缺失和多目标部分缺失。训练依赖本机的完整续训数据和已公布的续训权重、分组记录。只重跑冻结模型的评测时无需训练数据。

```powershell
.\.local\venv\Scripts\python.exe -B tools\test_act_visible.py
.\tools\quiet.ps1 acts Run -Options @{Phase='visible-train';Until=4;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='visible-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='visible-train';VerifyOnly=$true;Fast=$true}
python -B -S tools\act_visible.py verify
```

[修正组训练登记](evidence/acts-visible-v2.json)将该对照与原先的训练分开。原 `long-B` 的 1,536 次训练尝试中，74 次在落败前的最后一个动作看不到敌方血量。实际需要修正的中途读数由重跑时的学习器单独计数。

### 补充消融　首领前只续训选牌

整备开发集里，`long-E` 和 `ready-deck` 的 128 局有 127 局出现动作差异。逐局检查操作回执，110 局最先改为拿另一张牌，17 局从跳过改为拿牌。这两类分别多过了 14 局和 2 局。新的选牌会改变后面的选择，不能把整局胜负都归于第一张牌。

例如开发索引 120，种子 `K76DK5EKLBXB`。原策略带着 71 和 49 点生命进入仪式兽战，第 11 回合败北。更换选牌后带着 68 和 45 点生命入场，第 15 回合打赢，剩 14 和 1 点生命。随后在第二幕连赢三场，在第 25 层落败。两份策略的首领战评分器相同。

用 `ready-deck` 作固定参照，从其最终平均权重继续训练，另用 768 个训练开局。索引 3200 至 3967 位于第一条训练流未使用的补充采集区。程序核对该流实际只使用了 128 个补充开局。每轮 8 个新开局，各打 1 局贪心参照、3 局只采样卡牌奖励的对照。延用相同回报和同种子基线，重置 Adam。每轮检查休息处和商店参数未改变，96 轮后仅发布最终平均权重。两席独立看牌，共用更新后的权重。比较 `focus-deck` 与 `ready-deck` 的完整开局第一幕通过率。该项只续训一次，独立列出。

[选牌续训登记](evidence/acts-focus.json)包含种子分配和权重摘要。`focus-qa` 的两个 QA 开局已核对冻结策略和控制组，完整轨迹均一致。8 局共 4,134 次受理决策，甲乙各有 43 次选牌进入更新，整备动作 0 次，行为分数重算误差为 0。该次更新不进入训练。以下命令在有整备权重的机器上运行。仅复核他人成果时只需对应的 `verify` 命令。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='focus-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='focus-train';Until=1;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='focus-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='focus-train';VerifyOnly=$true;Fast=$true}
python -B -S tools\act_focus.py verify
```

本机第 49 轮出现长时间停顿，第 50 轮首次运行在训练索引 3592 的首领战中断，未写入完成标记。恢复时先核对前 49 轮的原生计数、状态、动作摘要和模型连续性，再从同一批种子和同一份权重重做第 50 轮。中断尝试未参与更新和计数。该次停顿会显著拉低把总决策数除以总计时得到的速度。

[最终选牌权重和训练回执](../models/acts-v2/focus.json)记录了 96 轮、3,072 次完整队局、1,244,561 次操作。共 22,646 次选牌用于更新，甲 11,310 次、乙 11,336 次，休息处和商店更新 0 次。每轮速度中位数 248.8 步/秒。[分轮计时](ACTS-TIMING.md)保留了长停顿对吞吐量的影响。

[开发集的同种子对照](results-acts-dev/focus.md)中，原选牌 23/128 进第二幕，续训后 24/128。6 个开局改为成功，5 个开局改为失败。119 局动作发生变化，其中 115 局首先换成了另一张奖励牌，另 4 局在拿牌与跳过之间切换。第二幕连赢开头两战均为 17 局，实际也是各新增和失去 5 局。短期净差很小，单凭开发集看不出稳定优势。

### 补充消融　选牌变了，是否需要重新练战斗

首领战原先见到的牌组主要来自旧的选牌策略。开发集里单换选牌后，第一幕通过数由 7 局上升到 23 局。现在固定 `ready-deck` 的选牌、药水、选路、整备和沿途战斗，另用 768 个训练开局做两次对照。这里的选牌始终用原版 `ready-deck`，与上面的单独续训平行。

1. 第一遍从头打完训练索引 4224 至 4991。这些种子来自第二条训练流未使用的补充采集区。收录所有自然见到的第一幕首领开场，胜局和败局都用。以 `long-E` 的首领权重为起点，使用血量不可读修正，训练 128 轮。每轮 4 个开场，每个开场同种子采样 3 次。得到 `deck-B`。
2. 用 `deck-B` 重跑同一批开局。逐局检查首领前缀和开场摘要。没遇到首领的整局必须完全一致。只用这次实际遇到的第二幕开场，从原第二幕权重续训 64 轮。每轮 3 个开场，每个开场采样 4 次。得到 `deck-E`。
3. 正式对照先比较 `deck-B` 和 `ready-deck` 的进第二幕率，再比较 `deck-E` 和 `deck-B` 的第二幕开头两战连胜率。两者同时给出全部开局分母和相同战斗开场分母。第一组变化包含更多训练、更换训练开场和奖励修正，不能区分这三者各自的贡献。第二组只替换第二幕前两战网络。

[训练登记](evidence/acts-adapt.json)固定了种子、控制策略、轮数和源文件摘要。公开仓库可以直接运行以下检查。后两项需要等对应的模型和开发成绩发布。

```powershell
python -B -S tools\test_act_adapt.py
python -B -S tools\act_adapt.py reserve
python -B -S tools\act_adapt.py verify
python -B -S tools\act_dev.py --through adapt
```

需要在本机复现时，沿用前面的本地宿主、运行环境和上游权重。每个阶段都能从已完成批次恢复，第一次只收集 32 局。复核本机训练记录时加 `VerifyOnly`。测试需先有同一批已登记的留出开局。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='adapt-train';Until=1;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='adapt-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='adapt-train';VerifyOnly=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='adapt-dev';Size=128;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='adapt-test';Fast=$true}
```

#### 首领开场的实际覆盖

两遍都按最高分从头打完 [768 个相同训练开局](../models/acts-v2/adapt/)。两边都有 431 局见到首领，开战前的轨迹和开场状态摘要逐一相同。其余 337 局连终局轨迹也相同。第一遍有 96 局进第二幕，第二遍有 124 局，新增 39 局，失去 11 局。

| 训练库中的首领开场 | 开场数 | 原策略过幕 | 只重练首领后过幕 | 新增 | 失去 |
|---|---:|---:|---:|---:|---:|
| 实际抽来更新过 | 309 | 71 | 88 | 27 | 10 |
| 没有抽来更新 | 122 | 25 | 36 | 12 | 1 |

单列训练库只能帮助检查学习过程。没抽到的开场来自同一批训练种子，也不并入正式留出集。训练中每组 3 次采样，[512 组](../models/acts-v2/adapt/boss/exposure.json)里有 73 组同时出现胜负。1,536 次尝试赢下 386 次，其中 106 个不同开场至少打赢一次。共有 115,688 步参与更新，甲 58,076 步，乙 57,612 步。重练首领后自然进入第二幕并遇战的 124 局用于下一段训练。

### 本机复盘两份策略的首个分歧

`review` 根据公开的逐局成绩和冻结权重，从开局重打指定的一局，核对完整轨迹摘要后才在 `.local/acts-v2/stories` 生成网页。传入两种策略时，可以跳到首个不同选择并切换视角。分数仅表示当次动作排序。分开以后的战斗和菜单可能已完全不同。该复盘不再次计分。名称从本机合法游戏文件读取，网页留在本机。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='dev';Index=67;Models=@('E-9901','P-9901');Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='dev';Index=17;Models=@('long-G','long-B');Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='dev';Index=79;Models=@('long-B','long-E');Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='dev';Index=120;Models=@('long-E','ready-deck');Fast=$true}
```

四条命令分别对应选路、首领、第二幕战斗与选牌。例子来自[续训](results-acts-dev/README.md)和[整备开发集](results-acts-dev/ready.md)中相同的 128 个开局，用来展示具体差异。评估胜率需要保留其他对局。

- 第 17 号开局，两人带着 56 和 40 点生命、各 24 张牌进入第一幕首领战。原策略第 7 回合首次倒地，第 11 回合落败。换首领策略后，第 10 回合首次倒地，第 13 回合赢下战斗，结算时剩下 11 和 1 点生命。此后连赢第二幕前两场，最远到第 23 层。
- 第 79 号开局，双方以 61 和 63 点生命开始第二幕的第一战。旧策略在第 18 层第 6 回合失败。新策略第 9 回合获胜，剩下 8 和 24 点生命。第 20 层再胜一场，两人剩下 1 和 8 点生命，第 21 层倒下。

同样的 128 个开局中，两组都见了 78 次首领。仅替换首领策略，新增 3 局过幕，未损失原先的 4 局。再更换第二幕策略，共有 7 个相同的第二幕首战开场，连胜从 6 局变为 7 局。两项变化分别只有 3 个和 1 个种子，不能证明稳定提高。

### 第二幕第一战和第二战分别遇到了谁

查看[训练中的敌人分布](ACTS-EARLY.md)和[实际使用的开场数](ACTS-EXPOSURES.md)。训练时，同一开场的四次尝试可能全部失败，也可能全部成功。某种敌人总共打过多少次和在多少个不同种子中遇到它需要分开看。复核命令如下。

```powershell
python -B -S tools\act_exposure.py
python -B -S tools\act_encounters.py
```

独立测试的报告按实际战斗次序分别计数。未到第二战时，不把它计入第二战的败场。比较两套第二幕策略前，核对到达第二幕首战的开局和完整前缀。由于首战打法可能改变第二战的队伍状态，同时报告第二战仍然有相同前缀的局数。只有本机原始轨迹能完整复核第二战的敌人和进场生命。

### 低负载下需要多长时间

`python -B -S tools\act_progress.py` 可以在另一个终端只读已完成的训练和评测批次。包括整备、自模仿、成对扰动、血量修正、单练选牌和更换牌组后的战斗续训。设想给评测采样留出 600 分钟，下面的命令用于估计本机能为每份策略跑完多少个相同开局。它不会启动模拟器或读取测试结果。

```powershell
python -B -S tools\act_budget.py --minutes 600 --margin 0.12
```

目前共有 32 份正式策略。估计只使用本机每份策略前 128 局开发对局的批次用时和受理步数。原模型和单项开关借用合并模型的计时。未单独跑开发集的 9902、9903 借用 9901 同阶段计时。其余未完成的阶段用已完成策略的中位数。按各阶段用时加总，再按最后两份补充策略的吞吐量重算，取较慢的估计。尚未测到这两份时，使用已完成列表的最后两份。上例留 12% 波动余量，按 32 个种子向下取整，上限 640。启动、复核、双进程重跑和发布的时间单独预留。

该命令只给出容量建议。正式测试前确定所有对照共用的规模，锁定后不得根据胜负、出现的首领种类或到达第二幕的局数增删样本。同伴只想复现某个已发布的模型时，无需重新估算或改登记。

### 怎样解释多步训练的净效果

主实验始终比较三条训练流平均的 `E` 与 `merged`。另在查看正式测试前固定一条便于复盘的路径，沿 `full-9101`、`merged`、`G/B/E-9901`、`P-9901`、`long-G/B/E`、`ready-deck`、`deck-B`、`deck-E` 依次看每次改变前后的同一开局。选择 `ready-deck` 是因为开发集只换选牌已有效，加入整备没有进一步提高过幕数。保留 `deck-E` 作为这条路径的终点，无论它最后是否得分最高。

`tools/act_journey.py` 把新增和失去的过幕对局分别按失败方是否走到首领拆分，另列出第二幕连胜的变化。每项以完整开局为分母，按种子配对。跨越多个阶段时只描述累计变化。正式对照需要检查某个新战斗模块时，仍逐局核对同一目标开场和未触发目标的完整轨迹。

### 发布与复核

同伴拿到公开仓库后，可以使用标准库一次核对已发布的记录。按发布进度选择 `--through pilot`、`--through training`、`--through dev` 或 `--through scores`。完整核对还包含十套双进程回执，需等回执发布后再去掉 `--through`。

```powershell
python -B -S tools\act_release.py --through pilot
```

判断过幕是否稳定时，除了看新开局有多大比例进入第二幕，再看相同开局换用 9901、9902、9903 重新训练的权重时，有几份能继续通过。三份权重共用基础策略及部分失败记录。续训和自模仿各只有一次，不能据此估计重训波动。在胜负发生变化的配对很少时，另列双侧精确 McNemar 检验和实际救回、损失的局数。这些补充检查不取代原始主比较。

`tools/act_proof.py` 在本机核对每轮更新的团队数、有效动作、前缀长度、原生计数、梯度和最终浮点权重。所有断点只存为本机数值文件。只有各阶段的 `final.json`、补充开局摘要和训练库摘要进入公开模型包。统计报告保留每个种子一行的成绩和轨迹摘要。标准库复算可以核对数字的一致性，独立重跑仍需要合法本机游戏和宿主。

测试登记和成绩发布后，可以逐项执行以下复核。已有本机完整评测时，在 `test` 选项中加入 `VerifyOnly=$true` 可以重新读取并核对原始记录。

```powershell
python -B -S tools\act_proof.py
python -B -S tools\act_report.py
.\tools\quiet.ps1 acts Run -Options @{Phase='test';Models=@('merged','G-9901','B-9901','E-9901');Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;WithPath=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Continued=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Prepared=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Rescue=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Mirror=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Visible=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Deck=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Focus=$true;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='twin';Reps=9901;Adapt=$true;Fast=$true}
python -B -S tools\act_continue_report.py
python -B -S tools\act_prep_report.py
python -B -S tools\act_rescue_report.py
python -B -S tools\act_mirror_report.py
python -B -S tools\act_visible_report.py
python -B -S tools\act_focus_report.py
python -B -S tools\act_adapt_report.py
python -B -S tools\act_journey.py
python -B -S tools\act_timing.py
```

`twin` 只做离线复现。默认复查 E，`WithPath=$true` 复查 P，`Continued=$true` 复查 `long-E`，`Prepared=$true` 复查 `ready-both`，`Rescue=$true` 复查 `ready-sil-E`，`Mirror=$true` 复查 `mirror-B`，`Visible=$true` 复查 `visible-B`，`Deck=$true` 复查 `ready-deck`，`Focus=$true` 复查 `focus-deck`，`Adapt=$true` 复查 `deck-E`。两份独立的策略进程分别接收本席可见投影、自己的药水数量和容量，以及当前公开阶段，返回本席动作下标。协调器负责合法动作映射和原生回执。固定选测试索引 0、1，并取最早到首领、进入第二幕战斗和赢下第二幕首战的种子，去重后逐局比较完整摘要。不把这几次重跑加进胜率。
