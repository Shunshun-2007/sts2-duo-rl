# 已实现的训练与合作流程

## 标准 A10 第一幕和第二幕初期

- 32 份策略共享的 640 个正式开局和[战斗复验](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/ACTS-CONFIRM.md)的 2,048 个开局已经公开，后续只用作回归检查。另排除[选路和休息处](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/ACTS-CHOICE.md)已登记的 1,536 个训练、32 个开发和 1,024 个评测种子。另开训练线时，登记与此前实验隔离的新训练、开发、测试种子，并在留出测试前锁定候选、训练重复和指标。保留原测试的策略与批次文件。
- 现有结果可通过 `python -B -S tools/act_release.py --through scores` 离线复算，见[逐步配对比较](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/results-acts/JOURNEY.md)。区分三次训练的主比较、单次额外训练、第二幕遇战后的条件胜率和全开局胜率。给出新增及损失，不跨权重累加同一种子的胜场。
- 核对休息处或商店学习时，先看首次改变发生在哪类提示、是否真的选到升级、自疗前后生命和该席是否倒下。第一幕的 `ready-both` 与 `deck-E` 在正式组没有升级动作，不能用这批商店变化来断言升级效果。
- 用 `tools/quiet.ps1 acts Run` 的 `seat-panel` 阶段复跑公开的 `ready-both` 或 `deck-E`，先设 `Until=32`，按完整批次续接。[分席复验](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/TWIN.md)只检验本机不同推理进程的一致性。不要计成新胜率或真实联机证据。

- 在双人 A10 任务开始时先核对 [ACTS.md](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/ACTS.md)、当前登记和本地 `.local/acts-v2`。恢复时从已核验的完成标记继续。第 50 轮选牌续训曾中断，因此只统计成功重做的一份回执，耗时用逐轮中位数和含停顿的合计值分别说明。
- 后续消融还包括 `mirror-B` 成对参数扰动、`visible-B` 血量不可读时修正首领训练回报、`focus-deck` 固定整备续训选牌、`deck-B` 与 `deck-E` 按原版 `ready-deck` 的牌组依次重练首领和第二幕前两战。最后两项与 `focus-deck` 平行。只用训练来源收集开场。第一幕首领前缀要求相同，第二幕比较核对实际第一场战斗，未遇到目标战的完整轨迹必须相同。
- 训练期间使用 `tools/quiet.ps1 acts Run`，默认一个低优先级宿主。两机分工按[合作手册](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/COOP.md)分策略。正式留出组锁定后，`tools/act_compare.py` 只读检查同一登记的整组 JSON。重复项比对一致后只计一次，矛盾时先核实报告中的首个分歧索引。不要把权重、原始动作或优化器记录混进成绩目录。
- 用 `tools/act_release.py` 复核已发布的模型、成绩、报表和十套离线双进程回执。未完成的阶段按发布进度选 `--through training`、`--through dev` 或 `--through scores`。主结果是三条训练流 E 相对合并策略的过幕率差。补充结果看 `JOURNEY.md` 的累计变化和 `STABILITY.md` 的同开场差异。所有区间和分母要随结论一起解释。

- 追加实验按 `long` 续训、`ready` 选牌与整备、`rescue` 致死战自模仿的顺序核对。每项对应独立的训练登记、权重和测试登记。不要把同一个种子的重试、不同策略或不同训练流当成独立开局。遇到 `long-E` 之后的模型要查具体启用了哪些菜单和战斗权重。
- 只从完整训练记录中选择死亡开场。若死于第二幕第二场，第一场也必须按原操作复现。完整重放前缀核对通过后，只有指定战斗的胜局可以做自模仿示范。没有示范时记录零次更新，核对部署模型与父模型相同。报告中保留所有失败尝试及总步数。
- `tools/act_dev.py --through rescue` 是开发对照。`tools/act_board.py` 展示冻结留出结果。逐项核对 `act_continue_report.py`、`act_prep_report.py`、`act_rescue_report.py` 的样本量和配对效应。把新种子第一幕通过率、同开场首领胜率以及第二幕实际遇战后连胜两场的比例分开表述。

- 在独立的 `sts2-duo-rl` 仓库中按[第一幕实验手册](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/ACTS.md)操作。确认 `.local/acts-host.json` 与 `.local/acts-v2`，读取 `docs/evidence/acts-panel-v2.json` 和 `acts-training-v2.json`。旧版 `.local/acts` 仅供核对。升级宿主后从相同种子重建批次，不能把旧记录移入新目录。
- 首次使用 `tools/act_build.ps1 -Game $Game` 构建单独的实验宿主。它防止状态的显示字段因上局缓存而漂移。保留旧宿主和原始游戏，任何重放分歧都应保留记录。用 `order` 复现训练索引 1195 的冷、热启动差异。
- 先用 `python -B -S tools/act_progress.py` 看完整批次，再核对相应进程。用 `.\tools\quiet.ps1 acts Run -Options @{Phase='train';Reps=9901;Fast=$true}` 续跑。只用一个宿主。若要停止，在输出目录建 `STOP`，确认正常停在批次边界后保留断点。
- 两个玩家共享选牌与药水策略，G 学沿途战斗，B 只替换第一幕首领，E 只替换第二幕前两场。P 是单独的路线实验，不能并入 E 的结果。对照组变化前的战斗前缀要完全一致。开发和留出从零开局，同一种子训练中多次重试只算多次训练成本。
- 复核已发布权重时用 `act_proof.py`、`act_progress.py --verify`、`act_report.py` 和 `act_path_report.py`。正式报告列出所有开局的通过率、打到首领后的胜率和第二幕遇战后的分母。`twin` 复查 E 或 `WithPath=$true` 的 P。只有同机两个进程各自决策，不能写成在线验证。

双静默猎手的公开仓库为 [Shunshun-2007/sts2-duo-rl](https://github.com/Shunshun-2007/sts2-duo-rl)。实际可执行配置见 [plan_duo.json](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/training/sts2-duo/route/plan_duo.json)，工作流见 [双机操作手册](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/COOP.md)。本技能的 `assets/duo-silent.json` 保留初始设计。复现实验时以目标 Git 提交内的脚本、锁定文件和参数为准。

## 识别工作目录

1. 在用户已有项目内找 `tools/duo.ps1` 与 `training/sts2-duo/route/plan_duo.json`，也可查找独立仓库 `sts2-duo-rl`。先看 `git status --short`、Git 提交以及 `.local/runs` 下最后完整区块。避免操作相邻游戏模组项目的 Git 历史。
2. 已有运行目录时先 `Audit`，根据注册信息决定断点续训还是另开实验。验证通过前不删除孤立区块或失败日志。每次训练以已提交的区块为恢复单位。训练或评测在运行时，不改已注册的源文件、种子或权重。功能改变另建实验标识。
3. 只有技能或源码归档时，读仓库说明。若需要完整可执行环境，在独立本地目录克隆公开仓库。每台 Windows 电脑都需要自己的 0.115.0 游戏与 .NET 9 SDK。使用 PowerShell 7 和 Python 3.12。仓库根目录 `.\tools\check.ps1` 可先做无游戏自检。`.\tools\setup.ps1 -Game "<本机游戏根目录>"` 使用固定版本的 SpireNet 与仓库补丁，在 `.local` 生成隔离运行环境。安装后核对同一批保留种子的动作摘要。

## 本机低负载运行

- `quiet.ps1` 默认选择当前允许范围内编号最大的两个逻辑处理器。如果多次检查都显示这两个处理器已饱和，可用 `-CpuIndex` 选择一个或两个其他空闲编号并先预览。保持最低优先级和模拟器数量，记录切换点。不要把某一台机器的处理器编号当成通用设置。

- 如果用户还在使用电脑或反馈卡顿，优先使用仓库的 `tools/quiet.ps1`，训练和评测串行执行。`.\tools\quiet.ps1 duo Train -Options @{Arms='act1'; Reps=9104; Until=4} -Preview` 仅预览。去掉 `-Preview` 才执行。根据当前登记替换示例编号、路径、训练臂与批次上限。Windows 进程使用最低优先级和至多两个逻辑处理器。一般只用一个模拟器，只有 `mixed` 训练需要两个模式同时采样。原有普通命令不受入口互斥限制。
- 要暂停时先停本任务的队列，再确认其采样与宿主子进程退出，保留所有已提交标记、未提交区块、日志和最末完整检查点。恢复时先检查当前机器可用内存和进度，按原实验签名核验已提交区块。切换采样进程数后，优先对比中断前曾算完的同一批种子与新轨迹。不要把重算当成新增局数。

## 先做便宜、可诊断的检查

- `.\tools\duo.ps1 QA -Workers 1` 检验两种模式的独立观察、交换对称性、门控初值、HL-Gauss、梯度、断点与重试前缀。`LearnQA` 使用保留的恐惧种子核验一次成功战斗片段的梯度和小批次拟合。两者都不计入训练成绩。
- `.\tools\duo.ps1 Smoke -Workers 1` 做两批小规模训练。先看每秒有效决定和进程峰值，再选择并行数。正式训练命令可选 `-Fast`，前提是本机构建了 `Native` 校验加速件。默认仅用 CPU，记录是否初始化 CUDA。不要将整机显存当作模型占用。
- 先确认原生无异常与步数对齐，再检查每席有效样本、动作熵、裁剪比例、稳定性、回放来源和额外算力。主采样、前缀回放、纯 QA 和正式评测分开累计。

## 并行两台电脑

以仓库根目录为基准。甲取 9104，乙取 9105，各自保留完整轨迹、优化器与中断恢复文件。两台电脑不需要互通端口。先跑首个区块再检查。

```powershell
.\tools\duo.ps1 Train -Arms act1 -Reps 9104 -Workers 2 -Until 4
.\tools\duo.ps1 Audit -Models act1-9104
.\tools\duo.ps1 Train -Arms act1,full -Reps 9104 -Workers 2
.\tools\duo.ps1 Dev -Models prior,act1-9104,full-9104 -Workers 1
```

分工遵循以下规则。

- 独立训练使用不同重复编号，不平均两台电脑权重。9101 至 9103 已用于本轮计划，9104 至 9108 可用于独立训练复核。开发评测仍复用同一批种子，另作盲测要重新注册。
- 进行单因素消融时，两边从同一个 `full` EMA 开始。`Export` 与 `Accept` 只传核准的模型目录及摘要。`Published` 导入公开权重到单独的 `-Out`，避免覆盖自己正在训练的编号。模型导入不含优化器或完整轨迹。
- 评同一模型可将 `Dev` 分成 `-Part 0 -Parts 2` 与 `-Part 1 -Parts 2`。保留种子、行动优先级和权重指纹。`Merge` 只合并一致且无重叠的完整分片。`Compare` 对两份完整成绩做逐种子差分。没有联机记录时只报告独立宿主评测。
- 模型与代码交流使用经过检查的源文件、最终 EMA 及不含个人标识的逐局成绩。提交前检查路径和差异。排除游戏程序集、素材、账号、原始客户端日志、本机路径、令牌、内存转储和重型中间状态。是否向外部发布按用户授权执行。

## 如何解释各阶段

- `act1` 训练到第一幕边界。环境仍走到自然终局，后续幕的训练样本不计入该课程。`full` 从课程最终 EMA 启动。`pure` 只看终局，整批相同胜负且无熵项时，策略没有学习信号。三者都可在相同种子上跑完整对局。
- `plain` 与 `gate`、`gauss`、`decouple` 分别比较。`higher` 的直接基线为 `decouple`。`crn0` 与 `rloo` 同样用四条同种子采样。先核实有多少组同时存在胜负，再解释留一项。`retry0` 与 `sil` 都计入重试成本，只有后者用同一战获胜片段作辅助学习。禁止在正式评测重试。
- `dread` 与 `mixed` 使用同一标准模型。混训每批八局恐惧、四局标准，至少两个宿主。对比标准模式保留能力以及恐惧模式迁移能力。按实际出现的可见效果说明覆盖，不把模式标记当成完整的 Dominion 观测。
- 本轮留出集只允许 `Lock` 中的固定模型。开发、留出和 QA 不能混用。`Diagnose` 复原逐局行为。`Report` 与 `VerifyReport` 按照手册重建本机整组数据及复核便携报告。没有通关时给出分母、区间、各幕进度、最远层和战败分布。不能用训练采样成绩宣称模型已过关。
- 离线双进程验证使用一个无头宿主、两个独立策略进程。两边分别加载相同模型，只在自己的输入上前向。用 `Published` 导入权重，再用 `Twin -Models full-9101 -Runs 16` 对照单进程。标准与恐惧分别报告种子数、逐局轨迹一致数、两席决策数、战斗与菜单步数和请求延迟。延迟不含真实网络。
- 按[双进程复现说明](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/TWIN.md)执行 `TwinCheck`，用 `-Folder .\models\a10` 绑定模型。两份记录用 `-CompareRuns` 比较，核对模型指纹、实验标识与同一组 QA 种子的全部轨迹。对照重跑不计入胜率。同机两次构建需要明确标为同机。
- 只有另行安排真实联机时才使用[观察器手册](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/OBSERVER.md)。成对的只读客户端记录可以验证采样到的状态同步，仍不能证明两个 AI 实际操作了整局。

## 复现某一局和诊断具体决定

- 无需运行游戏即可先用 `python -B -S tools/release_check.py` 核对仓库的模型、配对分数和两席回执。运行期间用 `python -B -S tools/progress.py <运行目录>` 查看已提交批次。目录中断后止于最后一个完整批次的快照不能证明进程仍在工作。
- 自选种子用[逐步复盘](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/PLAY.md)。输入相同模式、种子、权重和优先席。`tools/play.ps1` 支持一至两份模型，加 `-Twin` 可独立核验双进程。时间线的候选分数来自单进程参考，子进程只返回本席下标与协议回执。首个分歧后同号步骤可能处在不同状态。自选种子均标为诊断，不进入胜率。
- 对某一菜单的因果疑问，先冻结外部策略，再限定哪些可见提示允许替换决策，核对首次分歧、未暴露种子的轨迹、干预后的两席生命和整局成绩。参见[休息处互换](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/REST.md)。两个角色分别自疗和互相治疗可能达到同一结果。
- 对训练信用分配的问题，分开统计主实验的终局 RLOO、[战后选牌进度回报](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/PICKS.md)及[药水使用](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/STOCK.md)。同种子四次完整采样属于训练成本，不能当作四个独立测试样本。同一父模型的三次增量重复也不能替代三套独立父模型。

## 复现增量实验时容易忽略的差别

- [五种遭遇专训](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/ACTS-ENCOUNTER.md)只用选路训练区的原始 `joined` 构造可重放前缀。新的 1,536 个测试开局另行登记，后续实验要排除 `docs/evidence/acts-encounter-seeds.json`。四个主检验按整局配对。首个目标战的局部胜负、二幕条件连胜率与从开局算的全体连胜率分别报告。
- [药水与选牌复验](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/ACTS-FACTOR.md)关闭两类评分调整，保留原合法动作。核对四个组合中最早的选择变化是否落在对应候选和同一席位。新实验另行排除 `docs/evidence/acts-factor-seeds.json`。保留原路线的补充比较复用遭遇测试开局，不增加样本数。
- 合作者只有公开权重和本机游戏时，可以按[逐步复盘](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/ACTS-STEPS.md)核对某一步选择。逐步还原的对局和分进程复跑均不增加独立测试样本，游戏文本和逐帧投影留在本机。

- 每一对消融从同一份父模型开始，记录每个区块的并行宿主数。中断时保留已核验区块，想改并行数就把变化时点记下来。用 `tools/continuity.py` 区分轨迹复现与最终参数复现，`tools/matched_workers.py` 可复算并行设置相同的子集。所有诊断重跑独立保存，不替换原始成绩。
- 先统计同种子组内有多少组回报不同。如果每一次都败北，单用通关指示量得到的组内相对信用为零。验收仍按原生通关统计，同时报告战斗数、楼层和各幕。不同进度奖励要作为单独实验。
- 战后奖励可能多次打开。用 `tools/card_prompts.py` 分开统计点击跳过、同一席同一楼层重复见到相同选项、实际拿牌。选项相同不证明对象相同。药水用量核对成功使用后本席库存确实减少的回执。
- 用 `tools/quiet.ps1 adjusted Run` 做[两席独立前向复现](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/TWIN.md)。只读本席投影，策略进程不收种子、参考动作或未来结果。`within-9803` 配 `Runs=1` 只重跑已发布的单一案例，不能据此增加盲测分母。
- [跨模式复验](https://github.com/Shunshun-2007/sts2-duo-rl/blob/main/docs/TRANSFER.md)先锁定全部父模型、增量、代码和新种子，两台电脑按模型拆分。成对比较时同一游戏种子下所有重复和两种模式一起重采样。主指标与额外观察分列。
