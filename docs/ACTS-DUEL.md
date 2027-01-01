# 第一幕精英战生存与首领战输出

本轮从 [`rest-combat` 的独立复验](results-acts-factor/)继续。游戏 0.115.0，标准 A10，双静默猎手，一台离线宿主。两席共用参数，各自只用自己的投影和合法候选。每次按公开调度提交一个动作，正式评测用确定性贪心，无搜索、重试选优或规则代打。

上一批 2,048 局里有 637 局止于第一幕精英战、692 局见到首领却没能过幕。查看当时保存的完整记录，花园幽灵鳗和异蛙寄生虫分别打了 306 和 260 场，胜 110 和 111 场。这些次数按战斗计，可能在同一局中遇到多个精英。同族神官与信徒的 159 个首领开场只赢了 14 场。旧批次仅用于确定本轮问题。

## 新开局和冻结的参照

[开局登记](evidence/acts-duel-bank.json) · [新种子](evidence/acts-duel-seeds.json)

| 分区 | 种子数 | 用途 |
|---|---:|---|
| train | 2,560 | 由参照策略自然打完，保存同一局遇到的第一次精英战与第一幕首领战的开场 |
| dev | 384 | 核验冻结候选、比较学习效果，任何选择均在正式评测前结束 |
| test | 2,560 | 从第一层开始比较参照、只换精英、只换首领、两项都换 |

在首次采集前锁定三组互不重叠的开局。对照过的历史训练、评测、QA 和诊断种子见[生成器](../tools/act_duel_bank.py)。同一支队伍的首个战斗优先席按编号奇偶交替，后续双方都能行动时轮换。所有正式测试均从自然开局打到胜负，主指标为实际进入第二幕。前缀复放仅用于训练，不进入正式推理。种子列表可公开复算，未委托外部对手保密。

## 本机先采集训练开场

按[宿主准备](ACTS.md#先跑两局自检)完成独立宿主和 `full-9101` 父模型导入，沿用已发布的权重。这里不需要重做上一轮的训练。用 PowerShell 7 在仓库根目录按顺序执行。没有原生校验库时去掉 `Fast=$true`。

```powershell
python -B -S tools\act_duel_bank.py register
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-bank';Until=32;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-bank';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-bank';VerifyOnly=$true;Fast=$true}
```

一次只运行一个任务，空闲优先级，最多使用两个逻辑处理器。每 32 个种子提交一个完整批次，先核对原始动作、观察摘要、首领开场、药水库存和宿主计数。复跑时重读已提交批次，按原顺序续跑。在 `.local/acts-v2/duel-v1/` 新建空文件 `STOP` 可在批次间暂停。运行日志、逐步记录和优化器状态只保存在本机。

完整采集经 `VerifyOnly` 复核后生成精简的训练开场清单。协作者可用 `python -B -S tools\act_duel_bank.py verify` 单独核验已发布的清单。清单不含游戏文件、双方牌面或原始宿主日志。

## 两个训练目标怎样拆开

每个房间类型各训练一份小网络，同一份网络供两席使用。两项训练都从原有 `rest-combat` 的行为出发，首个更新前所有新增分数为零。路线、战后选牌、休息处、药水和已有战斗网络都冻结。药水与结束回合等动作仍在合法列表中，出牌打分变化可以改变它们的相对排名。只在第一幕相应房间修正打牌动作，训练用第一次遭遇，部署时同类后续遭遇也启用。

- 精英战会奖励胜利和保住血量，并对当场有人倒地扣分。用全队生命变化衡量受伤，两个席位的行动只共同计一次战斗结果。另留一小部分权重给实际进入第二幕的结果。
- 首领战会奖励胜利和前四回合可见敌方总血量的下降。击败首领才给提前结束的奖励，战败时打三回合和打十三回合都没有速度分。敌人可能增援、复活或治疗，可见血条的净变化与卡牌伤害数值不同。任一端缺失时该项不加分。
- 两类决策都读取己方可见手牌、公开敌人、目标、意图、队伍生命和本席候选。看不到的敌人生命不当作零血。新增网络同时学卡牌、目标、在场敌人与攻防特征的关系。推理不读取种子、后续抽牌、重放脚本、对方手牌或训练信息。

### 一次更新怎样做

从同一房间的开场库取 4 局，每局从头重放到开场，分 3 路独立采样。重放对齐每个已接受动作、席位、合法数和整段开场摘要。只有目标战斗中有牌可打且有选择的提示使用带温度的策略。其他时候用原策略贪心打到整局胜负。每次更新共 12 条完整队伍轨迹。两席使用独立随机流。目标战斗以外没有采样或梯度。

| 优势项 | 精英战 | 首领战 |
|---|---:|---:|
| 本回合到随后若干回合的公开血量变化与胜负 | 41% | 45% |
| 目标战斗整体表现 | 23% | 20% |
| 后续过幕和第二幕进展 | 7% | 4% |
| 与同开场另外两路的分差 | 29% | 31% |

前 3 项使用只看公开信息的独立岭回归价值估计，先用此前批次预测，再更新统计量。最后一项是同开场留一法，不把同一局的两名猎手拆成两个独立样本。PPO 使用 0.80 至 1.24 的概率比截断区间，每次最多更新 5 遍，用 KL 检查限制策略漂移。记录实际采样时的旧分数，首遍重算最大偏差必须低于 0.00005。

计划每类战斗各 384 次更新，合计 9,216 条训练轨迹。预留第 192 次和第 384 次更新后的指数移动平均权重。在 384 个开发开局上单独比较两版精英模块与两版首领模块，分数相同优先后期版本。两项分别选定后再合并验证，正式测试不再换权重。

| 开发集选择 | 每局加分 |
|---|---|
| 精英 | 首个精英胜 4 分，胜且无人倒地再加 1 分，胜后再加两席剩余血量占血量上限总和的比例，进入二幕另加 1 分 |
| 首领 | 胜 4 分，12 回合内胜再加 1 分，胜后再加提前结束分，即 16 减回合数，最低取 0，再除以 8 |

### 运行与复核

以下训练需有上述完整开场库。数值自测使用已配置的 Python、PyTorch 和词表环境。真实宿主冒烟测试只使用最前 32 个训练开局中可用的战斗，生成独立临时目录，权重不进入正式训练。可先在另一台电脑用相同构建做这两项验证。

```powershell
python -B -S tools\test_act_duel.py
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-selftest'}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-qa';Fast=$true}
python -B -S tools\act_duel.py register
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-train';Until=4;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-train';VerifyOnly=$true;Fast=$true}
python -B -S tools\act_duel.py verify
```

每 4 次更新作一个断点，重复同一条命令续跑。重启会先检查宿主记录、开场、更新序号和优化器状态链。纯标准库的最后一次核验只读精简的数字权重与证据，无法代替本机的原始重放。协作者在独立工作副本中复现时，开局库与训练数据的核验允许耗时不同。代码会单独保留本机的完整记录，并把轨迹、权重、优化器状态等与仓库逐一对照。差异会触发错误，不覆盖已发布的记录。

## 用相同开局比较四组

| 组别 | 新精英模块 | 新首领模块 | 其余决策 |
|---|---|---|---|
| `rest-combat` | 关 | 关 | 旧版完整策略 |
| `elite` | 开 | 关 | 同上 |
| `boss` | 关 | 开 | 同上 |
| `duo` | 开 | 开 | 同上 |

主问题是从第一层起算，两项都换后有多少队进入第二幕。另列只换一项，以及已经有一项、再加另一项的四次过幕比较。再做两次同开场比较，分别检查只加精英模块能否提高首次精英胜率、只加首领模块能否提高 12 回合内击败首领的比例。七次比较都用精确双侧 McNemar 检验并一起做 Holm 校正。表中配对差异给出 5,000 次按种子重抽的单项 95% 区间。成功率给出 Wilson 区间。

每个队伍从真实重置一路走到胜负。每两组只相差一个开关时，逐步核对首次分歧是否出现在允许改变的战斗里，并核对当时的行动席、候选数、战斗起点摘要与可见血量进度。如果四组此前都做了相同选择，第一次分歧还必须同时出现在两条平行比较中。动作没有变化时整局记录须一致。

### 怎样读生存和输出

- 首个精英按实际胜利计。撤离单列，有人倒地后复起仍然记录倒地。无损员胜利指无人倒地，允许受伤。战后队伍血量使用宿主结算时两人生命之和，未胜计零，同时报告两边都获胜的子集。
- 首领的限时击败率分母包括所有同开场首领战。另报 16 回合封顶的用时，战败统一计 16。只有双方都打赢的配对才直接比较击杀回合数。
- 前四回合的输出参考值用开战与第 5 回合首次决策时所有可见敌人的总生命差除以 4。提前获胜剩余记 0，提前战败或任一侧没有可见读数则单列。增援、治疗和复起都会影响这个值，不能把它当作实际累计出伤。
- 精英模块可能改变后续生命、构筑和遇见首领的队伍。检验首领模块时只对比精英模块设置相同、首领开场完全一致的两组，避免对不同队伍的条件胜率直接作因果解释。

### 启动评测

`duel-eval-qa` 需要已完成 `duel-qa`，用其临时权重和训练集前 12 个种子做四组链路测试。完整开发集、测试集则必须先锁定相应模型。开发集先打参照和四个候选，选好再补一组组合策略。测试集四组各 2,560 局。

```powershell
python -B -S tools\test_act_duel_eval.py
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-eval-qa';Fast=$true}
python -B -S tools\act_duel_eval.py register-dev
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-dev';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-dev';VerifyOnly=$true;Fast=$true}
python -B -S tools\act_duel_eval.py verify-dev
python -B -S tools\act_duel_eval.py register-test
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-test';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-test';VerifyOnly=$true;Fast=$true}
python -B -S tools\act_duel_eval.py verify-test
```

原始对局和每个提示的可见血量时间线保留在本机，公开摘要只保留配对所需的检查信息和统计量。独立复算和用同一套宿主重新打完全部队局是两种验证。

## 双进程离线复验

两名猎手各运行一个独立的 Python 进程，加载相同的冻结参数包。宿主逐次只把当前行动者的本席投影、该席药水数量与容量、公开决策阶段发给对应进程。房间标记只在第一幕公开精英战中从 `climb` 细分为 `elite`，首领仍为 `boss`。返回值只包含席位、序号和局部动作下标。控制程序核对整局逐步动作、开场摘要、药水消耗、倒地、战斗结果和轨迹摘要。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-twin-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-twin';Fast=$true;Until=256}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-twin';Fast=$true;Until=256;VerifyOnly=$true}
python -B -S tools\act_duel_twin.py verify --until 256
```

冒烟测试使用 `duel-eval-qa` 生成的 12 局临时对照。正式复验按测试集原顺序检查组合策略，允许前 256、512、1,024 局或不填 `Until` 检查全部 2,560 局，按每 32 局一个批次续跑。需要本机留有对应正式评测完整记录。两进程会额外占用内存，不要与训练并行。复验重复使用同一批开局，不增加胜率统计的样本量，也没有测试 Steam 房间或真实双客户端同步。

## 自己看一局是怎样打的

本机有同版本游戏且已按上文导入模型时，可以从公开测试摘要重打一局，不需要别人的原始宿主日志。在下列命令中，`$Game` 是包含 `SlayTheSpire2.pck` 的游戏目录。第二条命令的 `Index=0` 可以换成测试表中的任一编号。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-steps';Fast=$true;Game=$Game}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-steps';Fast=$true;Game=$Game;Index=0;Models=@('rest-combat','boss')}
```

脚本打印本地 `index.html` 的路径。默认选取精英战、首领战、两项合并后的正反例和较远的开局。点进卡片会定位到首次选择不同的那一步，可以切换策略，逐个候选对照新模块加分前后的排序。页面里的分数不能换算成胜率。两个分支都会从头重打到自然胜负，再与正式轨迹、公开血量和过幕结果核对，不计入新样本。页面与本地游戏名称表仅保存在本机。

## 单独复算训练曲线和统计表

在相应的数字证据已经发布或通过本机 `VerifyOnly` 生成后，按阶段运行即可。复核已有表格时不需要游戏、联网、NumPy 或 PyTorch。

```powershell
python -B -S tools\act_duel_report.py train
python -B -S tools\act_duel_report.py dev
python -B -S tools\act_duel_report.py test
```

首次从原始证据生成表格时，在对应命令末尾加 `--write`。程序保留已存在的文件，并要求内容和重算结果相同。所有本轮表格位于 `docs/results-acts-duel/`。
