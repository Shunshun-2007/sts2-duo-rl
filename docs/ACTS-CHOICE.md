# 给同一次选路和休息处决定分配回报

标准 A10，双静默猎手，共享参数、分开观察。这个补充实验来自[首轮 640 个开局](results-acts/JOURNEY.md)的两个发现。末组在见首领前有 206 局败给精英，可升级的 2,918 次休息处提示里一次也没选升级。

本实验使用另外 1,536 个训练、32 个开发和 1,024 个评测开局。与[两项战斗专训的 2,048 局复验](ACTS-CONFIRM.md)各自独立。复验的三份策略、种子、问题和分母均不变。没有把复验成绩用于训练。

## 哪些策略保持不变

所有队伍都使用 `deck-E` 的战斗、药水和选牌参数。先给它配上之前与选牌一起训练的整备权重，再训练两个新的线性评分器。只重排当前席可见的合法动作。一个输入、一次策略前向、一个动作，不在推理时尝试分支。两个评分器加起来 61 个系数。

| 评测组 | 已有整备权重 | 新选路 | 新休息处 |
|---|---|---|---|
| deck-E | 原版 | 关 | 关 |
| joined | 换成 ready-both 的整备 | 关 | 关 |
| new-route | 同上 | 开 | 关 |
| new-rest | 同上 | 关 | 开 |
| joint | 同上 | 开 | 开 |

原版整备也会购物和休息。`joined` 更换了商店、休息处及对应选卡菜单的评分器。`joint` 是预先指定的组合，不根据测试最高分改成别组。

## 如何得到一个训练样本

1. 从原生开局按 `joined` 走到自然胜负。只保留第一幕首领前可供干预的菜单。依据开局索引与固定盐值选择一次机会，不使用输赢、稀有度或敌人名单选干预点。
2. 路线组从这个开局重新开始。只在两席本来投同一个节点、另一个可见节点也都能投时，改一次团队路线。两票改投相同的合法节点，实际进入的坐标必须吻合。若两个节点的可见类型和两跳邻域特征完全相同，不用这对样本。
3. 休息处组从同一开局重新开始。若有原策略选自己治疗或升级、另一个选项也合法的机会，只把其中一名猎手的一次选择换成另一个选项。接下来升级哪张牌仍用原菜单网络。队友治疗、用药、丢药都不能作为被替换的动作。
4. 干预点以前，开局、行动顺序和已提交动作必须一致。两组改动各自结束后都照原策略打完。没有合格机会的开局也完整重跑，必须相同，拟合时不使用这一对。每个种子固定 3 次整局，共 4,608 次。不得把其中的干预路线报成单步贪心成绩。
5. 从换动作后的团队回报减去原来的团队回报。回报为进第二幕指示量、0.16 倍见首领指示量、0.08 倍第一幕楼层进度和 0.10 倍第二幕开头连胜两战指示量之和。楼层进度在第 16 层封顶。胜负与行动明细只用于训练或核对。

路线模型用已公开的两人生命比例、楼层、当前节点和两跳邻域内各类节点的占比差、分支宽度差及其与生命和层数的交互。问号一直按问号处理。没有读取其真实房间。两席使用相同的对称特征，各自投票。

休息处模型用本席与队友公开的生命比例、是否满血、楼层、本席生命上限和牌组张数及几个交互项。把方向统一到“升级相对治疗”。模型没有满血必升级、低血必休息的规则。各组保持原来的隐藏信息限制。

分别用带 L2 正则的最小二乘拟合回报差。截距惩罚为 1，选路其他系数惩罚为 18，休息处为 9。部署时原动作的预测增量为 0，其他动作只有在预测增量为正时才可能替换它。在同一局多次调用后，后续状态可能已偏离单次干预训练样本。这是需要看整局消融的原因。

## 整局消融

先登记程序、训练方法、种子和五组配置。训练完成后重新计算两个评分器，固定全部部署参数，再跑开发与正式开局。开发组只查部署，不据此选权重。两个 AI 各操作一席，按索引奇偶交换优先席。

主指标均为从开局实际进入第二幕。四项比较分别是 `deck-E → joined` 以及 `joined` 相对 `new-route`、`new-rest`、`joint` 的三次替换。每项按 1,024 个开局计，用精确双侧 McNemar 检验，对四项作 Holm 校正。校正后 p 小于 0.05 且变化为正才报告正向证据。单组用 Wilson 95% 区间，差值另用 5,000 次按开局配对重抽的边际 95% 区间。每个开局的两席合计一个样本。

报告也核对先换新选路后再换新休息处、先换新休息处后再换新选路。二幕连胜、最远楼层、首领分组和这两个额外比较仅用于说明表现。两种策略可能以不同牌组和生命抵达首领，不能将条件胜率的差当作同一开场的战斗能力差。

## 本机复现

当前已提供程序和不依赖游戏的测试。开始正式复现前，请确认仓库已有 `docs/evidence/acts-choice-plan.json`。

先完成[离线宿主准备](ACTS.md#先跑两局自检)，使用游戏版本 0.115.0。每条命令单独运行。仅用一个低优先级宿主。`Fast` 需要已编译的本机校验库，可省略。`Until=32` 表示完整跑完这一批每一组的前 32 个开局，去掉后从已验证的批次继续。

```powershell
python -B -S tools\test_act_choice.py
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-qa';Fast=$true}
python -B -S tools\act_choice.py verify
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-train';Fast=$true;Until=32}
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-train';Fast=$true;VerifyOnly=$true}
```

QA 只用已有四个调试开局。训练数据在 `.local\acts-v2\choices-v1\train`。每批记录受理决策、各席视角下可替换的候选、原生计数和完整轨迹摘要。`VerifyOnly` 核对本机记录，不启动游戏。想在下一批前停下可创建 `.local\acts-v2\STOP`。保留中断前的记录，恢复时不改变已登记的开局。

### 分工和验证

首次发布者在 QA 完成后用 `python -B -S tools\act_choice.py register` 写入方案，运行训练前先同步到 GitHub。训练完成并复核后，以 `python -B -S tools\act_choice.py export --export train` 输出精简训练记录、拟合权重和部署登记。等公开权重就位后，其他电脑直接复算已发布模型，无需覆盖原作者采集时间。

```powershell
python -B -S tools\act_choice.py model
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-dev';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-test';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-test';Fast=$true;VerifyOnly=$true}
```

发布者用 `--export dev`、`--export test` 各导出一次，最后用 `python -B -S tools\act_choice_report.py --write` 写报告。公开成绩就位后，只看公共数据可运行 `python -B -S tools\act_choice_report.py`。单次训练的结果不能估计重新训练的波动。离线宿主也无法验证真实网络时延和联机状态一致性。

## 两个独立进程复跑同一批开局

预先指定组合 `joint`。测试分数发布后，按原优先席、原编号逐局核对全部 1,024 局。每个进程自己计算药水、选牌、地图、休息处和战斗的分数。请求只含本席的当前可见投影、药水数量与容量、公开阶段和顺序号。回复只含席位、顺序号与一个动作下标。不提供开局编号、干预计划或训练得分。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-twin';Until=32;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='choice-twin';Fast=$true}
```

首次发布者用 `python -B -S tools\act_choice_twin.py export` 导出核对记录。回执就位后，其他电脑可运行 `python -B -S tools\act_choice_twin.py verify`。这次重放只验证动作和成绩能否复现，不增加独立样本。
