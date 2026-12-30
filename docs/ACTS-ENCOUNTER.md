# 标准 A10 双静默猎手的五种遭遇专训

当前为训练和评测脚本。正式计划登记、权重、独立成绩和两席复跑记录分步发布，各步在对应的文件就位后才可复核。

目标是让两名猎手从正式开局走过第一幕，进入第二幕后再连赢开头两战。两席读取各自的局部状态，共用同一份参数。每步一遍前向，从合法候选里确定性地选最高分。所有正式对局都跑到自然胜负，不在首领或第二战结束时截断。

## 为什么选这五种敌人

在[上一批 2,048 个独立开局](results-acts-confirm/)里，`deck-E` 有 657 局在见首领前败给精英。其中 185 局止于异蛙寄生虫，174 局止于花园幽灵鳗。两者合计 359 局。这是失败次数，不能当成遇到它们时的败率。

第一幕首领中，同族神官与两名信徒只赢了 11 / 192，乐加维林族母赢了 21 / 204。过了第一幕后没能连赢二幕开头两战的 69 局里，54 局最后一战是地道虫。

据此在看到选路实验的开发与测试成绩之前，指定以下五组。上一批只用来确定方向。训练和本次正式测试都不使用那批局的状态。

| 组 | 新增内容 | 何时起作用 |
|---|---|---|
| `deck-E` | 原有用药、选牌、分阶段战斗和原整备 | 全程作为基准 |
| `joint` | 换整备，启用[配对训练的选路与休息处](ACTS-CHOICE.md) | 第一幕首领前 |
| `vs-elite` | 再加异蛙寄生虫、花园幽灵鳗两种战斗策略 | 第一幕首领前，敌人仍可见 |
| `vs-boss` | 再加同族神官、乐加维林族母两种战斗策略 | 第一幕首领战，敌人仍可见 |
| `vs-early` | 再加地道虫战斗策略 | 第二幕前两场战斗，敌人仍可见 |

每个战斗模块从原阶段的 `deck-E` 参数继续训练。模块只替换对应的战斗增量分数。其余候选保留原分数，出牌调整可能间接影响用药或结束回合。当前策略用公开战斗阶段和当前存活的敌人标识来分配模块，不按种子、房间编号、未来招式或训练时的胜负选择。没有看到该敌人时立即恢复原阶段策略。两名猎手都用相同的分配逻辑。

## 如何训练

1. 读取选路实验训练区的 1,536 局 `joined`。逐批核对原生记录、策略、座位、对局摘要与公开成绩。同一种敌人在同一局只取第一个符合阶段的开场。训练集可能反复出现同样的开场。
2. 每种敌人做 128 次更新。每次挑四个不同开场，每个开场跑三条**团队**采样轨迹。每次从新开局开始，逐步重放该队之前已被宿主接受的动作。到达目标战时核对历次开场、两席优先顺序、合法动作表及观测摘要。目标外的前缀不进入 PPO。
3. 仅在这场战斗、目标仍可见、有多个合法动作且至少能打出一张牌时采样。药水或结束回合也可以被选中。离开这个窗口后，用冻结的 `joined` 打到自然胜负。每种敌人 1,536 局，共 7,680 次训练重置。所有模块分别训练，不在某个模块训练期间更新其他权重。
4. 公开状态的团队基线用前几批数据做岭回归。标准化后的短期回合收益占 46%，整场收益占 21%，整局进度占 5%，与同一开场另两条轨迹的团队差异占 28%。最后一项先用战斗胜负、损伤进度、战后生命和后续进度打分，再减去另外两条的平均得分。遇到敌方生命不全时，只在计算训练标签的副本中延用上次可见值，尚未观察到时取零，同时单独计数。策略输入保持原样。
5. PPO 裁剪下限 0.80、上限 1.24，每批最多 5 个梯度步，KL 超过 0.025 就停止该批后续迭代。每四次更新核对原生计数和优化器状态，提交一个可续跑的批次。只导出最后一次 EMA，不按训练或测试胜率选择更新步。

## 如何比较

每一组都跑同一批新的 1,536 个开局，共 7,680 局。五组公用开局与两席初始顺序。三组相邻的战斗替换还须逐局检查首次动作分歧，分歧前的目标战开场必须相同。即使没有遇到目标，也保留在全体开局的分母里。

| 事先确定的比较 | 主要指标 |
|---|---|
| `deck-E` → `vs-early` | 加入菜单与五项专训之后，进入第二幕的比例 |
| `joint` → `vs-elite` | 单换两种精英战之后，进入第二幕的比例 |
| `vs-elite` → `vs-boss` | 再换两种首领战之后，进入第二幕的比例 |
| `vs-boss` → `vs-early` | 再换地道虫之后，从开局到赢下二幕前两战的比例 |

四项都按整局配对。取两侧结果相反的开局做双侧精确 McNemar 检验，四项一起用 Holm 校正。只有变化为正且校正 p 小于 0.05 才记为有正向证据。另列各组 Wilson 95% 区间，差异按开局重抽 5,000 次，给出边际 95% 区间。固定种子面板不衡量重新训练的波动。

局部战斗另列匹配开场数、动作变更数、目标战胜负与后续进度。按该比较里首先遇到的目标类型分组，一局在单个比较里只计一次。遇到目标之后去往的其他房间也可能发生变化。局部战胜率和过幕率应分别解读。

## 本机复现

先完成[环境和低负载设置](COOP.md)以及[选路训练](ACTS-CHOICE.md)。从仓库根目录运行。普通协作者只需要校验已登记的计划。重新训练还需要本机 `.local/acts-v2/choices-v1/train/joined` 的训练记录与公开参考一致。禁止借用测试对局补足训练开场。

```powershell
python -B -S tools\test_act_encounter.py
python -B -S tools\act_encounter.py verify
.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-train';Until=4;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-train';VerifyOnly=$true;Fast=$true}
```

`encounter-qa` 用隔离目录验证五种遭遇的训练、初始权重等价性和菜单组合，不写入正式训练。`Until=4` 对每种敌人分别做前四次更新，去掉后从已核对批次继续。运行中若要停下，在 `.local/acts-v2` 下新建空文件 `STOP`，程序会在安全边界停下。继续前移除该文件。单主机，低优先级，CPU 运行。

研究发布者在首轮正式训练前运行 `python -B -S tools\act_encounter.py register`。训练复核完成后运行 `python -B -S tools\act_encounter.py export`，锁定权重后再跑测试。已有发布文件时命令只接受一致的证据。硬件不同导致重新训练结果不同，应保留在独立实验目录，不覆盖原发布记录。协作者直接使用已发布的权重就可以跑评测，不需要本地训练记录。

```powershell
python -B -S tools\act_encounter.py model
.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-test';Until=32;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-test';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-test';VerifyOnly=$true;Fast=$true}
```

发布者核对完整批次后运行 `python -B -S tools\act_encounter.py scores` 和 `python -B -S tools\act_encounter_report.py --write`。公开分数就位后，其他电脑可直接用 `python -B -S tools\act_encounter_report.py` 重算结果，无需安装游戏和 PyTorch。

## 两席分进程

想直接看出牌，可以先用[两局逐步对照](ACTS-STEPS.md)重跑一组同开局。用“专训出牌”按钮跳到目标模块生效的决策。若保留了本机全量测试，还可以用 `python -B -S tools\act_followup_book.py encounters --pck "$Game\SlayTheSpire2.pck"` 汇总逐层记录。

用 `.\tools\quiet.ps1 acts Run -Options @{Phase='encounter-twin';Fast=$true}` 复跑 `vs-early` 的同一批队局。两个进程各自从本席可见的敌人标识选择权重，主机不会告知应该调用哪种敌人的策略。每次答复只有席位、顺序号与动作下标。核对完整对局摘要、每席调用数和宿主计数。发布者运行 `python -B -S tools\act_encounter_twin.py export` 后，可运行 `python -B -S tools\act_encounter_twin.py verify` 验证。离线复跑不增加独立样本，也不能替代真实联机测试。
