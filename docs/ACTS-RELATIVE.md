# 出牌意愿与选哪一张牌，分开学习有用吗

这是[精英与首领定向训练](ACTS-DUEL.md)进行中的一项补充实验。零增量和两种已训练参数化先分别完成检验。正式过幕率根据留出集计算，训练曲线只能帮助发现问题。

## 触发原因

第一套评分在每张可打出的牌上加一个有限幅的修正。第 189 至 192 次精英更新后，各批有效出牌候选的修正落在上限或下限附近的比例平均为 83.5%。这里的“附近”指绝对值超过限幅的 95%，按四批比例的算术平均计算。此时还没有读取开发局和测试局的结果。低生命、双方生命压力等特征可以同时抬高一手牌的分数。如果它们一起进了饱和区，不同牌之间的有效分差就可能缩小。这个推测仍需对照实验。

## 第二种评分只改了哪些地方

两种训练都用标准 A10 双静默猎手，同一份原策略、原始开场、输入、每个房间 6,062 个可学习参数和全零初始输出。每个房间各做 384 次 PPO 更新。开场顺序、同开场三路、两席的随机流起点、团队奖励、优化器和选型方法相同。每种方法各 9,216 条完整训练轨迹，动作不同会使总步数与耗时不同。

- 原评分对每个出牌候选分开加减分，单项增量经过一次双曲正切限幅。
- 拆分评分在已有线性系数中划出八个。这八个输入在同一个提示的所有出牌候选上相同，用于改变“出任意一张牌”相对其他动作的总倾向。其余参数决定打哪张牌、选哪个目标。
- 对后一部分先减去可打候选的平均值，再限幅。然后减掉出牌组在训练温度下对数总权重的变化。因此只改牌内排序不会额外改变整组出牌概率。只有一张牌可打时，该排序修正严格为零。
- 两个分量各有自己的限幅。最终单项分差可能超过原评分的单项上限。这个对照测的是整套评分方式及其训练结果，不能进一步拆成某一条公式的单独效果。非出牌候选始终保留原分数。

训练时允许同开场独立采样。确定性部署仍然一次前向，在所有合法动作中取最高分。没有增加规则代打、试出牌、额外抽牌信息或敌方未来动作。

## 两次验证各回答什么

原来的 2,560 个独立开局仍按原计划比较不加新模块、只加精英、只加首领、两个都加。补充实验另锁定 [1,536 个独立开局](evidence/acts-relative-seeds.json)，与前面所有训练、开发和测试分区互斥。共五组、7,680 局。

| 名称 | 精英战 | 首领战 |
|---|---|---|
| `rest-combat` | 先前基线 | 先前基线 |
| `absolute` | 原评分专训 | 原评分专训 |
| `relative-elite` | 拆分评分专训 | 原评分专训 |
| `relative-boss` | 原评分专训 | 拆分评分专训 |
| `relative-both` | 拆分评分专训 | 拆分评分专训 |

沿用原来的 384 个开发开局和已经登记的精英、首领选择分。每种方法在各自第 192、384 次更新的指数移动平均中选分数较高者，同分取后期。再分房间比较两种方法的优胜者，同分保留原评分。由此在接触补充测试前明确一个部署组合。开发集重复用于选型，不计作独立验证。

在新开局上预先指定五次比较，分别为基线对预选组合的过幕率、全原与全拆分的过幕率、仅改精英公式的首次精英胜率、仅改首领公式的 12 回合内首领胜率，以及基线对全原的过幕率。若预选即全原，最后一项改为基线对全拆分。五项一起做 Holm 校正，使用双侧精确 McNemar 检验。每对比较按同开局进行，精英和首领的局部比较要求战前摘要完全一致。

## 同伴如何核验

在仓库根目录使用 PowerShell 7 和[原实验的独立宿主](ACTS-DUEL.md)，先复核训练开场库。两类训练依次在本机运行，保留各自优化器与原始记录。全量训练的预算复核需要已经发布的原评分训练证据。

```powershell
python -B -S tools\test_act_relative.py
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-selftest'}
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-qa';Fast=$true}
python -B -S tools\act_relative.py register
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-train';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-train';Fast=$true;VerifyOnly=$true}
python -B -S tools\act_relative.py verify
```

用 `.local/acts-v2/duel-v1/STOP` 可在批次边界暂停。检查点与本地日志在 `.local/acts-v2/duel-v1/relative/`。不需要启动游戏界面或 Steam 联机。

## 依次验证开发集与补充测试集

先完成原评分的开发集复验。补充流程重打相同的旧基线开发局，并要求与第一次开发集逐局一致。两方法在开发集上分别完成选型。补充测试不使用第一次独立测试的轨迹或成绩。

```powershell
python -B -S tools\act_relative_report.py train
python -B -S tools\act_relative_eval.py register-dev
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-dev';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-dev';Fast=$true;VerifyOnly=$true}
python -B -S tools\act_relative_eval.py verify-dev
python -B -S tools\act_relative_report.py dev
python -B -S tools\act_relative_eval.py register-test
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-test';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-test';Fast=$true;VerifyOnly=$true}
python -B -S tools\act_relative_eval.py verify-test
python -B -S tools\act_relative_report.py test
```

只复算公开结果时，执行带 `verify` 的 Python 命令和三条 `act_relative_report.py` 命令即可。首次从已核验摘要生成报告时，报告命令末尾可加 `--write`。报告位于 `docs/results-acts-relative/`。两次测试都从真实重置打到胜负，全部开局进入分母，不补局择优。

## 在两席独立进程中复验预选组合

先用 `relative-qa` 保存的临时权重核对两个房间的投影，正式测试后再从预选组合的第 0 局起，连续重打前 256 局或所有 1,536 局。验证时两个进程共享同一个权重摘要，每席只接收自己的观察与公开阶段标签。没有真联机操作。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-twin-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-twin';Until=256;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-twin';Until=256;VerifyOnly=$true;Fast=$true}
python -B -S tools\act_duel_twin.py verify --relative --until 256
.\tools\quiet.ps1 acts Run -Options @{Phase='relative-steps';Fast=$true;Game=$Game}
```

三条带 256 的命令省略局数参数可核对全部。最后一条生成只保存在本机的中文复盘，`$Game` 指本机游戏目录。局部战斗对比的两边都接受过定向训练。整局例子比较旧基线和开发集预选组合，同时挑选正反例。

## 在自己电脑上任选开局对照

等两套方法的开发集选型和测试登记文件都发布后，可以先按上面的说明准备独立宿主，再运行下面的命令。这里直接使用已选权重，不会重新训练。把 `$Game` 指向自有游戏安装目录。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-custom';Fast=$true;Game=$Game;Seed='001E11TEA100'}
.\tools\quiet.ps1 acts Run -Options @{Phase='duel-custom';Fast=$true;Game=$Game;Seed='001E11TEA100';Index=1;Models=@('absolute','relative-both')}
$Latest = Get-ChildItem .local\acts-v2\duel-v1\custom -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -B -S tools\act_duel_custom.py verify --folder $Latest.FullName
```

种子使用 12 位数字和大写字母，略去 I 和 O。编号默认 0，偶数猎手甲优先，奇数猎手乙优先。默认对照原策略 `rest-combat` 和按开发集选出的组合 `selected`。可指定一至两项。单独启用原评分的一项可选 `elite` 或 `boss`，两项都启用可选 `duo`，与 `absolute` 相同。只替换精英、只替换首领、两者都替换成拆分评分分别用 `relative-elite`、`relative-boss`、`relative-both`。同一策略的两个别名不能互相比。

命令打印 `timeline.html` 的本地位置。在浏览器中打开后可跳转到第一处选择不同的动作。自选开局写到 `.local/acts-v2/duel-v1/custom/` 下的独立目录，既不计入正式成绩，也不用于选模型。核验命令检查记录、原生计数、策略身份与页面是否相符。数据和中文名称留在本地。
