# 保留原路线，菜单和战斗专训能否一起生效

这是[五种遭遇实验](ACTS-ENCOUNTER.md)的补充消融，使用相同的 1,536 个开局，另加四份冻结配置。所有队伍的药水与奖励选牌策略相同。每局仍用一个宿主从正式开局打到自然胜负。两席分别观察，共享参数，每步只做一次前向。

[四组新增成绩和同开局核对](results-acts-cross/)已发布。四组共 6,144 次完整重置，加上复用的三组旧成绩，仍然只涉及 1,536 个不同开局。所有组的正式评测都不使用搜索。

## 补充比较的由来

查看[菜单开发集的 32 个开局](results-acts-choices/dev.json)时，单换休息处有 9 局过幕，同时换路线和休息处有 4 局过幕。样本太小，不能判断两种改动是否冲突。五种战斗专训又恰好都从 `joined` 的自然开场取样。新路线会改变遭遇、血量和牌组，可能影响战斗策略的表现。

据此在查看 1,024 局菜单测试成绩之前，以及正式训练和评测五种遭遇之前，单独[登记补充问题](evidence/acts-cross-plan.json)。不改原计划、任何模型权重或随机流。除开发集外，登记时已知前两批实验和本次菜单训练数据。新增配置用旧路线，前两列的区别只有五种战斗增量是否启用。

| 菜单配置 | 原战斗 | 启用五种专训 |
|---|---|---|
| 原路线、原休息处 | `joined` | `joined-combat` |
| 原路线、新休息处 | `new-rest` | `rest-combat` |
| 新路线、新休息处 | `joint` | `vs-early` |

前两行是这次补跑的配置，最后一行直接复用五种遭遇实验的两列原记录。六组都开启同一份 `ready-both` 整备。另复用 `deck-E` 作为综合比较的基准。不要把这张表和原面板当作两批独立样本。

## 预先登记的五项补充比较

1. `deck-E → rest-combat` 同看整备、休息处和专训的合计效果，保留原路线。
2. `joined → joined-combat` 查看专训在训练开场来源策略上的效果。
3. `new-rest → rest-combat` 只换休息处时，查看专训的效果。
4. `joined-combat → rest-combat` 固定专训，只换休息处。
5. `rest-combat → vs-early` 固定专训和休息处，只换路线。

主指标均为全部开局中实际进入第二幕的比例。每项使用双侧精确 McNemar 检验，这五项单独按 Holm 校正，只在校正后 p 小于 0.05 且净变化为正时标记补充正向证据。还列原四项和新增五项一起校正的敏感性检查，不更改原主分析。按队局配对重抽 5,000 次计算单项区间。比较专训效果在菜单间的变化时，每个开局的四个结果一起重抽。相互影响与二幕战果只作描述。

逐一核对同一行的战斗替换和相邻行的菜单替换，共七组首次分歧。第一处改变必须出现在对应的合法决策或可见目标战中。如果两组动作一致，轨迹及完整成绩也必须相同。

## 协作时怎么运行

先运行原五种遭遇测试并核对公开成绩，保留本机的 `joint` 和 `vs-early` 两个原始目录。然后在仓库根目录运行以下命令。

```powershell
python -B -S tools\act_cross.py verify
.\tools\quiet.ps1 acts Run -Options @{Phase='cross-test';Until=32;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='cross-test';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='cross-test';VerifyOnly=$true;Fast=$true}
```

发布者用 `python -B -S tools\act_cross.py export` 导出核对后的成绩，随后用 `python -B -S tools\act_cross_report.py --write` 生成报告。发布后可直接运行 `python -B -S tools\act_cross_report.py` 复算。独立进程复跑固定选择 `rest-combat`，仍然只核对动作和观察，不另计成绩。

## 两席和本机复盘

两个独立策略进程已重打 `rest-combat` 的 1,536 局，核对甲 317,895 步和乙 317,912 步，全部与参照一致。310 局进入第二幕，268 局连赢第二幕开头两战。见[逐批回执](results-acts-cross/seats.json)和[不同部署的核对与延迟](results-acts/WORKERS.md)。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='cross-twin';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='cross-steps';Game=$Game;Fast=$true}
python -B -S tools\act_followup_book.py cross --pck "$Game\SlayTheSpire2.pck"
```

固定宽度的两席进程把新路线的系数全设为零。此时所有新路线分数都与原首选打平，保留原选项，与关闭新路线等价。两个进程只拿自己的投影，仍然按当前可见敌人分配战斗模块。发布者核对后用 `python -B -S tools\act_cross_twin.py export` 导出，其他人用 `python -B -S tools\act_cross_twin.py verify` 复核。逐层总览需要本机原始记录，只有公开模型时可用[逐步复盘](ACTS-STEPS.md)。
