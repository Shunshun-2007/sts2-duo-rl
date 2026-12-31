# 药水和奖励选牌对练好的双静默猎手有多少帮助

首轮 640 个开局中，最初的基础策略、只加药水、只加选牌三组都没有进入第二幕，合并后也只有 3 局。用这样的起点很难知道这两个增量在较强策略上还有没有用。

看过[首轮](results-acts/)、[第一批战斗复验](results-acts-confirm/)和[菜单消融](results-acts-choices/)后，固定[补充比较](ACTS-CROSS.md)里已定义的 `rest-combat`。这套策略沿用原路线，加入整备、新休息处和五种战斗专训。在五种遭遇及其补充比较正式评分前，锁定下面的设计、六份配置、所有权重和新开局。训练开场、QA、开发集和早先的各批测试开局都排除在外。

[六组预登记方案](evidence/acts-factor-plan.json) · [2,048 个新开局](evidence/acts-factor-seeds.json) · [冻结的五种战斗参数](evidence/acts-encounter-test.json)

本机在四个 QA 开局上完成六组共 24 局，核对 12,511 步。四条单项评分对照和一条路线对照的首次分歧都落在允许的动作中。关闭两种评分的四局仍确认用药 11 次，说明关掉专用评分后基础策略仍有权喝药。QA 对局不计入正式成绩。

## 已核对的正式成绩

[六组结果](results-acts-factor/)与[两批独立测试对照](results-acts/REPEATABILITY.md)均可复算。六组各 2,048 局，总计 4,849,609 步。384 个批次中有一批 32 局用时约 8,249 秒，期间机器出现长间隔。此批在恢复后通过全部验证，保留在样本和总耗时内。按批次取速度中位数为每秒 244.4 步，按总耗时计算为每秒 169.5 步。

## 具体关掉什么

| 组别 | 药水评分 | 奖励选牌评分 | 保持相同的部分 |
|---|---|---|---|
| `no-extra` | 关 | 关 | 战斗、路线、资源整备和休息处 |
| `potions-only` | 开 | 关 | 同上 |
| `offers-only` | 关 | 开 | 同上 |
| `rest-combat` | 开 | 开 | 同上 |

- **药水**开关控制使用、丢弃、领奖及商店买药时的专用评分。战斗可以继续选择喝药，商店购物仍由原有模型处理。
- **选牌**开关同时控制通用奖励选牌和首幕首领前的选牌调整。开关关闭时，基础策略仍可拿牌或跳过。商店买牌、删牌、升级和战斗出牌不随之关闭。
- 两个额外参照组中，`deck-E` 沿用前一次战斗复验的策略，`vs-early` 在 `rest-combat` 上再换新路线。

每组从相同的 2,048 个新开局出发，标准 A10，双静默各操作一席。每次行动只按本席可见输入做一次确定性前向，不看种子，不搜索。所有局都打到自然胜负。从正式开局算实际进入第二幕的比例，不要求两名角色在每一步都存活。

## 预先指定的比较

1. `no-extra → rest-combat` 同时启用两个增量。
2. `offers-only → rest-combat` 保留选牌，再加药水。
3. `potions-only → rest-combat` 保留药水，再加选牌。
4. `deck-E → rest-combat` 复验整备、新休息处和五种战斗专训的合计变化。
5. `rest-combat → vs-early` 复验新路线。

每项按开局配对，统计从未过幕变成过幕和从过幕变成未过幕的队局。使用双侧精确 McNemar 检验，五项一起按 Holm 校正。净变化为正且校正 p 小于 0.05，才认为有正向证据。单组比例列 Wilson 95% 区间，差值按完整队局配对重抽 5,000 次得到各自的 95% 区间。单项相对全关的变化、两项交互和第二幕进度只作描述。交互量是有选牌时的用药增益减去没有选牌时的用药增益，同一开局四份结果一起重抽。

核对四条单项变化及最后一条路线变化。每一步在策略之外记录该决策能否触发相应调整。第一次分歧必须出现在对应的合法候选中，之前的机会记录须相同。四组还没分开时，最早一次变化必须在两个平行对照的同一步、同一个席位出现。逐帧机会记录只留在本机。公开表提供每项首次分歧的步号、席位和类型，首次步号从 0 开始，逐步网页从 1 开始显示。

## 怎么复现

先按[环境准备](ACTS.md#先跑两局自检)完成本机独立宿主和父模型导入。这项复验只需公开权重。先检查登记并在四个独立的 QA 开局上跑六组。可再试跑首批 32 个正式开局，最后两条命令分别续跑和只读核对，不重复计分。

```powershell
python -B -S tools\act_factor.py verify
.\tools\quiet.ps1 acts Run -Options @{Phase='factor-qa';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='factor-test';Until=32;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='factor-test';Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='factor-test';VerifyOnly=$true;Fast=$true}
```

登记文件是 `docs/evidence/acts-factor-plan.json` 和 `docs/evidence/acts-factor-seeds.json`。发布者用 `python -B -S tools\act_factor.py register` 首次写入，核对完整成绩后用 `python -B -S tools\act_factor.py export` 和 `python -B -S tools\act_factor_report.py --write` 导出。成绩发布后用 `python -B -S tools\act_factor_report.py` 即可复算报告，无需游戏。

[逐步复盘](ACTS-STEPS.md)使用 `factor-steps`。若已在本机跑过全部六组，执行 `python -B -S tools\act_followup_book.py factor --pck "$Game\SlayTheSpire2.pck"` 可生成逐层对照。离线复验只测当前固定权重的部署效果，不衡量重训波动，也没有测试真实网络联机。
