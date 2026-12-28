# 评测与验收

## 口径

一项实验由游戏与宿主版本、双人阵容、模式、观察权限、调度、策略版本、采样设置、种子清单及统计分母共同定义。每局只产生一次团队结果。不同模式分表，跨模式保留相同的基础种子分组。部署主指标为冻结共享 actor 的 greedy@1。平分时按已冻结的本席语义顺序解决，禁止用隐藏 ID 或另一次模拟破平局。

`sampled_pass@8` 是一个游戏种子下固定初始优先权，8 次从头到尾独立采样，两席各自用私有随机流。成功指示为 8 局中至少有 1 局团队通关。严禁把 8 局当 8 个独立种子、把两席当两局、拿 greedy@1 套独立同分布公式或在游戏中挑未来最优动作。这也不构成理论可解性的上界。贪心重复八次与八次采样要分开。

## 种子登记

```powershell
python -B scripts/duo_eval.py panel --namespace duo-study-v1 --train 4096 --dev 256 --test 2000 --out panel.json
```

计数为每个模式复用的基础游戏种子数。4096 用于小试，大规模训练另行规划。按 `(namespace,split,index)` 生成规范的 12 位游戏种子，字母表 `0123456789ABCDEFGHJKLMNPQRSTUVWXYZ`。用 `duo_eval.wire_id(token)` 转为 RESET 数值，JSON 保留字符串，避免大整数舍入。`--fuzz-runs --seed-base` 用另一套标签派生，不能用数值前缀代替实际种子身份核对。QA 专用段从十进制 13661170750181222 起保留 256 个编码。额外探针、测试房间、开发课程和其他任务的种子也应进入外部排除清单。

- 划分先于任何训练。按基础游戏种子整体分配，两个模式、不同席位、所有重试和快照不能跨集合。完整集合无重叠后冻结指纹。增加训练规模会改变清单哈希，重新登记实验版本。只有命名空间相同且顺序固定，扩展 train 才保持原 dev/test 列表。
- 生成器可复现，SHA256 只检测文件变化。盲测还需访问控制、事前登记指纹、独立保管 test 列表，训练端只发放 train。重复调参使用 dev。盲测拆封后不再把该组用作下一次未见测试。明确披露历史公开权重的训练种子若不可知。
- `duo_groups.py --dist $dist --out "$work/groups" --runs 32 --lanes 8` 仅在 QA 段用未训练网络诊断相对信用密度。`mixed_seed_groups` 是同组既有成功也有失败的组数。首战和累计战胜数是不同诊断标签，不能写成通关率。

## 正式评测文件

每个 JSONL 文件仅含一个策略、一个模式、一个集合、一种评测方法和同一接口版本。每行表示一支队伍的完整尝试。以下代码以技能根目录作为 Python 模块搜索起点，可在该目录用标准输入执行。单独放在项目中时把技能根目录加入 Python 模块路径。真实运行须从采样器和结束事件填值。不能把示例或 QA 记录改名后送入正式评测。

```python
from scripts.duo_eval import sampler_pair

def make_row(panel, split, index, mode, method, trial, result, digests):
    token = panel["partitions"][split][index]
    return dict(
        mode=mode, ascension=10, characters=["SILENT", "SILENT"],
        method=method, split=split, panel_sha256=panel["sha256"],
        scope="seat_local", search=False, forced_hp=False, auto_gold=False,
        auto_single=False, team_votes=False, undo_end_turn=False, fallback=False,
        hidden=False, trained=True, diagnostic=False, shared_policy=True, n_actors=2,
        scheduler="alternate_on_joint_combat", first_priority=index % 2,
        seed=token, trial=trial, result=result,
        sampling_pair=None if method == "greedy@1" else sampler_pair(token, trial),
        **digests
    )
```

- 四个摘要字段为 `game_sha256`、`host_sha256`、`interface_sha256`、`policy_sha256`，均为 64 个小写十六进制字符。分别绑定原版程序集、宿主完整清单、输入输出与调度协议、实际加载的冻结 actor。接口摘要应覆盖词表和目录、白名单、动作顺序、选中逻辑、温度、采样算法、历史和自动化开关。维护可重算的外部清单。
- `mode` 只能取 Standard 或 Dread，`split` 是 dev 或 test。greedy@1 只有 trial=0，`sampling_pair` 为空。sampled_pass@8 使用 trial=0..7，每局两端按 `sampler_pair` 派生各自实际使用的流编号，不能只在写表时补填。对比不同模型时保持相同协议和初始优先权。
- `team_votes=false` 表示禁用一人代队投票，双方各投。`result` 为 win、loss、cap、abort、desync 或 invalid。除正常胜负外，脚本会拒发成绩。先完整报告异常及分母，再冻结修复版本重跑。不可择优补局或静默删除异常种子。
- 行内的元数据是声明。评分脚本可验证结构、一致性与索引，无法证明模型在运行时遵守声明。需要额外保存自测、权重加载记录、采样来源、公告版本和独立审计日志。
- PowerShell 写 JSONL 时使用 UTF-8，每行一个对象，摘要不要缩短。检查无 NaN、无二次序列化的布尔和整数。
- 重复字段名、非有限数、混合构建、缺失或重复试次都会拒发成绩。`--compare` 仅比较两份不同权重。相同权重、相同采样流的结果分歧应检查复现性和首个偏离事件。

```powershell
python -B scripts/duo_eval.py score --panel panel.json --split dev --mode Standard --method greedy@1 --rows baseline.jsonl --compare candidate.jsonl
python -B scripts/duo_eval.py score --panel panel.json --split dev --mode Dread --method sampled_pass@8 --rows dread8.jsonl
```

报告每个指标的成功种子数、总种子数、总尝试数、按种子计算的 Wilson 95% 区间。同一模式、同协议对照用相同基本种子，报告 B−A、改善/回退种子数和 5,000 次按种子配对 bootstrap 区间。全同结果时经验 bootstrap 可能退化。低样本或极端比例结合原始计数解读。模型多次独立训练的波动另列，配对种子区间不能代替训练重复。开发集用于选择，最终结论使用隔离组。

## 验收阶梯

| 阶段 | 必要证据 | 未通过怎样处理 |
| --- | --- | --- |
| 版本与规则 | 程序集、词表、目录核验，双同角色、模式、进阶与手动决策断言 | 固定版本，保存失败帧并定位差异 |
| 信息与时序 | 隐藏扰动不变、公开正对照变化、分席隔离、错步拒绝、复跑轨迹一致 | 停止使用该批数据，检查整条投影和输入缓存 |
| 执行覆盖 | 战斗、选牌、商店、营火、事件、宝箱、投票、死亡、过幕与双 Boss。强制覆盖单列 | 补最小测试，零命中不能算通过 |
| 学习 | 比例与梯度校验、单批拟合、恢复等价、短任务和完整训练曲线、多初始化及等预算消融 | 先查稀疏奖励、mask、旧策略偏差与失效样本，再扩算力 |
| 真联机 | 两台可合法加入的客户端，主客机双向、分歧定位、断线和重连、动作延迟与失败率 | 保留无头结论，禁止声称真机可用 |
| 成绩 | 冻结模型、隔离种子、无搜索、无接管、完整团队分母、独立结果校验 | 拒绝不完整数据，报告准确限制 |

另附每幕到达率、平均/中位层数、精英/Boss、领域、死亡或倒地分布、两席行动占比、首动优势、P50/P95/P99 延迟、非法/过期/回滚/超时及未支持动作数。归档运行命令、版本指纹、失败最小样本和排查结果。若测试改血、固定牌序、控制怪物或跳转房间，单列为覆盖证据。

## 估算开销

设 r 为实测每秒进入训练更新的有效事件，目标 N 事件，连续运行天数约 N/(86400r)。若训练使用有选择事件，分子分母都用有选择事件。与总宿主决策分开。报告预热、采样、投影、模型、更新、评测和重放开销。K 条同种子全局样本都计实际成本。先测 1 个宿主、批推理和峰值内存，再试 2 个宿主，只有吞吐上升且内存余量稳定时才继续。命中 CPU、RAM、显存或延迟瓶颈时分别调整环境数、缓存、长度分桶、microbatch 和更新比例。
