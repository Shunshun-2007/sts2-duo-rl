# 方法来源与迁移边界

## 先看证据属于哪款游戏

| 来源 | 可借鉴 | 不能据此外推 |
| --- | --- | --- |
| [ScryZero 代码](https://github.com/qualcone/scry-zero/tree/72e9bb988884768ef60834ac29138398bbb09b56) 与 [v0.1.0 权重](https://github.com/qualcone/scry-zero/releases/tag/v0.1.0) | 一代观者 A20，无搜索，宏观与战斗联合建模。作者报告 2,000 种子，贪心 85.5%，平均 49.61 层，第三幕到达率 92.8%，八次采样至少一胜 99.2% | 二代的难度、角色、多人机制、算力、目标胜率。约 53.2 亿步只描述该发布检查点 |
| [sts_lightspeed 分支](https://github.com/qualcone/sts_lightspeed/tree/9ba5ca8a94d350140aa0e4e981372b6bbf16bad1) 与 [一代联动](https://steamcommunity.com/sharedfiles/filedetails/?id=3864290537) | 快速环境与真机桥接解耦、状态对齐 | 一代 C++ 状态机、CommunicationMod 协议、观者词表和参数不能直接表示二代联机 |
| [SpireNet v2.2 发布数据](https://github.com/YuuLuo/spirenet/releases/tag/v2.2) | 二代 v0.114.0，静默猎手 20.39M 控制模块，作者标准单人 A10 千局 943 胜。可作为架构、词表与训练基础设施参考 | 不含恐惧，未给出本题双人胜率。模型具备多人字段不能证实其已学会配合 |
| [SpireHost 原生宿主](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/README.md) 与 [多席驱动](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/DRIVER-API.md#L1100-L1183) | 本机合法程序集、无头驱动、虚拟席位、重放和测试 | 补丁、假设与客户端差异须逐个检查。TEAM 传输不能直接作为分席观测 |
| [SpireNet 训练说明](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/docs/TRAINING.md) 与 [AlphaDefect 论文](https://arxiv.org/abs/2611.31076) | 小模型打底、异步批推理、EMA、迁移、按种子对照宿主与真机 | 上游吞吐来自多卡多核系统，不能按显存比例折算。含搜索监督或搜索执行的实验必须另列 |

涉及数值时优先使用对应发布页和版本，不把不同 README、开发集、盲测、示例运行混在一起。独立核对当前指令、分支和构建。以上引用只做迁移研究。

## 阅读 ScryZero 的最短路径

1. [网络](https://github.com/qualcone/scry-zero/blob/72e9bb988884768ef60834ac29138398bbb09b56/sts1ai/model.py#L107-L124) 与 [初始化](https://github.com/qualcone/scry-zero/blob/72e9bb988884768ef60834ac29138398bbb09b56/sts1ai/model.py#L268-L276)。按实体编码、从合法候选选动作。作者基线 d=256、5 层、约 15.27M。注意力值先按头门控，输出投影后再按通道门控，两个门均为 2σ，零初始化乘数恰为 1。由此可以从无门模型平滑增量实验。分布式价值用分箱概率的期望还原标量。
2. [整局分组](https://github.com/qualcone/scry-zero/blob/72e9bb988884768ef60834ac29138398bbb09b56/sts1ai/episode_groups.py#L8-L23)。先保留原始价值目标，按战斗和宏观分别标准化优势。只在宏观 actor 上加整局留一项。组内胜负全同会得到零相对信号。该方法不直接回答哪一位玩家应背负某次失误。
3. [更新](https://github.com/qualcone/scry-zero/blob/72e9bb988884768ef60834ac29138398bbb09b56/sts1ai/train.py#L1399-L1410) 和 [裁剪](https://github.com/qualcone/scry-zero/blob/72e9bb988884768ef60834ac29138398bbb09b56/sts1ai/train.py#L1491-L1511)。区分采样策略、冻结参考策略、新策略，分别处理采样偏差和近端裁剪。不要把 EMA、温度或探索混合悄悄当成当前策略。
4. [致死战定向自模仿](https://github.com/qualcone/scry-zero/blob/72e9bb988884768ef60834ac29138398bbb09b56/sts1ai/sil.py)。只收原致死遭遇的有效成功片段，按种子和战斗采样，限制极大负对数似然对梯度的影响。双人需要额外绑定两席局面、联机调度和权限。
5. [评测入口](https://github.com/qualcone/scry-zero/blob/72e9bb988884768ef60834ac29138398bbb09b56/sts1ai/evaluate.py)。将一次贪心、同种子多次独立完整推演以及搜索选优分开。作者发布的 EMA 推理文件不含完整的训练恢复状态。

## 文献到可检验的假设

- [PPO](https://arxiv.org/abs/1707.06347)、[GAE](https://arxiv.org/abs/1506.02438)、[协作 PPO](https://arxiv.org/abs/2103.01955)、[合法动作掩码](https://arxiv.org/abs/2006.14171) 支撑起点。当前方案把共享回合串成按提示推进的决策事件，是针对本环境的设计，不宣称原论文测试过本游戏。
- [策略更新解耦](https://arxiv.org/abs/2110.00641) 和 [DAPO](https://arxiv.org/abs/2503.14476) 分别启发参考策略与更宽正向裁剪。移植后检验 KL、饱和率、低频候选探索和整局胜率，不复制语言模型的其他规则。
- [HL-Gauss](https://arxiv.org/abs/2403.03950) 适合比较回归和分箱交叉熵。将 101 作为实验点，按实际价值范围调支持集。
- [留一基线](https://arxiv.org/abs/2402.14740) 与 [自模仿](https://arxiv.org/abs/1806.05635) 提供思想来源。ScryZero 的同种子宏观注入、致死战片段和限幅损失是特定实现。双人适配要单测组键、片段准入及遗漏偏差。

## 复用权重的决策

先冻结小型从零共享策略作为对照。只有在核对模型定义、原始预处理、输入特性、遮罩、词表、动作、角色控制模块和数值一致性后，才尝试迁移二代同角色参数。绝不把一代观者权重当作二代静默猎手的可加载检查点。

对于本次 v0.115.0，历史 v2.2 静默猎手权重使用旧 vocab/catalog 指纹和 flags 134216475。当前研究宿主会拒绝该 flags 组合。不要把掩掉未知位或宽松加载当成兼容验证。需要保留原始接口用于金标准比对，按类别和名称重映射未变实体，核对效果是否更改，新增词和双人关系显式初始化。缺少定义或对齐失败就停用该迁移分支。独立实验只复用可验证兼容的张量，重建优化器及 EMA，标记为迁移学习。明确记录许可和训练数据来源，未经授权不分发游戏文件或他人的权重。
