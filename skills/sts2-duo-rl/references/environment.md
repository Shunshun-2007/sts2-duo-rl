# 双人环境、可见性与联机

## 1. 固定研究基线

先读 [H5 多席约定](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Obs/SCHEMA-ERRATA-H5.md)、[协议校验](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Obs/Protocol/ProtocolServer.cs#L320-L384)、[上游保真度说明](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/FIDELITY.md)。这里固定 Windows，SpireNet `192d5c650e8156481db515c67fc5fa182e6c7a13`，本机游戏 v0.115.0 / `5b7e59a8`，游戏 SHA256、词表和目录见 [配置](../assets/duo-silent.json)。

使用 `git rev-parse HEAD` 与 `Get-FileHash -Algorithm SHA256` 复核。其他版本先另开目录，比较 API、规则、序列化、公开状态和依赖。对每一项漂移保留最小反例，重建词表和目录并审查语义，更新显式版本契约，重新跑下文各层。旧模型不能靠跳过指纹检查来迁移。

### Windows 复现

以下命令在本技能根目录执行。`$game` 取本机正版 Steam 安装根目录，`$py` 指向已有 NumPy 的 Python 3.12 可执行文件。使用新目录，准备 Git、.NET 9 SDK，首次恢复依赖可能需要网络。宿主不需要 Steam 进程，不调用真实玩家进度。保留通过验证的工作副本时，可以直接使用它的 dist。

```powershell
$game = 'E:\SteamLibrary\steamapps\common\Slay the Spire 2'
$py = (Get-Command python).Source
& $py -B -c "import numpy as np; print(np.__version__)"
$work = Join-Path $env:TEMP ('sts2-duo-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$checkout = Join-Path $work 'spirenet'
git clone --no-checkout https://github.com/YuuLuo/spirenet.git $checkout
git -C $checkout checkout --detach 192d5c650e8156481db515c67fc5fa182e6c7a13
& ./scripts/build_host.ps1 -Checkout $checkout -Game $game -Python $py -Label local-duo
$dist = (Get-ChildItem "$checkout/host/dist" -Directory).FullName
& $py -B scripts/selftest.py --checkout $checkout
& $py -B scripts/check_host.py --dist $dist --out "$work/checks" --full --include-fixtures
& $py -B scripts/duo_probe.py --dist $dist --out "$work/main" --runs 64 --check-frames 10000 --verify-all --gradient-audit
& $py -B scripts/duo_probe.py --dist $dist --out "$work/replay" --runs 64 --check-frames 0 --verify-all
& $py -B scripts/compare_probe.py --main "$work/main" --replay "$work/replay" --strict
```

逐条确认成功。可先去掉 `--full --include-fixtures` 并降为 4 局。构建脚本拒绝已有产物的目录，`duo.patch` 用 LF 保存。它在专用副本内应用 [本地补丁](../assets/spirehost-v01150/duo.patch)，核验游戏与本地化包，生成编译期引用，编译后合并导出 vocab 与 catalog，核对散列和问题数，再以 `-NoBuild` 封装校验。不能重编译覆盖刚生成的表。仅保存补丁、[MIT 许可](../assets/spirehost-v01150/SpireNet-LICENSE.txt)、元数据和诊断结果供分享。本机构建目录包含游戏内容，勿公开上传。

迁移内容包括版本与本地化指纹、内存测试档统计、伤害预览/毒/旋律相关 API、可选手动金币和回环、双猎手专用扰动检查。`protocol_mp` 的未知位负例原选 bit 8，现该位已有 Forecast 语义，改测 bit 30。`calc_shiv` 使用新导出指纹，保留原有行为断言。其他角色、搜索、全量 CALC 等旧测试未一并迁移。该补丁仅覆盖当前研究范围。

### 两套配置

| 维度 | 标准 A10 | 恐惧 |
| --- | --- | --- |
| GameMode / 进阶 | Standard / 10 | Dread / 10 |
| 服务 | `--serve --manual-gold --wire` | 在左侧命令追加 `--dread` |
| RESET | 两个 SILENT 的角色词表 ID，TEAM，flags 2118 | 同左，发往独立 Dread 进程 |
| 断言 | 两席角色、难度、模式、无自动决策 | 同左，另核对当幕领域、过幕诅咒与 Boss 状态 |

不要用 A11 代表恐惧，也不要把 `--lineup`、`--ascensions` 这类驱动参数当成服务 RESET。2118 = 2（战斗地图）+ 4（战斗牌组）+ 64（逐席投票）+ 2048（已知抽牌位置支持）。参考策略仍然不读抽牌位置。禁用隐藏抽牌扩展、预测与 CALC、撤回结束、代选单一动作。手动金币需要本地适配版本的 `--manual-gold`。CLI 驱动另设 `--team-votes false --auto-single false --auto-gold false --undo false`。这保留各席投票，未取消投票。

## 2. 核对双人游戏语义

以下来源为 v0.115.0 本机程序集中的类型和方法。换版本重查，不能把数值硬编码成策略决策。

- `AscensionLevel.DoubleBoss` 对应 10。`DreadRunModel.BeforeActEntered` 赋予当前领域，`ActModel.DominionBossEncounter` 通过房间集合确定对应 Boss，第二 Boss 存在时需核对其优先级。`AfterActEntered` 在第一幕之后对每位玩家调用加入进阶之灾的流程，要尊重替代/阻止诅咒的效果。`BeforeRoomEntered` 进入对应 Boss 时移除领域，查 Boss 自身机制。禁止用宿主私有对象推断玩家尚不知的 Boss 和领域。
- 对照 `NTopBarBossIcon.RefreshBossIcon` 的悬停提示核验当前领域。`RoomSet.DominionBoss` 取第二 Boss，若无则取第一 Boss。被移除后的领域不能继续编码为生效。H5 提供当前幕 Boss 字段，但本探针仅取模式，未实现完整领域表示。生产版须逐场核对可见状态、激活与消失时刻。调试遥测不可直接作为输入。
- `NMultiplayerHostSubmenu` 有恐惧入口。`StartRunLobby` 对加入者检查 DreadEpoch，`ProgressSaveManager` 和当前[官方更新](https://steamcommunity.com/app/2868840/announcements/?l=english)给出正常新解锁所需的全角色 A10 条件。承认既有已解锁进度。两端单独核验合法解锁、可选双同角色、房规和角色轮换。测试档不能说明真实账号可以建房或加入。
- `Creature.ScaleHpForMultiplayer` 与 `MultiplayerScalingModel` 的通常路径为基础敌人 HP × 人数 × 幕系数。两人时第一幕通常 2.2 倍，第二幕 2.4 倍，第三幕普通 2.4 倍、Boss 2.6 倍。原生取整、特例与获得格挡的修正由宿主结算。重叠输出、防守和打断都要重新估计。
- `Silent` 初始模板为基础 70 HP、99 金、5 攻击、5 防御、中和、生存者与蛇之戒。读取实际 A10 开局，不假设基础 HP 等于现有 HP。`RingOfTheSnake` 针对持有者首轮额外抽 2。游戏对两位同名角色仍按玩家身份分开处理牌、遗物、药水与随机流。
- `Neutralize` 未升级 0 费 3 伤害和 1 虚弱，`Survivor` 未升级 1 费自身 8 格挡再弃 1 张。`BladeDance` 受持有者手牌上限影响。`PoisonPower` 查原生侧切换时点及相关能力。避免把行动次数当毒触发次数。`WeakPower` 的实际伤害预览要按受击者与遗物核对，不以单一伤害值覆盖两席。

## 3. 建立可见性防线

H5 多人 `view_mode=1` 会被拒绝。TEAM 是内部传输帧，含两席手牌和动作。部署端不应接收同伴私有帧。开发时对比本机 `NMultiplayerPlayerState`、`NMultiplayerPlayerExpandedState`、持有人界面和双方实机截图能看到的字段。缺乏依据时遮蔽，保留白名单版本。禁止从第三方看牌扩展推定原版权限。

| 信息 | 分席 actor | 训练 critic 与记录 |
| --- | --- | --- |
| 自身手牌、牌堆公开多重集、自身选牌与合法动作 | 按实际公开位置或无序集合，打乱不可知顺序 | 首版 critic 仅取双方共同可见部分，独立批处理 |
| 队友 | 只给可核对的生命、格挡、能量、存活、准备、手牌数量和已公开行为 | 禁止将对方私牌、候选数、独有提示或私有记忆送进另一席 |
| 敌方与地图 | 仅揭示的生命、状态、意图、房型、投票、已公布领域等 | 私有随机数、下一个意图、奖励、未揭示房间一律排除 |
| 种子、绝对 ID、原始行号、填充长度、运行时间、版本、回放句柄 | 不输入网络。重建局部引用，把玩家目标写作自己/队友 | 只保存在隔离的运行清单和校验通道 |
| 当前决策 | 仅当前席自己的合法候选及其可见效果，候选顺序按本席稳定规则 | 整局奖励、未来标签仅作为目标，不能回流成状态特征 |

宿主扰动测试覆盖未来 RNG、隐藏抽牌顺序、投票等。TEAM 中改变队友牌理应改变原帧，此为宿主正对照。再独立改变队友牌身份、费用、顺序、候选数、绝对行位置，要求己方投影和 logits 完全不变。己方生命变化应能到达编码器。生产网络扩展时把这个测试扩展到所有提示、历史、batch padding、排序和采样。用同一私有数据的两份环境只改变隐藏信息，复核合法候选、时间和发言权，防止侧信道。当前脚本仅验证部分战斗观测和合成样例。

## 4. 行动与联机验收

1. 单席提示必须由指定席应答。联合战斗出现 `ACTING_SEAT=-1` 时用公开优先权，双方可动则交替，只有一方可动则由该席响应。第一优先权按独立试验序号平衡。不要用 Q 值、手牌内容、候选数量、网络快慢择席。无需显式行动的等待不能成为有奖步。
2. 对本席的候选行打分。解码保留 `(episode, step, owner, local_index) → host_index` 的单次绑定。卡牌实例、目标、弃牌选择、可跳过、多选确认为独立候选。MEND 的 AUX=0 可能是合法的第 0 席。不能把 0 视为通用缺失。动作接受后销毁映射并重新观察。验证错步号、错索引的拒绝与原帧重发。异常时丢弃不可靠片段。
3. 例子中甲先打中和，目标状态改变。乙拿新观测，打生存者会触发乙的弃牌提示，乙继续回答。返回联合决策时甲才恢复优先权。若目标已死、队友倒下或有人结束，按新候选继续。`CombatManager.AllPlayersReadyToEndTurn` 负责过回合。不能把一席结束当成全队结束。
4. 地图和宝箱分席选择，分歧由原生规则结算。事件、商店、奖励、营火分别处理可见性与等待。观察 `MapSelectionSynchronizer`、`ActionQueueSynchronizer.RequestEnqueue` 和 `PlayerChoiceSynchronizer`，记录请求、主机接受、应用完成和下一提示的顺序。处理嵌套提示时允许原动作等待选择，不把“最终完成”当成提示入队的前置条件。
5. 真机采用一端一个本地代理和相同校验和的权重，按 NetId 绑定席位。公开调度令牌只含局号、单调序号、可公开的当前执行者等必要同步信息，不能交换私有 logits。独立房间验证主客机互换、同目标竞争、双结束、取消、重连、投票冲突、过幕诅咒和终局。超时先对账，重复包幂等，禁止盲重放可能已经受理的动作。故障记录脱敏。不能通过读取远端私有状态或替两席直接改状态来恢复。
6. 先静默观察，不发送动作。对齐真实客户端公开状态、合法候选和同一动作后继，包含冷门房间和存读档。再经双方同意在私有测试房做受控执行。记录首个分歧、公开状态签名、动作语义、版本、延迟、掉线与恢复。一个进程的 `--wire` 仅做序列化往返，未验证 Steam 延迟、跨进程一致性、房间解锁或客户端模组兼容。
