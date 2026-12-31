# 两台电脑怎么复盘同一局

对比当前推荐的标准 A10 组合 `rest-combat`，请用[任意种子试跑](ACTS-STEPS.md#用任意种子试跑推荐策略)。它使用新版独立宿主和完整的药水、选牌、整备与战斗权重。下面的 `play.ps1` 用于较早的标准与恐惧模型。

先完成[安装](../README.md)。在仓库根目录用 PowerShell 7 运行命令。复盘在本机启动离线无头宿主，与游戏客户端、Steam 和存档无关。下方命令只用公开权重。首次运行时会从本地仓库的 `models/a10` 核验并复制所需模型到 `.local/published`。

## 一台电脑先看差异

```powershell
.\tools\play.ps1 -Models prior,full-9101 -Mode Standard -Seeds 000DU0LAB001,000DU0LAB002 -Dest .local\compare-standard
.\tools\play.ps1 -Verify -Dest .local\compare-standard
```

打开 `.local\compare-standard\replay.html`。用“首个分歧”定位首次不同的合法动作，再用“切换同种子模型”看另一套模型如何给候选打分。还可以按第四战、精英战、可见荆棘、商店、首领或末步跳转。发生分歧后，两个模型即使处于相同步号，也可能处于不同的局面。

表中的“修正前”取同一帧上冻结菜单分支的输出。“得分”是最终策略分数，只能在本次请求内排序。分数不代表胜率。仅展示当前席的手牌、合法选项和可见状态。生命与金币的变化取自宿主回执，一次动作还可能触发自动结算或敌方行动。

## 先看两局打到首领的记录

这是从固定模型开发评测中挑出的两个例子。两局各赢了七场战斗，其中有一场精英战，都在第 16 层败给第一幕首领。原始模型在相同的种子上分别只走到第 11 层和第 6 层。两局按进度挑选，不能据此估计胜率。

| 对局 | 旧模型 | 新模型 | 建议先看 |
|---|---|---|---|
| 标准 A10 · `UVBNNCU8FT3E` | 第 11 层，272 次操作 | `full-9101` 第 16 层，641 次操作 | 第 14 层打赢精英，两人只剩 7 血和 1 血。再看进首领战时补回多少 |
| 恐惧 A10 · `KPKL6RSKLJ9Y` | 第 6 层，166 次操作 | `dread-9101` 第 16 层，497 次操作 | 第 14 层战后只剩 2 血和 7 血。首领战开始时两人合计有 51 血 |

在本机读取中文名称时，把 `$Game` 改成自己的安装根目录。两局都按原评测的索引启动。两人同时可行动时，二号优先。输出写入新目录，原来的训练和评测记录不会改变。

```powershell
$Game = 'D:\SteamLibrary\steamapps\common\Slay the Spire 2'
.\tools\play.ps1 -Mode Standard -Models prior,full-9101 -Seeds UVBNNCU8FT3E -Start 13 -Game $Game -Twin -Dest .local\parallel-UVBNNCU8FT3E
.\tools\play.ps1 -Mode Dread -Models prior,dread-9101 -Seeds KPKL6RSKLJ9Y -Start 123 -Game $Game -Twin -Dest .local\parallel-KPKL6RSKLJ9Y
```

打开对应文件夹里的 `replay.html`。先选择新模型，跳到精英战和首领战，再切回旧模型看第一次分歧。两台电脑可通过 `games.csv` 的 `trace` 核对结果。训练时随机抽样的动作无法仅凭最终权重和种子还原，复现时优先用这里的固定模型记录。

以下两条命令用 Python 标准库对照仓库中原来的逐局成绩。它们会核对两次离线运行、本地文件和选择记录，再检查模式、策略权重、种子索引、优先席、两席操作数、最终遭遇和完整轨迹摘要。只有本来就在相应评测表内的对局能通过。复现不增加样本量。

```powershell
python -B -S tools\check_replay.py --result .local\parallel-UVBNNCU8FT3E --split dev --twin
python -B -S tools\check_replay.py --result .local\parallel-KPKL6RSKLJ9Y --split dev --twin
```

例如第一局，两套模型都到第 11 层打同一类敌人。旧模型之前已经打过精英，带着 1 血和 24 血进场。新模型在第 10 层休息，两人满血进场，打完还剩 65 血和 66 血。路线和出牌都发生了变化，仅凭这一局不能把差别归因于某次选牌或休息。

## 两台电脑各自验证两个独立进程

```powershell
.\tools\play.ps1 -Mode Dread -Models mixed-9101 -Seeds 000DU0LAB001,000DU0LAB002 -Twin -Dest .local\compare-dread
.\tools\play.ps1 -Verify -Dest .local\compare-dread
Import-Csv .local\compare-dread\games.csv | Select-Object model, mode, seed, priority, act, floor, wins, steps, trace
```

两台电脑分别执行同一组命令，核对相同模型、模式、种子、先手和 `trace`。同一个种子需要使用相同的先手次序。`-Start 0` 表示第一个种子在双方都能行动时从席 0 开始，下一局从席 1 开始。`-Start 1` 可交换这两个起点。复盘页用“席 1”和“席 2”显示程序的席 0 和席 1。

`-Twin` 先用单进程记录原始策略分数，再从开局独立重跑双进程。两个子进程各加载同一份权重，每次仅收到当前席的输入、请求序号和协议标识，只返回所选下标及对应席位和序号。两次运行的动作、全程摘要、分席计数和终局都需一致。网页中的分数来自单进程参考运行。两次运行分开执行，决策时不互相参照。

## 可选参数与文件

- `-Models` 接受一个或两个模型名。`prior` 是历史模型。模型名取自[发布索引](../models/a10/index.json)。要使用自己的训练目录，另传 `-Out .local\pair`，目录中应有对应的 `train/<模型名>/final-ema.pt`。
- `-Mode Standard` 和 `-Mode Dread` 都使用双静默猎手 A10。`-Seeds` 接受 12 位大写 34 进制种子，允许数字与英文字母，去掉 I 和 O。默认是示例中的两个种子。自选种子、重复验证和改先手后的对照都不进入正式统计。
- `-Game "D:\SteamLibrary\steamapps\common\Slay the Spire 2"` 只从本机匹配版本的原版程序包中读取本轮出现的短名称。省略时直接使用英文标识。若构建了 `.\tools\duo.ps1 Native`，可加 `-Fast`。
- `-Dest` 指定新的输出目录，不传则创建唯一目录。记录包括 `replay.html`、`games.csv`、`review.json`、本地名称表、压缩轨迹和宿主日志。`-Verify` 只用 Python 标准库校验文件摘要并重建时间线，无法证明远端电脑如何生成文件。请只交换简表和摘要，本地日志及提取名称不要提交到公共仓库。
- 诊断操作不支持训练、重采样取优或修改游戏状态。正式的双进程 QA 记录见[固定种子验证](TWIN.md)。
