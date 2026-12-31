# 双静默猎手的逐步对照

本机有对应版本的游戏、独立宿主与公开模型时，可从正式开局重打指定两局。无需原作者的原始轨迹，不需要游戏账号或存档。每次重打都核对公开记录中的种子、观察和动作摘要、座位顺序、宿主计数与最终成绩。任何一项不一致都会停止生成。重跑只用于看过程，不增加评测样本。

先按[环境说明](ACTS.md#先跑两局自检)准备好本机 `$Game` 和校验库。以下命令任选一条，按顺序运行。只在对应的独立成绩发布后才能使用该批次。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='confirm-steps';Game=$Game;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='choices-steps';Game=$Game;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='encounters-steps';Game=$Game;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='cross-steps';Game=$Game;Fast=$true}
.\tools\quiet.ps1 acts Run -Options @{Phase='factor-steps';Game=$Game;Fast=$true}
```

结果在 `.local/acts-v2/stories/批次/step-list.html`。批次目录依次为 `confirm`、`choices`、`encounters`、`cross` 和 `factor`。每批先展示走到最远楼层的对照，随后按各项比较列出新增与失去达标的代表局，优先展示楼层差距大的一组。如果有本机原始对局，还可以用 `act_followup_book.py` 生成相同编号的逐层总览。

## 一页查看几批代表局

运行过上面的逐步复盘后，可以建立一个能搜索牌名、敌人、种子和编号的入口。以下例子汇总头两批。

```powershell
python -B -S tools\act_library.py --parts confirm choices
```

按本机已生成的批次在末尾加入 `encounters`、`cross`、`factor`。五批齐全时可直接运行 `python -B -S tools\act_library.py`，加 `--check` 只比对现有页面。文件在 `.local\acts-v2\stories\matchups.html`。每张卡片列出同一开局两份策略首次分开的动作、队伍生命、到达楼层和最后遭遇。点“逐步对照两局”直接跳到第一处分歧。若是早期版本生成的逐步网页，可在页面上点“首个分歧”。本机已生成逐层记录时会同时提供两条链接。

## 自己挑一局

看板和成绩表都从 0 编号。`cross` 复用 `encounters` 的编号和开局。其余各批即使编号相同，开局也不同。以下示例重放战斗复验第 0 号开局、比较首领专训前后。即使双方在遇到首领前已经战败，也会保留这个结果。

```powershell
.\tools\quiet.ps1 acts Run -Options @{
    Phase='confirm-steps'
    Game=$Game
    Fast=$true
    Index=0
    Models=@('ready-deck','deck-B')
}
```

单独指定时会写进这个批次内的 `extra-编号-策略甲-策略乙` 文件夹，不覆盖整批索引。

| 批次 | 范围 | 可用的策略 |
|---|---:|---|
| `confirm` | 0 至 2047 | `ready-deck`、`deck-B`、`deck-E` |
| `choices` | 0 至 1023 | `deck-E`、`joined`、`new-route`、`new-rest`、`joint` |
| `encounters` | 0 至 1535 | `deck-E`、`joint`、`vs-elite`、`vs-boss`、`vs-early` |
| `cross` | 同遭遇专训 | `deck-E`、`joined`、`new-rest`、`joint`、`joined-combat`、`rest-combat`、`vs-early` |
| `factor` | 0 至 2047 | `no-extra`、`potions-only`、`offers-only`、`rest-combat`、`deck-E`、`vs-early` |

## 用任意种子试跑推荐策略

先按[环境说明](ACTS.md#先跑两局自检)完成 `full-9101` 导入和独立宿主构建，运行到 `smoke` 即可。无需训练库、原始测试目录或重新训练。仓库中已发布的战斗、用药、选牌和整备权重会按登记核对。没有编译校验库时可以去掉 `Fast=$true`。

默认用 `rest-combat` 跑一局。两名 AI 在一个本机进程里共享参数，分别根据当前席位的合法动作和可见信息作决定。每局从开局打到自然胜负。以下命令分开运行。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='custom';Seed='000DU0LAB001';Game=$Game;Fast=$true}
```

也可以比较两套策略。下面复现药水与选牌复验中走到第 33 层的 1655 号开局。

```powershell
.\tools\quiet.ps1 acts Run -Options @{
    Phase='custom'
    Game=$Game
    Seed='89675RV040JP'
    Index=1655
    Models=@('no-extra','rest-combat')
    Fast=$true
}
```

前 104 步动作相同。第 105 步在第 3 层，猎手甲在关闭两项评分时先查看奖励牌，启用两项评分后先拿药水。`no-extra` 共 428 步，赢 6 战，到第 14 层。`rest-combat` 共 1,046 步，赢 12 战，到第 33 层。两个完整轨迹摘要都与公开记录一致。此后两套策略还有其他不同选择，不能把楼层差距归因于第 105 步的单个动作。

- `Seed` 是 12 位大写种子，由数字与除 I、O 以外的大写字母组成。保留开头的零。两台机器要使用同一个提交、同一个编号、同样的种子和模型名。
- `Index` 默认为 0。两名猎手在战斗里同时能行动时，偶数让甲先获得优先权，奇数让乙先获得优先权，随后轮换。若要与某一正式成绩比较，请保留原编号和种子。需要程序自动对照正式成绩时，用上面的 `factor-steps` 等批次命令。
- `Models` 可从上表的 `factor` 和 `encounters` 中选一份，或选两份不同的配置。两份配置各自独立打完整局，**每一局的甲乙使用同一份参数**。比较并不会让甲乙使用不同的模型。
- 控制台最后一行给出 `timeline.html`。每次创建新的 `.local/acts-v2/custom/种子-编号-随机后缀/` 目录。两份策略的对照页面可在地址末尾加 `#fork` 直接跳到首个分歧。若全程相同则停在开局。

同伴之间只需要比对种子、编号、模型、终局成绩、步数和每局的 `trace` 摘要。本机还可以用下面的命令复核完整记录，将路径改成刚才输出的目录。该命令检查公开权重版本、本地记录和网页的一致性，不会启动游戏。自选局只用于复盘，不写入训练集和正式成绩。请保留整份本地目录，勿把游戏内容、日志或逐步网页上传至公开仓库。

```powershell
python -B -S tools\act_custom.py verify --folder ".local\acts-v2\custom\种子-编号-随机后缀"
```

## 只重打一局，检查两名猎手能否分开推理

在上一步的 `custom` 结果中选一份策略。把下例的 `$Case` 换成上一步输出的目录，里面应有 `inspection.json` 和 `timeline.html`。两行命令分别重打和只读核对。

```powershell
$Case='.local\acts-v2\custom\种子-编号-随机后缀'
.\tools\quiet.ps1 acts Run -Options @{Phase='custom-twin';Folder=$Case;Fast=$true}
python -B -S tools\act_custom_twin.py verify --folder $Case
```

默认重打 `rest-combat`。也能选同一目录已跑过的 `joint` 或 `vs-early`。例如第一行运行命令在选项中加 `Models='vs-early'`，第二行核对命令加 `--model vs-early`。其他消融组没有对应的双进程入口。使用自定义输出根目录时，两步要分别指定 `Out` 和 `--out`。

程序先检查自选局的记录，再用一个独立宿主和两个策略进程从头跑完。甲、乙只收到本席当前投影和公开阶段。两人都加载同一份参数，逐步核对座位、提交的动作、完整轨迹摘要和终局。成功后打印每席动作数及回执位置。前一次已成功时再次执行只会核对该回执。要重新运行，请先生成新的自选局。

回执单独放在自选局的 `workers/策略名/` 下，并标为 `scored=false`。固定的双进程程序在内部将重放记录标成 `test`，这里只用于对照，未写入任何正式测试目录。两席在同一台电脑上离线运行，无法据此推断真实网络延迟。

以上面 1655 号开局为例，`rest-combat` 在两个独立进程中分别提交 532 和 514 步，到第 33 层。另用同一个种子、相同编号运行 `joint` 和 `vs-early`，两份各提交 250 和 235 步，都到第 16 层。三份模型的两席重放均与各自的本机单进程记录完全吻合。

## 怎么读

- 点“首个分歧”，然后点“切换同种子模型”。可以看两名猎手在分歧前完全相同的局面和各自选择的动作。分歧后的同一个步号未必处于相同状态。
- “选牌”“用药”“改选菜单”“首领”“专训出牌”等按钮会跳到下一段对应决策。没有这种决策时不显示按钮。可以用左右方向键或输入步号微调。
- 战斗显示当前行动席手牌、能量、两人生命与格挡、敌人公开状态和显示给本席的攻击意图。候选表里的对勾对应宿主接受的动作。未显示的生命值不作猜测。
- 菜单干预以旧首选为零点，展示拟合的相对收益。分数混合了过幕和进度奖励。候选未参加这项比较时明确标出，不把程序内部的屏蔽值当成模型分数。分数不能解释成胜率。
- “专训出牌”只指实际启用了对应敌人战斗增量、且有可打的牌和不止一种合法选项的决策。最后选择仍可能是喝药或结束回合。

逐步网页包括本机游戏的中文名称、手牌和动作记录，只写入本地目录。GitHub 只发布生成器和可核对的结果，不上传这些网页或游戏包。
