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

## 怎么读

- 点“首个分歧”，然后点“切换同种子模型”。可以看两名猎手在分歧前完全相同的局面和各自选择的动作。分歧后的同一个步号未必处于相同状态。
- “选牌”“用药”“改选菜单”“首领”“专训出牌”等按钮会跳到下一段对应决策。没有这种决策时不显示按钮。可以用左右方向键或输入步号微调。
- 战斗显示当前行动席手牌、能量、两人生命与格挡、敌人公开状态和显示给本席的攻击意图。候选表里的对勾对应宿主接受的动作。未显示的生命值不作猜测。
- 菜单干预以旧首选为零点，展示拟合的相对收益。分数混合了过幕和进度奖励。候选未参加这项比较时明确标出，不把程序内部的屏蔽值当成模型分数。分数不能解释成胜率。
- “专训出牌”只指实际启用了对应敌人战斗增量、且有可打的牌和不止一种合法选项的决策。最后选择仍可能是喝药或结束回合。

逐步网页包括本机游戏的中文名称、手牌和动作记录，只写入本地目录。GitHub 只发布生成器和可核对的结果，不上传这些网页或游戏包。
