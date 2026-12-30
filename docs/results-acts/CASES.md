# 几局值得对照的双静默猎手 A10 记录

先看最远的一局，再看同一改动带来的进步和退步。每组中的两支队伍都从同一个种子开始。这是按结果挑选的案例。判断实际效果请读[全样本配对报告](README.md)。

在下载的离线看板中打开“找一局看看”，点击同名按钮能切换到这对记录。要看每一步手牌和候选动作，按[准备流程](../ACTS.md#先跑两局自检)创建本机离线环境，将 `$Game` 指向自己的游戏目录后，在仓库根目录运行对应的 PowerShell 命令。

整批生成用 `.\tools\act_cases.ps1 -Game $Game -Fast`。如果本机已跑过所有正式评测，可加 `-FloorSummaries` 同时生成逐层记录。每轮只用一个离线宿主。

## 1. 所有策略中走得最远的一局

测试索引 273，种子 `ADGD4BF5A3Q7`。先看两组分别止于哪一幕，再看一路打赢几场。这是单局最高纪录，不代表平均表现。

- 甲组 `long-E` 走到第 16 层，6 胜，见到首领，未过幕。
- 乙组 `ready-deck` 走到第 33 层，11 胜，第二幕开头连赢两战。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='test';Index=273;Models=@('long-E','ready-deck');Fast=$true}
```

## 2. 两项合并才打过首领

测试索引 533，种子 `WQTV4R3WU82Y`。原模型和两项单独开启都未过幕。对照两边的卡牌奖励和首领入场状态。

- 甲组 `potion` 走到第 16 层，4 胜，见到首领，未过幕。
- 乙组 `merged` 走到第 21 层，7 胜，第二幕开头连赢两战。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='test';Index=533;Models=@('potion','merged');Fast=$true}
```

## 3. 首领专训丢掉的胜局

测试索引 278，种子 `R2EA2X2E33DN`。两边带着相同的牌和血量进入首领战。留意通用策略能取胜，换首领权重后却在这里出局。

- 甲组 `G-9901` 走到第 29 层，8 胜，第二幕开头连赢两战。
- 乙组 `B-9901` 走到第 16 层，5 胜，见到首领，未过幕。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='test';Index=278;Models=@('G-9901','B-9901');Fast=$true}
```

## 4. 换了奖励牌，多走了几层

测试索引 337，种子 `BBZA7VSFXX5V`。先看第一张拿法不同的奖励牌。换牌会影响后面遇到的局面，不能把胜负都归给这一张。

- 甲组 `long-E` 走到第 16 层，5 胜，见到首领，未过幕。
- 乙组 `ready-deck` 走到第 33 层，10 胜，第二幕开头连赢两战。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='test';Index=337;Models=@('long-E','ready-deck');Fast=$true}
```

## 5. 同一首领开场，重练后获胜

测试索引 209，种子 `QGZYE9J2LSR6`。构筑和首领开场相同。对照两套战斗权重如何分配手牌和用药时机。

- 甲组 `ready-deck` 走到第 16 层，6 胜，见到首领，未过幕。
- 乙组 `deck-B` 走到第 29 层，9 胜，第二幕开头连赢两战。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='test';Index=209;Models=@('ready-deck','deck-B');Fast=$true}
```

## 6. 第二幕从未连胜到连胜

测试索引 285，种子 `WAHGA9D9K0MS`。第一场开局必须相同。打完第一场后，血量、牌组和第二场开局都有可能改变。

- 甲组 `deck-B` 走到第 21 层，8 胜，赢第二幕第一战。
- 乙组 `deck-E` 走到第 26 层，9 胜，第二幕开头连赢两战。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='test';Index=285;Models=@('deck-B','deck-E');Fast=$true}
```

## 7. 第二幕训练后失去连胜

测试索引 37，种子 `RN0YEZW66GV8`。对照另一种方向的变化。看看乙组是败在第二幕首战，还是赢了首战却没打赢第二战。

- 甲组 `deck-B` 走到第 26 层，9 胜，第二幕开头连赢两战。
- 乙组 `deck-E` 走到第 23 层，7 胜，赢第二幕第一战。

```powershell
.\tools\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='test';Index=37;Models=@('deck-B','deck-E');Fast=$true}
```

如需生成整本本机复盘，逐个运行上述命令后执行 `python -B -S tools/act_cases.py --local .local/acts-v2`。在该目录下打开 `stories/selected.html`。没有本机游戏时仍能在公开看板里比较两份成绩。

选取顺序为全局最高楼层、药水选牌合并才过幕、第一条训练流首领专训退步、换牌后过幕、新牌组首领战挽回败局、第二幕连胜增加与丢失。每个开局只选一次。按变好或变差一方的高楼层优先，合并案例优先选择其他三组都遇到首领的种子。缺少相应案例时跳过。
