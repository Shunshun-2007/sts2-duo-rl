# 第二幕首战与第二战分别遇到了什么

每列按实际遇战次数作分母。未抵达、未发生的第二战都不计作该战战败。TUNNELER 是根据训练集提出的观察对象。各行开局相同，不要将多份模型重复遇到的敌人当作独立样本。

| 策略 | 首战胜 / 遇战 | 第二战胜 / 遇战 | 首战对 TUNNELER | 第二战对 TUNNELER | 两战遇它而败 / 全部败场 |
|---|---:|---:|---:|---:|---:|
| base | — | — | — | — | — |
| potion | — | — | — | — | — |
| card | — | — | — | — | — |
| merged | 3 / 3 | 3 / 3 | — | — | — |
| G-9901 | 9 / 10 | 9 / 9 | 0 / 1 | 1 / 1 | 1 / 1 |
| B-9901 | 10 / 11 | 9 / 10 | 0 / 1 | 0 / 1 | 2 / 2 |
| E-9901 | 10 / 11 | 9 / 10 | 0 / 1 | 0 / 1 | 2 / 2 |
| G-9902 | 5 / 6 | 4 / 5 | 0 / 1 | 0 / 1 | 2 / 2 |
| B-9902 | 11 / 13 | 7 / 11 | 0 / 2 | 0 / 4 | 6 / 6 |
| E-9902 | 12 / 13 | 8 / 12 | 1 / 2 | 1 / 4 | 4 / 5 |
| G-9903 | 5 / 5 | 3 / 5 | — | 1 / 2 | 1 / 2 |
| B-9903 | 6 / 6 | 4 / 6 | — | 1 / 3 | 2 / 2 |
| E-9903 | 6 / 6 | 5 / 6 | — | 2 / 3 | 1 / 1 |
| M | 1 / 1 | 1 / 1 | — | — | — |
| P-9901 | 20 / 22 | 18 / 20 | 3 / 5 | 1 / 2 | 3 / 4 |
| P-9902 | 25 / 29 | 20 / 25 | 1 / 5 | 2 / 3 | 5 / 9 |
| P-9903 | 5 / 8 | 5 / 5 | 1 / 4 | 1 / 1 | 3 / 3 |
| long-G | 19 / 21 | 13 / 19 | 2 / 4 | 2 / 7 | 7 / 8 |
| long-B | 25 / 28 | 16 / 25 | 1 / 4 | 2 / 9 | 10 / 12 |
| long-E | 28 / 28 | 21 / 28 | 4 / 4 | 5 / 9 | 4 / 7 |
| ready-deck | 70 / 75 | 55 / 70 | 13 / 18 | 8 / 17 | 14 / 20 |
| ready-camp | 38 / 40 | 34 / 38 | 9 / 11 | 5 / 8 | 5 / 6 |
| ready-both | 89 / 94 | 73 / 89 | 11 / 16 | 12 / 22 | 15 / 21 |
| sil-B | 28 / 28 | 21 / 28 | 4 / 4 | 6 / 10 | 4 / 7 |
| sil-E | 28 / 28 | 21 / 28 | 4 / 4 | 6 / 10 | 4 / 7 |
| ready-sil-B | 84 / 90 | 69 / 84 | 11 / 17 | 11 / 21 | 16 / 21 |
| ready-sil-E | 85 / 90 | 69 / 85 | 12 / 17 | 11 / 21 | 15 / 21 |
| mirror-B | 30 / 31 | 23 / 30 | 3 / 4 | 7 / 11 | 5 / 8 |
| visible-B | 33 / 35 | 26 / 33 | 4 / 6 | 7 / 10 | 5 / 9 |
| focus-deck | 79 / 85 | 64 / 79 | 15 / 21 | 9 / 17 | 14 / 21 |
| deck-B | 98 / 104 | 73 / 98 | 24 / 29 | 8 / 23 | 20 / 31 |
| deck-E | 100 / 104 | 76 / 100 | 25 / 29 | 10 / 23 | 17 / 28 |

## 两次干预之间还有多少相同的第二战

换掉第二幕策略前，首战起点必须完全一样。第二战可能因首战行动而改变。这里按首战是否都赢、是否都继续到第二战和第二战前缀摘要是否相同分开统计。第二战的观察均值不代表只更换第二战策略的因果效果。

| 对照 → 处理 | 同首战 | 都赢首战 | 都见第二战 | 第二战前缀相同 | 仅处理连胜 | 仅对照连胜 |
|---|---:|---:|---:|---:|---:|---:|
| B-9901 → E-9901 | 11 | 10 | 10 | 0 | 0 | 0 |
| B-9902 → E-9902 | 13 | 11 | 11 | 0 | 1 | 0 |
| B-9903 → E-9903 | 6 | 6 | 6 | 0 | 1 | 0 |
| long-B → long-E | 28 | 25 | 25 | 0 | 6 | 1 |
| sil-B → sil-E | 28 | 28 | 28 | 13 | 0 | 0 |
| ready-sil-B → ready-sil-E | 90 | 84 | 84 | 29 | 2 | 2 |
| deck-B → deck-E | 104 | 97 | 97 | 0 | 9 | 6 |

## 按战斗顺序和开场敌人分组

入场生命是两席之和。其他表示离开等没有产出战斗胜负的情况。首战的出现、敌人、完整前缀和连胜标签与逐局成绩交叉核对。第二战的对手及生命来自本机原始记录。

### P-9901

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 5 | 5 | 3 | 2 | 0 | 124.8 |
| 第 1 战 | THIEVING_HOPPER | 6 | 6 | 6 | 0 | 0 | 120.7 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 4 | 4 | 4 | 0 | 0 | 122.0 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 4 | 4 | 4 | 0 | 0 | 124.5 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 3 | 3 | 3 | 0 | 0 | 127.7 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 11 | 11 | 10 | 1 | 0 | 90.9 |
| 第 2 战 | TUNNELER | 2 | 2 | 1 | 1 | 0 | 127.5 |
| 第 2 战 | THIEVING_HOPPER | 3 | 3 | 3 | 0 | 0 | 87.0 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 2 | 2 | 2 | 0 | 0 | 81.5 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 1 | 1 | 1 | 0 | 0 | 67.0 |
| 第 2 战 | ENTOMANCER | 1 | 1 | 1 | 0 | 0 | 140.0 |

### long-B

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 4 | 4 | 1 | 3 | 0 | 134.0 |
| 第 1 战 | THIEVING_HOPPER | 9 | 9 | 9 | 0 | 0 | 121.4 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 7 | 7 | 7 | 0 | 0 | 114.1 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 5 | 5 | 5 | 0 | 0 | 125.8 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 3 | 3 | 3 | 0 | 0 | 114.7 |
| 第 2 战 | TUNNELER | 9 | 9 | 2 | 7 | 0 | 111.2 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 7 | 7 | 6 | 1 | 0 | 90.7 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 81.0 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 4 | 4 | 4 | 0 | 0 | 88.2 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 3 | 3 | 3 | 0 | 0 | 82.3 |
| 第 2 战 | THIEVING_HOPPER | 1 | 1 | 1 | 0 | 0 | 73.0 |

### long-E

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | THIEVING_HOPPER | 9 | 9 | 9 | 0 | 0 | 121.4 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 7 | 7 | 7 | 0 | 0 | 114.1 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 5 | 5 | 5 | 0 | 0 | 125.8 |
| 第 1 战 | TUNNELER | 4 | 4 | 4 | 0 | 0 | 134.0 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 3 | 3 | 3 | 0 | 0 | 114.7 |
| 第 2 战 | TUNNELER | 9 | 9 | 5 | 4 | 0 | 107.9 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 7 | 7 | 6 | 1 | 0 | 99.7 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 76.0 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 1 | 1 | 0 | 1 | 0 | 22.0 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 5 | 5 | 5 | 0 | 0 | 91.8 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 4 | 4 | 4 | 0 | 0 | 67.8 |
| 第 2 战 | THIEVING_HOPPER | 1 | 1 | 1 | 0 | 0 | 62.0 |

### ready-deck

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 18 | 18 | 13 | 5 | 0 | 118.2 |
| 第 1 战 | THIEVING_HOPPER | 20 | 20 | 20 | 0 | 0 | 120.8 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 19 | 19 | 19 | 0 | 0 | 119.7 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 11 | 11 | 11 | 0 | 0 | 120.9 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 7 | 7 | 7 | 0 | 0 | 117.4 |
| 第 2 战 | TUNNELER | 17 | 17 | 8 | 9 | 0 | 97.6 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 24 | 24 | 22 | 2 | 0 | 94.3 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 2 | 2 | 0 | 2 | 0 | 60.0 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 6 | 6 | 5 | 1 | 0 | 96.7 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 97.0 |
| 第 2 战 | THIEVING_HOPPER | 13 | 13 | 13 | 0 | 0 | 96.6 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 6 | 6 | 6 | 0 | 0 | 78.0 |
| 第 2 战 | ENTOMANCER | 1 | 1 | 1 | 0 | 0 | 139.0 |

### ready-both

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 16 | 16 | 11 | 5 | 0 | 118.3 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 30 | 30 | 30 | 0 | 0 | 118.9 |
| 第 1 战 | THIEVING_HOPPER | 29 | 29 | 29 | 0 | 0 | 120.2 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 10 | 10 | 10 | 0 | 0 | 122.6 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 9 | 9 | 9 | 0 | 0 | 118.0 |
| 第 2 战 | TUNNELER | 22 | 22 | 12 | 10 | 0 | 100.6 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 2 | 2 | 0 | 2 | 0 | 75.0 |
| 第 2 战 | THIEVING_HOPPER | 16 | 16 | 15 | 1 | 0 | 90.1 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 11 | 11 | 10 | 1 | 0 | 98.7 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 66.0 |
| 第 2 战 | ENTOMANCER | 1 | 1 | 0 | 1 | 0 | 139.0 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 29 | 29 | 29 | 0 | 0 | 93.0 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 7 | 7 | 7 | 0 | 0 | 87.4 |

### ready-sil-E

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 17 | 17 | 12 | 5 | 0 | 118.1 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 30 | 30 | 30 | 0 | 0 | 118.7 |
| 第 1 战 | THIEVING_HOPPER | 26 | 26 | 26 | 0 | 0 | 120.3 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 10 | 10 | 10 | 0 | 0 | 123.2 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 7 | 7 | 7 | 0 | 0 | 118.7 |
| 第 2 战 | TUNNELER | 21 | 21 | 11 | 10 | 0 | 99.7 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 2 | 2 | 0 | 2 | 0 | 74.5 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 26 | 26 | 25 | 1 | 0 | 91.2 |
| 第 2 战 | THIEVING_HOPPER | 18 | 18 | 17 | 1 | 0 | 86.4 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 11 | 11 | 10 | 1 | 0 | 97.2 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 66.0 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 6 | 6 | 6 | 0 | 0 | 80.7 |

### mirror-B

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 4 | 4 | 3 | 1 | 0 | 135.0 |
| 第 1 战 | THIEVING_HOPPER | 9 | 9 | 9 | 0 | 0 | 119.2 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 8 | 8 | 8 | 0 | 0 | 115.2 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 6 | 6 | 6 | 0 | 0 | 119.7 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 4 | 4 | 4 | 0 | 0 | 123.2 |
| 第 2 战 | TUNNELER | 11 | 11 | 7 | 4 | 0 | 105.2 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 7 | 7 | 6 | 1 | 0 | 101.9 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 78.0 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 1 | 1 | 0 | 1 | 0 | 22.0 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 5 | 5 | 5 | 0 | 0 | 86.4 |
| 第 2 战 | THIEVING_HOPPER | 3 | 3 | 3 | 0 | 0 | 100.3 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 2 | 2 | 2 | 0 | 0 | 84.5 |

### visible-B

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 6 | 6 | 4 | 2 | 0 | 120.5 |
| 第 1 战 | THIEVING_HOPPER | 11 | 11 | 11 | 0 | 0 | 117.4 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 10 | 10 | 10 | 0 | 0 | 115.6 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 5 | 5 | 5 | 0 | 0 | 120.4 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 3 | 3 | 3 | 0 | 0 | 121.0 |
| 第 2 战 | TUNNELER | 10 | 10 | 7 | 3 | 0 | 104.5 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 2 | 2 | 0 | 2 | 0 | 70.5 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 10 | 10 | 9 | 1 | 0 | 97.0 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 73.0 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 5 | 5 | 5 | 0 | 0 | 91.0 |
| 第 2 战 | THIEVING_HOPPER | 3 | 3 | 3 | 0 | 0 | 86.3 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 2 | 2 | 2 | 0 | 0 | 88.5 |

### focus-deck

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 21 | 21 | 15 | 6 | 0 | 115.7 |
| 第 1 战 | THIEVING_HOPPER | 27 | 27 | 27 | 0 | 0 | 117.7 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 15 | 15 | 15 | 0 | 0 | 115.7 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 11 | 11 | 11 | 0 | 0 | 119.4 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 11 | 11 | 11 | 0 | 0 | 116.0 |
| 第 2 战 | TUNNELER | 17 | 17 | 9 | 8 | 0 | 104.6 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 4 | 4 | 1 | 3 | 0 | 94.2 |
| 第 2 战 | THIEVING_HOPPER | 13 | 13 | 12 | 1 | 0 | 87.4 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 10 | 10 | 9 | 1 | 0 | 78.8 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 7 | 7 | 6 | 1 | 0 | 74.1 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 90.0 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 27 | 27 | 27 | 0 | 0 | 98.1 |

### deck-B

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 29 | 29 | 24 | 5 | 0 | 118.8 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 26 | 26 | 25 | 1 | 0 | 119.3 |
| 第 1 战 | THIEVING_HOPPER | 27 | 27 | 27 | 0 | 0 | 117.5 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 12 | 12 | 12 | 0 | 0 | 119.5 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 10 | 10 | 10 | 0 | 0 | 117.2 |
| 第 2 战 | TUNNELER | 23 | 23 | 8 | 15 | 0 | 101.7 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 15 | 15 | 11 | 4 | 0 | 84.0 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 32 | 32 | 29 | 3 | 0 | 87.2 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 2 | 2 | 0 | 2 | 0 | 88.5 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 100.0 |
| 第 2 战 | THIEVING_HOPPER | 17 | 17 | 17 | 0 | 0 | 88.5 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 7 | 7 | 7 | 0 | 0 | 83.6 |
| 第 2 战 | ENTOMANCER | 1 | 1 | 1 | 0 | 0 | 140.0 |

### deck-E

| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |
|---|---|---:|---:|---:|---:|---:|---:|
| 第 1 战 | TUNNELER | 29 | 29 | 25 | 4 | 0 | 118.8 |
| 第 1 战 | THIEVING_HOPPER | 27 | 27 | 27 | 0 | 0 | 117.5 |
| 第 1 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 26 | 26 | 26 | 0 | 0 | 119.3 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 12 | 12 | 12 | 0 | 0 | 119.5 |
| 第 1 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 10 | 10 | 10 | 0 | 0 | 117.2 |
| 第 2 战 | TUNNELER | 23 | 23 | 10 | 13 | 0 | 99.4 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_NECTAR | 16 | 16 | 12 | 4 | 0 | 82.9 |
| 第 2 战 | EXOSKELETON+EXOSKELETON+EXOSKELETON | 32 | 32 | 29 | 3 | 0 | 90.0 |
| 第 2 战 | MYSTERIOUS_KNIGHT | 2 | 2 | 0 | 2 | 0 | 70.5 |
| 第 2 战 | DECIMILLIPEDE_SEGMENT_FRONT+DECIMILLIPEDE_SEGMENT_MIDDLE+DECIMILLIPEDE_SEGMENT_BACK | 1 | 1 | 0 | 1 | 0 | 100.0 |
| 第 2 战 | ENTOMANCER | 1 | 1 | 0 | 1 | 0 | 140.0 |
| 第 2 战 | THIEVING_HOPPER | 18 | 18 | 18 | 0 | 0 | 87.8 |
| 第 2 战 | BOWLBUG_ROCK+BOWLBUG_EGG | 7 | 7 | 7 | 0 | 0 | 79.3 |

[逐局核对](README.md) · [训练时的敌人分布](../../ACTS-EARLY.md) · [完整计数](counters.json)
