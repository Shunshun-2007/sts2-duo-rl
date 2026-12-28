"""Rebuild the A0 report, dashboard and paired decision timelines from sealed run artifacts."""
from proof0 import *
from displays0 import CN,title,timeline,dashboard,TAGS,SPLIT
from datetime import datetime
import argparse
import csv
from collections import defaultdict

F=FIX[0]
CAUSES={"Monster":"普通战","Elite":"精英战","Boss":"首领战","outside":"战斗外","other_combat":"其他战斗"}
KIND={"REWARD":"战后奖励","TREASURE":"宝箱","REST":"休息处","SHOP":"商店",
      "kept":"保留的选牌、路线等","thorns":"有荆棘目标","combat":"其余战斗"}
ARM_NOTE={"focus":"所有新增模块与定向权重","uniform":"只撤销第四战与精英战加权",
          "no_status":"只遮住新增状态层数及其交互项","old_economy":"不更新资源分支",
          "old_combat":"使用原战斗网络，仍训练资源分支","win_only":"无辅助信号、定向加权或熵项"}
def save(file,paragraphs):
    file.write_text("\n\n".join(paragraphs).strip()+"\n",encoding="utf-8",newline="\n")


def table(columns,values):
    rows=list(values)
    require(rows and all(len(x)==len(columns) for x in rows),"table shape")
    line=lambda seq:"| "+" | ".join(str(k).replace("|",r"\|") for k in seq)+" |"
    return "\n".join([line(columns),line(["---"]+["---:"]*(len(columns)-1))]+[line(row) for row in rows])


def pct(n,d):
    return f"{n/d:.1%}" if d else "—"


def frac(n,d):
    return f"{n}/{d}（{pct(n,d)}）" if d else "—"


def decimal(v):
    return f"{v:.2f}" if v is not None else "—"


def signed(v,scale=1):
    if not v:return "0"
    return f"{scale*v:+.1f}" if scale==100 else f"{v:+.2f}"


def delta(pair,k,full=True):
    d=pair["metrics"][k]
    scale=100 if k in BINARY else 1
    v=signed(d["change"],scale)
    if not full:return v
    lo,hi=d["ci95"]
    return v+f" [{signed(lo,scale)}, {signed(hi,scale)}]"


def outcome_table(data,names):
    def row(k):
        d=data[k]
        h=d["totals"]
        return [title(k),f"{h['clear']}/{d['n']}",h["a2"],h["a3"],decimal(d["mean_floor"]),d["max_floor"],
               decimal(d["mean_wins"]),frac(h["four"],d["n"]),frac(h["any_elite"],d["n"])]
    return table(["模型","通关","进二幕","进三幕","平均层","最远层","平均胜场","至少四胜","至少一次精英胜"],
          [row(k) for k in names])


def rates(data,names):
    result=[]
    for k in names:
        d=data[k]
        h=d["totals"]
        result.append([title(k),frac(h["fight4_win"],h["fight4_seen"]),frac(h["fourth_elite_won"],h["fourth_elite"]),
              frac(h["first_elite_win"],h["elite_seen"]),frac(h["elite_wins"],h["elite_n"]),
              frac(h["boss_wins"],d["by_room"]["Boss"]["n"]),h["boss_seen"]])
    return table(["模型","第四战胜 / 遭遇","第四战恰为精英","首次精英胜 / 遭遇","全部精英胜 / 场","全部首领胜 / 场","到过首幕首领"],result)


def effect_table(pairs,choices):
    return table(["相减顺序","平均层","平均胜场","至少四胜，百分点","至少一次精英胜，百分点","进二幕，百分点"],
         [[name]+[delta(pairs[k],m) for m in ("floor","wins","four","any_elite","a2")] for k,name in choices])


def campaign(data,names):
    def row(k):
        d=data[k];h=d["totals"]
        return [title(k),f"{h['gold']} / {h['left_gold']}",h["gold_delta"],f"{h['relic']} / {h['left_relic']}",
                h["picks"],h["potions"],h["potions_played"],h["treasure_votes"],h["shop"],h["paid_now"]]
    return table(["模型","金币选 / 留","金币净增","遗物选 / 留","选牌","选药水","战斗用药","宝箱投票","商店操作","即时支出"],[row(k) for k in names])


def commerce(data,names):
    rows=[]
    for k in names:
        h=data[k]["totals"]
        rows.append([title(k),h["heal"],h["smith"],h["mend"],h["dig"]+h["other_rest"],h["buy_character_card"],
                     h["buy_colorless_card"],h["buy_potion"],h["buy_relic"],h["buy_card_removal"],h["other_shop"]])
    return table(["模型","休息","锻造","帮助队友","其他营地","角色牌","无色牌","药水","遗物","删牌","其他商店"],rows)


def combat_stats(data,names):
    rows=[]
    for k in names:
        z=data[k]
        h=z["totals"]; c=z["audit"]["counts"]
        s=z["stages"].get("4",{})
        rows.append([title(k),decimal(h["damage_early"]/h["first_n"]),decimal(s.get("hp")),decimal(s.get("damage")),
                decimal(s.get("rounds")),decimal(z["by_room"]["Elite"]["rounds"]),h["died_before_fourth"],
                h["died_fourth"],frac(c.get("attack",0),c.get("offered",0))])
    return table(["模型","前三战净掉血 / 场","第四战入场生命","第四战净掉血","第四战回合","精英回合","未到第四战死亡","第四战死亡","直击荆棘 / 有机会"],rows)


def fixed_states(checks):
    pr=checks["paired"]
    return table(["同一批诊断帧","选直击 / 帧","改为其他","改为直击","直击分差均值","危险 / 选择危险"],
        [[title(k),frac(s["direct"],s["n"]),s["attack_to_other"],s["other_to_attack"],decimal(s["margin"]),
          f"{s['danger']} / {s['chosen_danger']}"] for k in ("baseline",MAIN,"mask_status","no_status-6201",F)
            for s in [pr[k]]])


def paths(sets,dataset,group):
    out=[]
    for n in group:
        terms=Counter(q["cause"] for q in sets[dataset][n])
        last=Counter(q["lineup"] for q in sets[dataset][n] if q["cause"]!="win" and q["lineup"])
        out.append([title(n)]+[terms[c] for c in CAUSES]+[sum(q["last_move"]=="END_TURN" and q["result"]=="loss"
                           for q in sets[dataset][n]),last.most_common(1)[0][1] if last else 0])
    return table(["模型",*CAUSES.values(),"末步为结束回合","最常见致败阵容次数"],out)


def emp(pairs,k,m):
    d=pairs[k]["metrics"][m]
    lo,hi=d["ci95"]
    return "该区间跨过或接触零" if lo<=0<=hi else "区间整体高于零" if lo>0 else "区间整体低于零"


def pooled_summary(groups):
    rows=[]
    for k,d in groups.items():
        h=d["totals"]
        rows.append([CN[k],f"{h['clear']} / {d['n']}",decimal(d["mean_floor"]),decimal(d["mean_wins"]),d["best"],
                 h["a2"],h["a3"],pct(h["four"],d["n"]),pct(h["any_elite"],d["n"]),h["gold"],h["picks"]])
    return table(["组别","通关 / 对局","平均层","平均胜场","最远层","进二幕","进三幕","至少四胜","至少一次精英胜","选金币","选牌"],rows)


def matched(pair):
    return encounter_table(pair["matched"])


def encounter_table(stats):
    rows=[]
    for key,c in [("fourth","第四战"),("first_elite","首次精英战")]:
        x=stats[key];a=x["base"];b=x["new"]
        rows.append([c,x["both"],x["same"],f"{a['wins']} → {b['wins']}",f"{x['gain']} / {x['loss']}",
             decimal(a["hp"])+" → "+decimal(b["hp"]),decimal(a["rounds"])+" → "+decimal(b["rounds"])])
    return table(["场景","两者均遭遇","敌方阵容相同","胜利数","翻胜 / 翻败","入场生命","回合数"],rows)


def bench_report(dest,r,sets,qa,checks,risk,main):
    pairs=r["comparisons"]
    result=r["panels"]
    held=result["test"]
    a=held[MAIN];b=held["baseline"]
    p=a["totals"]
    q=b["totals"]
    dev=result["dev"]
    fresh=result["confirm"]
    ci=a["clear"]["ci"]
    models=r["models"]
    trained=sum(t["episodes"] for t in models)
    steps=sum(t["steps"] for t in models)
    overall=sum(t["wins"] for t in models)
    expected=list(held)
    n_ensembles=sum(v["n"] for cohort in result.values() for v in cohort.values())
    trows=sum(x["n"] for x in r["monitor"]+r["extra"]["monitor"])
    mainplus=load(main/"train"/MAIN/"final.json")
    mr=next(x for x in models if x["name"]==MAIN)
    c=mr["coverage"]
    inc=effect_table(pairs,[("heldout","完整 6201 − 原模型")])
    a10=dev["baseline"]["totals"]
    new=dev[MAIN]["totals"]
    fix=dev[F]["totals"]
    validation=checks["checks"][MAIN]["fixed_states"]
    pre=checks["paired"]["baseline"]
    post=checks["paired"][MAIN]
    mask=checks["paired"]["mask_status"]
    z=a["audit"]["counts"]
    riskn=sum(any(t["unsafe"] for t in row["thorns"]) for row in risk["cases"])
    nupdates=sum(m["c_updates"]+m["m_updates"] for m in models if m["arm"]=="win_only")
    repo=[]
    add=repo.append
    add("# 双静默猎手在标准 A0 的整局训练与消融")
    add("[交互看板](index.html)　·　[逐步复盘](replay.html)　·　[对局诊断](复盘.md)　·　[防护权重](防护权重.md)　·　[训练和审计](技术与审计.md)　·　[运行方法](../README.md)")
    add(f"**主留出集通关 {p['clear']}/{a['n']}，原模型 {q['clear']}/{b['n']}。** 完整训练 6201 的通关率 Wilson 95% 区间为 {max(0,ci[0]):.2%} 至 {ci[1]:.2%}。"
        +("本轮还没有得到能在这批种子上通关的策略。" if not p["clear"] else "完整对局终点由宿主登记。")
        +f" 预先指定的模型最远走到第 {a['max_floor']} 层，平均 {a['mean_floor']:.2f} 层，平均赢下 {a['mean_wins']:.2f} 战。")
    add(f"两名 AI 各控一席，共享参数。游戏版本 0.115.0，标准 A0，本机无头双人环境。评测从开局第一项选择开始，一直走到原生通关或全队死亡。无搜索，不重试，不限定战斗场数。原模型是上一阶段 A10 两胜模型，本文所有比较均在 A0 重新运行。")
    add("## 1　预先指定的主比较")
    add(outcome_table(held,expected))
    add(inc)
    add("差值为后训练的完整模型减原模型。方括号内为按同一种子配对重采样 5,000 次的 95% 区间。至少四胜与至少一次精英胜均以所有开局为分母。通关是主指标，其余为次要指标。")
    add(f"平均楼层配对差 {delta(pairs['heldout'],'floor')}，{emp(pairs,'heldout','floor')}。原模型与完整模型分别有 {q['boss_seen']} 局和 {p['boss_seen']} 局见到第一幕首领。主评测每个模型用了 {a['n']} 个相同的新种子，各跑一次。")
    add(table(["幕次","原模型进入","原模型通过 / 进入","完整模型进入","完整模型通过 / 进入","完整模型累计通过"],
          [[m+1,x["enter"],frac(x["passed"],x["enter"]),y["enter"],frac(y["passed"],y["enter"]),pct(y["passed"],a["n"])]
          for m,(x,y) in enumerate(zip(b["acts"],a["acts"]))]))
    add("第一幕、第二幕通过按实际进入下一幕计算，第三幕通过按原生 WIN 计算。没有进入的幕以横线表示条件通过率。楼层使用全局计数，战斗编号按本局真实发生顺序计，含精英、首领和事件触发战。")
    add(rates(held,expected))
    add(paths(sets,"test",expected))
    add("失败按最后的原生场景归类。末步为结束回合时可能同时结算多种效果，不能仅据此认定具体死因。分场次、具体敌群和分歧样本见[复盘记录](复盘.md)。")
    add("## 2　哪些训练改动有用")
    add(f"六种配置，各做三次独立训练，每份 24 轮，每轮 12 局。共训练 {trained:,} 局、{steps:,} 个双席已接受动作，原生通关 {overall} 局。"
        f"每个配置用三个互不重叠的 288 局训练片段，同编号配置之间复用相同起始种子。主模型固定使用第 24 轮平均权重，未按开发成绩挑选。")
    add(pooled_summary(r["groups"]))
    add("开发集有 192 个种子。原模型运行一次，其余各行汇总三个训练编号在这同一批种子上的 576 局，比较资源总量时应先按局数归一。限定方案复用完整组权重。")
    add(effect_table(pairs,[("focus_vs_"+arm,"完整 − "+CN[arm])
                                    for arm in ["baseline","uniform","no_status","old_economy","old_combat","win_only"]]))
    add(f"- **第四战与精英定向**　相对等权训练，至少四胜变化 {delta(pairs['focus_vs_uniform'],'four')} 个百分点，至少一次精英胜变化 {delta(pairs['focus_vs_uniform'],'any_elite')} 个百分点。"
        f" 首份模型共 {c['combat']:,} 个有选择的战斗状态，其中第四战 {c['four']:,} 个，精英战 {c['elite']:,} 个，同时满足两项 {c['both']:,} 个。\n"
        f"- **解冻战斗**　相对保留原战斗网，平均胜场变化 {delta(pairs['focus_vs_old_combat'],'wins')}，{emp(pairs,'focus_vs_old_combat','wins')}。\n"
        f"- **状态输入**　相对训练和评测均去掉新增状态的版本，至少一次精英胜变化 {delta(pairs['focus_vs_no_status'],'any_elite')} 个百分点。该比较同时移除多种状态及相关交互项。\n"
        f"- **资源分支**　相对只训练战斗，平均楼层变化 {delta(pairs['focus_vs_old_economy'],'floor')}。各子菜单的撤回结果和具体行为见下文。\n"
        f"- **仅靠通关**　三份稀疏奖励模型合计执行 {nupdates} 次策略更新。"
        +("未拿到终局正例，三个模型在开发集上的逐步动作都与原模型一致。" if nupdates==0 else "更新次数与终局成功样本见训练明细。"))
    add("## 3　战斗能力与荆棘")
    add(combat_stats(held,expected))
    add("净掉血按每战开场生命之和减结算生命之和，包含战斗中回血或复活造成的变化。前三战按实际发生的战斗加权。以下仅保留两种策略都遇到且敌人初始阵容相同的主留出种子对。")
    add(matched(pairs["heldout"]))
    add("两种策略可能带着不同的牌组、生命与遗物进入同一战，这个子集适合诊断，不适合作为因果估计。")
    add(fixed_states(checks))
    add(f"**只遮住敌方荆棘。** 在完整 6201 的同一批诊断帧上，只从本席观察副本中移除敌方可见荆棘，重新得到 {post['hidden']}/{post['n']} 次直击。"
        f" 恢复荆棘后，{post['prevented']} 帧从直击改为其他动作，{post['induced']} 帧反向改变。合法候选和原有基础特征全部相同。该对照只说明对这一信息的响应，不代表存活率。")
    audit=r["direct"]
    readouts=audit["readouts"]
    add(f"**开发集全部直击机会。** 另重放完整训练 6201 走出的 {audit['seeds']} 局、{audit['steps']:,} 步，覆盖开发集出现的全部 {audit['n']:,} 帧合法直击机会。重放完整动作与原始记录逐项一致。每批宿主结束后，固定该席观察与合法候选，分别计算以下首选。")
    add(table(["固定主模型走出的状态","直接攻击 / 机会","恢复完整模型后少攻击","恢复后多攻击","发生变化的种子"],
       [[label,frac(readouts[k]["direct"],audit["n"]),readouts[k]["avoided"],readouts[k]["induced"],
          readouts[k]["seeds_with_change"]] for k,label in (("visible","完整模型"),("remove_thorns","仅移除可见敌方荆棘"),
          ("remove_all","遮蔽新增状态"),("old_combat","旧战斗网络"))]))
    only=readouts["remove_thorns"]
    add(f"在每个种子内先求直击率，再等权平均，保留荆棘相对移除荆棘的直击率变化为 {signed(only['per_seed'],100)} 个百分点，"
        f"95% 配对区间 [{signed(only['ci'][0],100)}, {signed(only['ci'][1],100)}]。不把同一局中的多帧当成独立样本。"
        " 分数变化没有被执行，不能据此推算整局收益。[逐帧数据](thorns-paired.csv)")
    add(f"上述 {pre['n']} 帧来自独立诊断对局，可合法直接攻击带荆棘的目标。固定观测时，原模型、完整 6201、同一模型临时遮蔽状态的直击数依次为 {pre['direct']}、{post['direct']}、{mask['direct']}。"
        "分差取最佳直击动作分数减最佳其他动作分数。分数只用于同状态相对排序，各模型的绝对尺度可能不同。")
    add(f"主留出完整模型有 {z.get('offered',0)} 帧存在这一机会。以可见荆棘层数不小于该席生命加格挡为筛查条件，"
        f"有 {z.get('danger',0)} 帧，实际选择 {z.get('risk_taken',0)} 次，紧接着该席生命归零 {z.get('ko_after_risk',0)} 次。"
        f"训练集中另有 {riskn} 条符合筛查条件且以出牌结束的败局记录。此筛查不包含群攻，也不裁决穿透、免伤、后续敌方行动等影响。没有足够依据断言模型掌握了致死荆棘判断。")
    add("## 4　战后金币、遗物、休息处和商店")
    add(campaign(held,expected))
    add(commerce(held,expected))
    add("表中“留”指仍存在对应选项时选择继续，金币净增与即时支出只统计该动作返回时的数值差。卡牌按实际选牌动作计，药水按领取选项计。宝箱按两席各自投票计。商店操作按选择商品或服务计，后续确认和删牌步骤另由原菜单分支处理。")
    add(table(["同一批非单选状态","状态数","分数相对差改变","首选改变"],[[KIND.get(k,k),x["n"],x["score_changed"],x["top_changed"]] for k,x in validation.items()]))
    add("下表固定完整模型 6201 的权重，每次仅撤回一项。差值为保留该项减撤回该项，不能与重新训练的消融混为一谈。重新训练会改变数据分布，临时遮蔽测的是部署时对某个输入或分支的依赖。")
    add(effect_table(pairs,[("retain_vs_"+name,CN[name].replace("撤回","保留").replace("换回旧战斗分支","保留新战斗分支").replace("遮蔽新增状态","保留新增状态")) for name in OFF]))
    add(campaign(dev,["baseline",MAIN,"off_reward","off_economy",F]))
    add(commerce(dev,[MAIN,"off_rest","off_shop","off_treasure",F]))
    add("## 5　看到奖励问题后追加的独立复验")
    add(f"开发集前 64 局暴露出奖励分支压低选牌和药水的现象。全 192 局中，原模型战后选牌 {a10['picks']} 次、拿药 {a10['potions']} 次，"
        f"完整模型分别为 {new['picks']} 和 {new['potions']} 次。限定方案恢复为 {fix['picks']} 和 {fix['potions']} 次。"
        "它与完整模型共用权重，仅在战后奖励菜单保留金币和遗物的分数修正，并扣除其他候选修正量的均值。其余奖励候选恢复原分数，所有合法选项仍可选。")
    add("开发集上还做了一项探索性核对。限定方案与撤回整个战后奖励分支相比，剩余分支完全相同。")
    add(effect_table(pairs,[("restricted_vs_focus","限定 − 完整，三次训练"),("restricted_vs_baseline","限定 − 原模型，三次训练"),
                           ("restricted_vs_off_reward","限定 − 撤回战后奖励，6201")]))
    add(f"第三行的平均楼层差为 {delta(pairs['restricted_vs_off_reward'],'floor')}，{emp(pairs,'restricted_vs_off_reward','floor')}。因此需要区分“重新开始选牌和药水”与“多选金币和遗物”可能带来的收益。")
    add("补充方案另用 192 个新种子，固定原模型、完整 6201 与限定 6201。它是看到开发现象后另外登记的复验。原来 256 局的主比较保持不变。")
    add(outcome_table(fresh,PARTS))
    add(campaign(fresh,PARTS))
    add(effect_table(pairs,[("confirm_repair","限定 − 完整"),("confirm_vs_baseline","限定 − 原模型"),("confirm_focus","完整 − 原模型")]))
    add(f"限定相对完整模型，平均楼层差 {delta(pairs['confirm_repair'],'floor')}，{emp(pairs,'confirm_repair','floor')}。"
        f"限定相对原模型，平均胜场差 {delta(pairs['confirm_vs_baseline'],'wins')}，至少一次精英胜变化 {delta(pairs['confirm_vs_baseline'],'any_elite')} 个百分点。"
        f"本次复验中，限定模型通关 {fresh[F]['totals']['clear']}/{fresh[F]['n']}。")
    add("## 6　把限定方案用于训练，并改变防护权重")
    extra=result["refine"]
    add("再用 6201 的同一批训练种子做两份小样本训练，各 288 局。第一份从训练开始即限定战后奖励的修正范围，第二份在此基础上把防护收益系数从 1.6 改为 1.0。仅用另外 192 个新种子复验，未用于选择主模型。")
    add(outcome_table(extra,list(extra)))
    add(f"训练期限定相对推理期限定，平均楼层变化 {delta(pairs['refine_1'],'floor')}。防护系数从 1.6 改到 1.0 后，平均胜场变化 {delta(pairs['refine_2'],'wins')}，至少四胜变化 {delta(pairs['refine_2'],'four')} 个百分点。详见[补充对照](防护权重.md)。")
    add("## 7　成本和结论边界")
    more=r["extra"]["models"]
    add(f"计入补充训练后，共 {trained+sum(x['episodes'] for x in more):,} 局训练、{steps+sum(x['steps'] for x in more):,} 步，原生通关 {overall+sum(x['wins'] for x in more)} 局。"
        f"另有 {trows} 局固定诊断复测与 {n_ensembles:,} 局策略评测。评测使用 192 个开发、256 个主留出和两批各 192 个复验种子，不能把同种子的不同模型视为独立试验。原生运行核对中，没有截断、异常中止、弃局、拒绝或计数错误。"
        f" 首份模型累计采样 {mr['steps']/mr['collect']:.1f} 步/秒，含优化更新为 {mr['steps']/(mr['collect']+mr['update']):.1f} 步/秒。训练使用 CPU，未初始化 CUDA。")
    add("开发对照先在每个评测种子内对三次训练求均值，再重采样种子。区间不包含未来重新训练的波动，多个次要比较未做多重检验校正。零成功时，配对差的全零区间只说明样本中没有差异，主指标应同时看 Wilson 区间。")
    add("当前的短期奖励能直接反馈金币和回血，对一次商店选择或升级如何影响后续精英战的估计仍然粗糙。后续可优先比较同种子多轨迹的跨房间信用分配，继续用原生整局胜利评测。")
    add(f"主模型 `{MAIN}` · [末轮权重](../evidence/main/train/{MAIN}/final-ema.pt) · [模型元数据](../evidence/main/train/{MAIN}/final.json) · [逐种子比较](paired.csv) · [分组数据](summary.json)")
    add(f"权重文件 SHA-256 为 `{mainplus['ema']['sha256']}`。需随上一阶段冻结分支一起加载，参见[运行方法](../README.md)。")
    save(dest/"实验报告.md",[x for x in repo])


def technical(dest,r,qa,checks,main,out):
    spec=load(out/"registration.json")
    local=load(HOME0/"local.json")
    code=spec["identity"]["host"]
    init=qa["actors"]
    models=r["models"]
    ev=r["panels"]
    rows=r["history"]
    first=next(q for q in models if q["name"]==MAIN)
    qas=checks["checks"][MAIN]
    hist=r["initial_traces"]
    totals=Counter()
    for x in models:
        totals.update({k:x[k] for k in ("steps","free","episodes","wins","act2","act3","c_updates","m_updates",
                              "collect","infer","update","block_seconds")})
    doc=[];add=doc.append
    add("# 训练、复现与信息边界")
    add("[实验报告](实验报告.md)　·　[训练配方](../schedule.json)　·　[训练记录](training.csv)　·　[逐模型记录](models.csv)　·　[完整性检查](integrity.json)")
    add("## 1　任务和训练信号")
    add("标准 A0 双静默猎手。一次原生 RESET 产生一局。两席共享策略，按提示归属调度。可由两席行动时按种子编号奇偶确定首次优先席，联合战斗每步交替。原生动作接受后重读状态，两席各保留自己的菜单历史及采样流。没有自动拿钱、单项代选、自动投票、规划搜索或推理回滚。")
    add(f"从 A10 的 warm1 战斗权重与 paired_h-4801 菜单 EMA 迁移。为战斗单独复制可训练编码器，共 {init['combat_base']:,} 个参数，去掉菜单头，增加 {init['state']:,} 个状态参数。资源分支 {init['resources']:,} 个参数，合计最多 {init['total']:,} 个可训练策略参数。计数不含冻结的原有菜单网络及独立的团队价值网络。")
    add("战斗分支输入自己可见的手牌和印刷数值、当前意图、自身能量与格挡、敌方目标等。新增 20 类状态含荆棘、虚弱、易伤、力量、敏捷、脆弱、中毒、无实体、人工制品等。只读当前席可见掩码允许的自身和存活敌人状态。其余可见状态只贡献数量。状态交互用于打分，不删除候选。")
    add("战后奖励、宝箱、休息处和商店四类菜单，在原有分数上叠加共享的学习修正。包含本席遗物和药水、物品标识、价格、余额、双方公开生命、地图阶段与本席历史。后续选牌、路径投票、事件和升级对象等继续用原网络。冻结分支仍可能因为前面动作改变而见到不同候选。")
    add("动作前的 24 维公开输入经过两个宽度为 64 的隐藏层，输出通关、进度和战斗结果三个价值估计。策略不接收这些训练标签。每局只有一个原生胜负，取 γ = λ = 1。通关项是 4 ×（团队通关指示量 − 通关价值）。不把发牌、使用物品、路线、进入后续幕或击败首领当作通关。")
    add("辅助目标在一局结束后构造，强度从第 1 轮的 1 线性降到第 24 轮的 0.65。含以下三项。")
    add("1. 进度由总胜场、额外的精英胜场、两倍首领胜场及两倍通过幕数之和除以 24 得到，最高为 1。减去进度价值后乘 1.4。\n"
        "2. 战斗结果为 0.60 × 该战胜利指示量 + 0.40 × 结束时全队生命占比。菜单用下一场战斗，无下一战时为零。减去战斗价值后，战斗和菜单分别乘 0.50 与 0.75。\n"
        "3. 局部回执根据动作前后变化计分。战斗项为（敌方生命减少 + 1.6 × 当前受击缺口减少 − 1.8 × 自身生命损失项）÷ 10，乘 0.90。敌方生命变化截到 30，防护和自身掉血分别截到 20，倒地另加 8 点损失。结束回合不直接获得该项，跨回合等边界按 [objectives.py](../objectives.py) 处理。战后按金币净增 ÷ 15 和遗物净增给分，休息处按 0.25 × 全队恢复 ÷ 21 给分，分量分别封顶后合计乘 1.3。")
    add("这些短期量来自实际状态差。召唤、阶段切换、最后一击与自动结算可能共同改变数值，不能当作精确归因。商店和宝箱没有指定物品或购买方向的手工奖励。未按卡名或怪物名指定出牌，也没有依据荆棘直接禁用攻击。")
    add("合计优势按战斗与四种菜单分别中心化，再截到 ±3。只给有两个或以上合法候选的状态计算策略损失。战斗权重为 1 + 第四战指示量 + 1.5 × 精英指示量，组内除以均值。两项重合时原始权重 3.5。此编号仅用于损失，不以未来对战信息挑选动作。")
    add("同步 PPO 每轮收满 12 支队伍。两席动作按时间合并，使用原行为对数概率。裁剪半径 0.2，梯度范数上限 0.5，KL 限制 0.025，普通组熵系数 0.001。战斗每批 384，最多 2 遍，菜单每批 128，最多 3 遍。战斗编码器、状态投影、补充分数、资源分支学习率分别为 0.000025、0.0009、0.002、0.004。每轮 EMA 留存系数 0.7。")
    add("## 2　训练和评测设计")
    add(table(["配置","名称","与完整训练的差异"],[[k,CN[k],ARM_NOTE[k]] for k in ARMS]))
    add("每轮 12 局，共 24 轮，每 8 轮保存一次模型、优化器和随机数状态并在固定诊断种子上测 12 局。没有根据这些样本挑选最佳轮。训练编号 6201、6202、6203 分别使用训练池第 0–287、288–575、576–863 号。共享起点不会保证分歧之后的环境随机消耗一致。")
    add(table(["首轮与完整组完全相同的轨迹数",*R],[[CN[k]]+[hist[rep][k] for rep in R] for k in ARMS]))
    add("开发集 192 个种子上，先算同一训练编号的差，再在每个种子内取三个编号的均值，最后对种子有放回重采样 5,000 次。单次撤回和两个留出面板直接对种子配对。置信区间采用百分位法，随机数种子 117923。所有分母按独立种子与完整队伍列出。")
    add("主留出集在推理前锁定 [两份模型](../evidence/main/holdout.json)。发现奖励问题后另行[登记限定方案](../evidence/scope/registration.json)，用[新种子及三份锁定身份](../evidence/scope/holdout.json)复验。开发集的限定与撤回战后奖励直接对比属于事后诊断。")
    add("## 3　分组结果")
    add(outcome_table(ev["dev"],list(ev["dev"])))
    add(rates(ev["dev"],["baseline",MAIN,"uniform-6201","no_status-6201","old_economy-6201","old_combat-6201",F]))
    add("训练编号之间的不确定性可通过逐次配对差检查。下表每格依次列出 6201、6202、6203。")
    add(table(["完整组减去","平均层","至少四胜，百分点","至少一次精英胜，百分点"],
      [[CN[k]]+[" / ".join(signed(x,100 if m in BINARY else 1)
         for x in r["comparisons"]["focus_vs_"+k]["metrics"][m]["per_replica"]) for m in ("floor","four","any_elite")]
         for k in ("baseline","uniform","no_status","old_economy","old_combat","win_only")]))
    add("## 4　吞吐量和内存")
    add(f"本机环境为 {local['processor']}，物理内存 {local['ram']} GiB，Windows {local['os']}，{local['runtime']}，PyTorch {first['version']}。训练用两个原生宿主与单线程 CPU 推理。训练与部分评测同时运行，速度会受后台负载影响。")
    add(f"训练共 {totals['episodes']:,} 局，{totals['steps']:,} 个已接受动作，其中 {totals['free']:,} 个动作有多个候选。"
        f"采样 {totals['steps']/totals['collect']:.1f} 步/秒，计入更新后 {totals['steps']/(totals['collect']+totals['update']):.1f} 步/秒。"
        f" 含固定诊断局、启动和存盘等块内开销，累计 {totals['block_seconds']/60:.1f} 分钟。"
        f" 训练进程和其宿主合计 RSS 的采样峰值为 {max(x['peak_rss'] for x in models):,.1f} MiB。未初始化 CUDA，模型无 CUDA 显存分配。记录到的整机显卡用量包含桌面等其他程序。")
    add(table(["训练模型","训练局","通关","进二幕","进三幕","最远","动作数","战斗更新","菜单更新","采样步/秒","含更新步/秒","峰值 MiB"],[
         [m["name"],m["episodes"],m["wins"],m["act2"],m["act3"],m["best"],f"{m['steps']:,}",m["c_updates"],m["m_updates"],
          f"{m['steps']/m['collect']:.1f}",f"{m['steps']/(m['collect']+m['update']):.1f}",f"{m['peak_rss']:.1f}"] for m in models]))
    add("上表为主实验 18 份训练。两份[追加训练](防护权重.md)独立统计。一局内步数随策略改变。各组预算按完整对局数匹配，动作和优化器更新总量可以不同。训练指标含随机采样，评测采用单步未填充贪心。")
    add(table(["主留出","已接受步数","每秒步数","中位 µs","95 分位 µs","99 分位 µs"],[
        [title(k),m["totals"]["steps"],f"{m['totals']['steps']/m['audit']['seconds']:.1f}",
         *[m["audit"]["latency_us"][t] for t in ("p50","p95","p99")]] for k,m in ev["test"].items()]))
    add("计时从收到当前帧开始，到选定合法动作结束，包含特征处理与本机调度开销，不包含提交之后等待宿主结算的时间。")
    add("## 5　重放与隔离检查")
    add(f"在独立样本上验证零初始化迁移与原轨迹完全一致 {qa['transfer_exact']} 局，重载后再次执行一次优化，参数一致。"
        f" 两席的战斗和菜单均对照自动微分与中心差分，最大绝对差 {max(abs(v['analytic']-v['central']) for v in qa['gradient']):.3g}。"
        f" 正式训练中首次更新前行为概率比相对 1 的最大偏差为 {max(max(e['combat_frozen_error'],e['menu_frozen_error']) for e in rows):.3g}。")
    add(f"对 {checks['tested']} 个部署配置重新验证本席投影，共做 {checks['mutations']:,} 次隐藏字段扰动或席位对换，原始分数完全一致。"
        f"跨批次填充的最大绝对误差为 {max(c['invariance']['max_padding_error'] for c in checks['checks'].values()):.3g}。"
        f" 完整 6201 的可见荆棘正控最大分数变化为 {max(qas['invariance']['power_controls']):.6f}，同权重遮蔽后为 {max(checks['checks']['mask_status']['invariance']['power_controls']):.6f}。这些为覆盖样本检查。")
    add("不向策略开放未翻牌顺序、未来 RNG、队友私有手牌、未揭示房间或奖励。价值网络只使用决策前的公开摘要。轨迹摘要用于执行后核对，观察标签、动作回执和复盘信息不回流到评测策略。")
    add(table(["组别","固定奖励菜单数","保留修正的金币或遗物候选","恢复基准的其余候选"],[
         [k,v["prompts"],v["retained"],v["restored"]] for k,v in checks["restrictions"].items()]))
    add("本机原生无头宿主验证同一局中两席的动作与结算。没有启动 Steam 客户端或实际网络房间。所有报告中的通关指宿主原生团队 WIN。")
    add("## 6　文件和协议身份")
    add(table(["对象","标识"],[["游戏程序集 SHA-256",code["sts2_sha256"]],["宿主",code["stamp"]+" · "+code["label"]+" · "+code["driver_api_version"]],
       ["词表",code["vocab_hash_hex"]],["目录表",code["catalog_hash_hex"]],["A0 迁移基线",spec["interface"]],["训练",r["core"]],
       ["评测",r["eval"]],["补充复验",r["supplement"]],["主模型部署标识",ev["test"][MAIN]["policy"]]]))
    add("部署标识还绑定推理开关与冻结分支，不能和权重文件散列混用。原始证据在 [evidence](../evidence)，脚本会检查每个文件的散列及原生计数。")
    add("[成对比较](paired.csv)　·　[同阵容对照](matched.csv)　·　[固定状态明细](fixed-states.csv)　·　[固定荆棘逐帧](fixed-choices.csv)　·　[逐轮诊断](monitors.csv)")
    save(dest/"技术与审计.md",doc)


def cases_report(dest,r,sets,risk,runs,points,labels,main=OUT0):
    n=labels["names"]
    def tr(code):
        return "、".join(n["monsters"].get(k,k) for k in code.split("+")) if code else "—"
    d=[];add=d.append
    add("# 对局诊断和可见荆棘案例")
    add("[打开逐步复盘](replay.html)　·　[训练及主评测](实验报告.md)　·　[首个分歧表](replays.csv)")
    add(f"从主留出与开发集中选择最远、改善最大、退步最大、首次额外精英胜利、末步非结束回合等种子，共 {len(points)} 对。"
        f" 两个模型各自从头重放，核对了 {len(runs)} 局、{sum(len(x['steps']) for x in runs):,} 个动作。"
        " 同一个种子可能同时满足多项条件。重放不计入胜率。这里的动作编号从 1 开始，原始文件从 0 开始。")
    add(table(["样本","种子","入选原因","首个动作差异","楼层变化","胜场变化"],
          [[SPLIT[x["split"]],x["seed"],"、".join(TAGS[t] for t in x["criteria"]),
            f"第 {x['first']+1} 步，{x['floor']} 层" if x["first"] is not None else "无",
            f"{x['old_depth']} → {x['new_depth']}",f"{x['old_wins']} → {x['new_wins']}"] for x in points]))
    add("“首个动作差异”比较当前席与原生动作下标。分歧后，房间和候选可能不同。复盘里的原始策略分数只能在同一帧内比较。")
    add("## 主留出集的失败分布")
    for model in ("baseline",MAIN):
        seq=sets["test"][model]
        m=r["panels"]["test"][model]
        far=[row for row in seq if row["floor"]==m["max_floor"]]
        top=Counter(row["lineup"] for row in seq if row["lineup"] and row["result"]=="loss")
        lost=[x for x in seq if x["result"]=="loss" and x["lineup"]]
        add("### "+title(model))
        add(f"最远第 {m['max_floor']} 层，共 {len(far)} 局。前五个并列种子为 "+"、".join(x["seed"] for x in far[:5])+"。")
        add(f"战斗内失败 {len(lost)} 局。其中 {sum(bool(x['low_last']) for x in lost)} 局进入最后一战时全队生命不超过上限一半，"
            f"{sum(bool(x['earlier_ko']) for x in lost)} 局在终局动作之前出现过单席倒地。两个标记可重叠。")
        if top:
            add(table(["失败战起始敌方阵容","败局数","占战斗败局"],[[tr(k),v,pct(v,len(lost))] for k,v in top.most_common(6)]))
        add("敌方阵容频次同时受路径与遭遇概率影响。进入战斗后新召唤的单位不改变初始阵容。")
    add("## 第四战与精英战")
    bag=defaultdict(list)
    with (dest/"test-fights.csv").open("r",encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            bag[row["model"]].append(row)
    lines=[]
    for name,rows in bag.items():
        fourth=[x for x in rows if int(x["ordinal"])==4]
        floors=Counter(int(x["floor"]) for x in fourth)
        require(len(fourth)==r["panels"]["test"][name]["totals"]["fight4_seen"],"fourth floor distribution")
        rooms=Counter(x["room"] for x in fourth)
        lines.append([title(name),len(fourth),f"{min(floors)} 至 {max(floors)}",median(floors.elements()),
            rooms["Monster"],rooms["Elite"],rooms["Boss"],sum(v["prior_event"]=="True" for v in fourth)])
    add("主留出集中的第四战出现在以下全局楼层。最后一列只表示同一层先出现事件提示，可能与普通战、精英战等列重叠。")
    add(table(["模型","进入第四战","全局楼层范围","中位数","普通","精英","首领","同层先有事件"],lines))
    exposure=[]
    for key,label in (("fourth","第四战"),("elite","精英战")):
        encounters=defaultdict(lambda:defaultdict(list))
        for name,rows in bag.items():
            for x in rows:
                if (int(x["ordinal"])==4 if key=="fourth" else x["room"]=="Elite"):
                    encounters[x["lineup"]][name].append(x)
        lines=[]
        for encounter,by_name in sorted(encounters.items(),key=lambda item:(-sum(map(len,item[1].values())),item[0])):
            row=[tr(encounter)]
            for name in ("baseline",MAIN):
                games=by_name[name]
                count=len(games)
                won=sum(g["status"]=="won" for g in games)
                rounds=mean(int(g["rounds"]) for g in games) if count else None
                hp=mean(sum(json.loads(g["hp"])) for g in games) if count else None
                exposure.append(dict(stage=key,lineup=encounter,model=name,n=count,won=won,entry_hp=hp,rounds=rounds))
                row.extend([frac(won,count),decimal(hp),decimal(rounds)])
            lines.append(row)
        if lines:
            add("主留出集"+label+"按双方遭遇场次之和排序，列出最常见的六种初始敌方阵容。战斗条件随路线与构筑改变，下列数字不作单一机制归因。")
            add(table(["初始阵容","原胜 / 遇","原生命","原回合","新胜 / 遇","新生命","新回合"],lines[:6]))
    csv_file(dest/"test-encounters.csv",exposure)
    add("查看[全部阵容记录](test-encounters.csv)。同一场精英战可以恰好也是第四战，两类不可加总。")
    add("开发集比较两份策略都走到同一编号、同样起始阵容的子集。第四战另要求房间类型相同。完整的每场记录包括两席进场生命、金钱、回合与出牌次数。")
    add("原模型 → 完整 6201")
    add(encounter_table(same_encounter([sets["dev"]["baseline"]],[sets["dev"][MAIN]])))
    add("原模型 → 限定 6201")
    add(encounter_table(same_encounter([sets["dev"]["baseline"]],[sets["dev"][F]])))
    add("## 训练败局中最后一步为出牌的情况")
    events=risk["cases"]
    target=[x for x in events if x["thorns"] and x["thorns"][0]["unsafe"]]
    add(f"全部训练轨迹有 {len(events)} 局在最后一步出牌后被判团队死亡。逐一重放已发生的动作，原生观察及动作摘要逐条匹配。"
        f" 其中 {len(target)} 条命中单次荆棘数值不低于生命与格挡之和的筛查。相同起始种子在不同配置中可能产生重复状态，不能把这些行当作独立测试局。")
    if target:
        chosen=next((x for x in target if x["source"]==MAIN),target[0])
        s=chosen["observation"];t=chosen["thorns"][0]
        a=t["targets"][str(t["selected"])]
        move=n["cards"].get(a["card"],a["card"])
        enemy=n["monsters"].get(a["enemy"],a["enemy"])
        add(f"例如训练模型 {chosen['source']} 在第 {chosen['version']+1} 轮，种子 `{chosen['seed']}`，全局第 {s['floor']} 层，"
            f"第 {s['step']+1} 步，席 {1+s['seat']} 生命 {t['hp']}、格挡 {t['block']}。"
            f"它抽样打出{move}，攻击有 {a['stacks']} 层荆棘的{enemy}，回执中该席生命为 {t['after']}。")
        def choice(o):
            nm=n["cards"].get(o.get("card"),o.get("card"))
            return "结束回合" if o["label"]=="END_TURN" else nm or o["label"]
        add(table(["该帧合法候选","原模型","完整 6201","遮蔽新增状态","只遮荆棘","当局抽样提交"],
          [[f"{i+1}. {choice(o)}"]+[f"{x['logits'][i]:.3f}"+(" ✓" if x["selected"]==i else "")
             for x in [chosen["scores"]["baseline"],chosen["scores"][MAIN],chosen["scores"]["mask_status"],chosen["without_thorns"]]]+
             ["✓" if i==chosen["sampled"] else ""] for i,o in enumerate(s["options"])]))
        add("四列得分来自训练结束后加载的只读模型，✓ 标出它们各自的贪心首选。末列是原训练局的随机采样结果。")
        branch=main/"last-choice"
        if (branch/"choice.json").exists():
            from runner import native
            audit=load(branch/"choice.json")
            paths=sorted(audit["outcomes"],key=lambda z:z["local_index"])
            require(audit["original"]==chosen["trace"]==paths[chosen["sampled"]]["trace"] and
                    audit["seed"]==chosen["seed"] and audit["step"]==s["step"] and
                    [x["local_index"] for x in paths]==list(range(len(s["options"]))) and
                    len({x["prefix"] for x in paths})==1 and len({x["trace"] for x in paths})==3 and
                    all(x["steps"]==s["step"]+1 and x["receipt"]=="DEATH" and x["hp"]==[0,0] for x in paths)
                    and native(branch/"host.log",audit["receipts"])==audit["counters"] and
                    audit["counters"]["deaths"]==3,"training branch receipt")
            add("### 改为结束回合能否活下来")
            add(f"不能。固定前 {s['step']} 次动作和最后一个观测，逐一提交本席的三个合法选项。"
                "原动作重现了完整轨迹，另两个选择也都在同一步触发团队死亡。没有出现新的决策机会。"
                "这只说明这条训练轨迹在最后一个决策点已无生路。要判断能否更早避险，还需检查此前的决策。")
            add(table(["末步选择","行动后生命（席一 / 席二）","下一次决策","宿主结果"],
                [[f"{i+1}. {choice(s['options'][i])}","0 / 0","无","团队死亡"] for i,x in enumerate(paths)]))
            add("三次[诊断重放](../evidence/main/last-choice/choice.json)都来自同一条训练轨迹。"
                "它们不参与模型选择、更新、胜率统计或正式对局中的动作选择。")
        else:
            add("这里仅比较同一状态的动作分数。没有重放替代动作，不能据此推断结束回合的结果。")
    add("[训练末步记录](terminal-plays.csv)　·　[主留出战斗](test-fights.csv)　·　[主留出荆棘机会](test-thorns.csv)　·　[主留出菜单操作](test-actions.csv)　·　[开发集逐场](dev-fights.csv)")
    save(dest/"复盘.md",d)


def render(main=OUT0,out=EVID,proof=PROOF,dest=DEFAULT,expect_resume=True):
    from refine_report import collect_r,sprint
    from thorns0 import review as check_thorns
    r,sets=analyze(main,out,proof,out/"scope",dest,expect_resume)
    collect_r(r,sets,main,out,dest,expect_resume)
    r["direct"],direct=check_thorns(main,out)
    csv_file(dest/"thorns-paired.csv",direct)
    dump(dest/"summary.json",r)
    qa,checks,risk,runs,points=collect_proof(r,main,out,proof,dest)
    labels=load(HOME0/"labels.json")
    bench_report(dest,r,sets,qa,checks,risk,main)
    technical(dest,r,qa,checks,main,out)
    cases_report(dest,r,sets,risk,runs,points,labels,main)
    sprint(dest,r,checks)
    dashboard(dest/"index.html",r,sets,checks,risk)
    timeline(dest/"replay.html",runs,labels["names"])
    print("REPORT",dest,sum(q["episodes"] for q in r["models"]+r["extra"]["models"]),"training games",
        sum(x["n"] for group in r["panels"].values() for x in group.values()),"scored games",
        len(runs),"exact diagnostic replays",flush=True)
    return r


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--main",type=Path,default=OUT0)
    cli.add_argument("--out",type=Path,default=EVID)
    cli.add_argument("--proof",type=Path,default=PROOF)
    cli.add_argument("--dest",type=Path,default=DEFAULT)
    cli.add_argument("--portable",action="store_true",help="Allow omitted intermediate training snapshots")
    a=cli.parse_args()
    portable=a.portable or (ROOT/"manifest.sha256.json").is_file()
    render(a.main,a.out,a.proof,a.dest,not portable)
