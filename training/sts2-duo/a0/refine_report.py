"""Analyze the post-hoc two-model experiment separately from the main evaluation."""
from compare0 import *
from refine0 import (PARAM,REP,MODELS_R,model_dir,evaluate_r,holdout_r,RULES_R,verified_r)
from baseline import compare as equivalent


def collect_r(report,sets,main,out,dest,expect_resume):
    root=out/"refine"
    token=verified_r(root,main,out)
    panels=load(out/"panel.json")["partitions"]
    lock=holdout_r(token,root,main,out)
    require(all(report["panels"]["confirm"][k]["policy"]==lock[k]["policy_sha256"]
                for k in ("baseline",FIX[0])),"wrong follow-up controls")
    conditions={};per_seed={};battles=[];shots=[];menus=[]
    recorded=[];epochs0=[];mon0=[]
    original=main/"train"/MAIN
    for name in PARAM:
        base=model_dir(root,name)
        require(load(base/"init.json")==load(original/"init.json"),"paired initialization")
        equivalent(read_rows(original/"block-00/e00.jsonl.gz"),read_rows(base/"block-00/e00.jsonl.gz"))
        info,h,m=for_model("focus",REP,token,panels,root/name,expect_resume)
        for block in groups():
            folder=base/f"block-{block:02}"
            require(load(folder/"done.json")["variant"]==name,"wrong training condition")
            for e in epochs(block):
                meta=load(folder/f"e{e:02}.json")
                trials=read_rows(folder/f"e{e:02}.jsonl.gz")
                require(meta["variant"]==name and meta["original_effects"]==digest([x["effects"] for x in trials]),
                        "effect identity mismatch")
        require(info["change"]==dict(combat=True,resources=True),"follow-up did not learn")
        recorded.append(dict(info,arm=name,name=name))
        epochs0+=[dict(x,arm=name,name=name) for x in h]
        mon0+=[dict(x,name=name) for x in m]
    for name in MODELS_R:
        data,rows,counts,states,choices=evaluate_r(name,token,root,main,out)
        gs=[showgame(r) for r in rows]
        fs=[x for r in rows for x in fight_rows(r)]
        summary=aggregate(gs,fs)
        require(data["wins"]==summary["totals"]["clear"] and data["policy_sha256"]==lock[name]["policy_sha256"],
                "follow-up score")
        summary.update(name=name,split="test",policy=data["policy_sha256"],audit=dict(counts=counts))
        summary["receipts"]=item_counts(summary,choices)
        conditions[name]=summary
        per_seed[name]=gs
        battles.extend(dict(model=name,**x) for x in fs)
        shots.extend(dict(model=name,**x) for x in states)
        menus.extend(dict(model=name,**x) for x in choices)
    pairs={}
    for i,(before,after) in enumerate(RULES_R["contrasts"]):
        a,b=[per_seed[before]],[per_seed[after]]
        pairs["refine_"+str(i)]=dict(section="refine",before=[before],after=[after],
                       metrics=paired(a,b),matched=same_encounter(a,b))
    csv_file(dest/"refine-models.csv",[columns(k,v) for k,v in conditions.items()])
    csv_file(dest/"refine-teams.csv",(dict(model=k,**x) for k,gs in per_seed.items() for x in gs))
    csv_file(dest/"refine-fights.csv",battles)
    csv_file(dest/"refine-thorns.csv",shots)
    csv_file(dest/"refine-actions.csv",menus)
    csv_file(dest/"refine-training.csv",epochs0)
    csv_file(dest/"refine-monitors.csv",mon0)
    csv_file(dest/"refine-learners.csv",recorded)
    csv_file(dest/"refine-paired.csv",(dict(comparison=k,metric=m,before=v["before"],after=v["after"],**item)
                      for k,v in pairs.items() for m,item in v["metrics"].items()))
    sets["refine"]=per_seed
    report["panels"]["refine"]=conditions
    report["comparisons"].update(pairs)
    report["extra"]=dict(identity=token,models=recorded,history=epochs0,monitor=mon0,contrast=RULES_R["contrasts"])
    dump(dest/"summary.json",report)
    return conditions


def sprint(dest,r,fixed):
    from report0 import (campaign,commerce,rates,save,effect_table,matched,table,delta,emp,combat_stats,
                         title,outcome_table,paths,decimal,pct,frac)
    data=r["panels"]["refine"]
    pairs=r["comparisons"]
    x=r["extra"]
    first,last=PARAM
    seq=[("refine_"+str(i),label) for i,label in enumerate([
            "防护 1.0 − 原模型","训练期限定 − 推理期限定","防护 1.0 − 防护 1.6","防护 1.6 − 原模型"])]
    g,h=data[first]["totals"],data[last]["totals"]
    note=[]
    add=note.append
    add("# 追加试验　奖励修正范围与第四战的战斗节奏")
    add("[主报告](实验报告.md)　·　[预登记](../evidence/refine/registration.json)　·　[模型锁定](../evidence/refine/holdout.json)　·　[逐局数据](refine-teams.csv)　·　[配对区间](refine-paired.csv)")
    add("在开发集首份模型出现战后拿牌减少、第四战回合变长后追加。此时尚未运行主留出与前项独立复验。两个新配置都用训练编号 6201，从原模型重新训练 288 局。另选 192 个互不重叠的新种子，每个模型各走一次。仅有一个训练编号，不能代表重训的波动。")
    add("**两个问题分开检验。** 先将限定方案从只用于推理改为从第一步训练就执行。在战后奖励中，金币与遗物保留修正，其他选项恢复原分数。修正全程参与梯度计算，仍由模型从全部合法项中选择。再固定这个训练方式，只把训练中缩小受击缺口的收益系数从 1.6 改到 1.0。其他辅助系数、战斗权重、随机流、终局定义和选模规则保持一致。")
    add("两种配置第一个 12 局批次的完整动作和原始效果记录均与原完整训练首批相同。梯度更新后，策略分歧会影响后续采样。下表的“仅修正金币与遗物”指对原完整训练 6201 的末轮模型仅在推理时施加限定。")
    add(outcome_table(data,MODELS_R))
    add(effect_table(pairs,seq))
    add("## 第四战和精英战")
    add(rates(data,MODELS_R))
    add(combat_stats(data,MODELS_R))
    add(f"把防护收益系数从 1.6 改为 1.0，第四战平均回合从 {data[first]['stages']['4']['rounds']:.2f} 变到 {data[last]['stages']['4']['rounds']:.2f}，"
        f"至少四胜变化 {delta(pairs['refine_2'],'four')} 个百分点，至少一次精英胜变化 {delta(pairs['refine_2'],'any_elite')} 个百分点。平均楼层变化 {delta(pairs['refine_2'],'floor')}，{emp(pairs,'refine_2','floor')}。")
    add("限定 1.6 → 限定 1.0 的共同遭遇子集如下，仅作描述。")
    add(matched(pairs["refine_2"]))
    add("## 资源选择和训练成本")
    add(campaign(data,MODELS_R))
    add(commerce(data,MODELS_R))
    add(table(["训练配置","局数","训练通关","进二幕","最远","动作","战斗更新","资源更新","采样步/秒","含更新步/秒","RSS MiB"],
         [[title(q["name"]),q["episodes"],q["wins"],q["act2"],q["best"],q["steps"],q["c_updates"],q["m_updates"],
           decimal(q["steps"]/q["collect"]),decimal(q["steps"]/(q["collect"]+q["update"])),decimal(q["peak_rss"])]
           for q in x["models"]]))
    add(table(["独立固定状态检查","干扰与换席","荆棘直击 / 机会","奖励分差改变","首选改变"],
        [[title(k),fixed["checks"][k]["invariance"]["privacy"],frac(fixed["paired"][k]["direct"],fixed["paired"][k]["n"]),
          d["score_changed"],d["top_changed"]] for k in PARAM for d in [fixed["checks"][k]["fixed_states"]["REWARD"]]]))
    add(f"新配置在本面板的整局通关分别为 {g['clear']}/{data[first]['n']} 和 {h['clear']}/{data[last]['n']}。"
        "主实验仍只评价原先指定的模型，不把多个面板里分数最高者改为主结果。")
    add("[每战明细](refine-fights.csv)　·　[逐轮采样](refine-training.csv)　·　[每组训练](refine-learners.csv)　·　[资源回执](refine-actions.csv)　·　[荆棘记录](refine-thorns.csv)")
    add("补充试验身份为 `"+x["identity"]+"`。")
    save(dest/"防护权重.md",note)
