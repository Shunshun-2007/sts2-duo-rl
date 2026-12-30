"""Fixed pilot checks at 128 paired development seeds. Never include these in blind totals."""
from pathlib import Path
import argparse
from act_base import ROOT,load,digest,require
from act_plan import training
from act_eval import evaluate_spec,validate,compare_prefixes
from act_path_eval import FILE,verify,deployment,design
from act_proof import RELEASE
from act_continue import LONG,reserve,specification,deploy,model,BUNDLE
from act_scores import totals,aligned
from act_report import data_file
from act_prep_spec import SCOPES,reserve as prep_reserve
from act_prep import weights,specification as prep_spec,publish as prep_publish,model as prep_model
import act_rescue as sil
import act_mirror as mirror
import act_visible as visible
import act_focus as focus
import act_adapt as adapt

DEST = ROOT/"docs/results-acts-dev"
FIRST = ("merged","G-9901","B-9901","E-9901")
MAP = ("M","L-9901","P-9901")
N = 128


def expected(lock,bank,k):
    if k in FIRST:
        return evaluate_spec(lock,RELEASE,k,"dev",N)[0]
    d = load(FILE)
    if k in MAP:
        verify(d,bank,load(RELEASE/"bank.json"))
        sig,_ = deployment(d,RELEASE,lock,k)
        cfg = design(lock,"dev",N,{k:sig})
    elif k in (mirror.KEY,visible.KEY):
        experiment = mirror if k==mirror.KEY else visible
        reg,_ = reserve(lock,bank)
        x = experiment.reserve(reg)
        w = experiment.variant(mirror.parent(lock,reg),x)
        cfg = experiment.spec(lock,x,w,"dev",N)
    elif k in adapt.KEYS:
        reg,_ = reserve(lock,bank)
        ready = prep_reserve(reg)
        study = adapt.reserve(lock,reg,ready)
        w,x = weights(lock,reg),prep_publish(lock,reg,ready)
        cfg = adapt.spec(lock,study,w,x,adapt.publish(study,w,x),"dev",N)
    elif k==focus.KEY:
        reg,_ = reserve(lock,bank)
        ready = prep_reserve(reg)
        study = focus.reserve(lock,reg,ready)
        w = weights(lock,reg)
        actor = focus.publish(study,w,prep_publish(lock,reg,ready))
        cfg = focus.spec(lock,study,w,actor,"dev",N)
    elif k in SCOPES:
        reg,_ = reserve(lock,bank)
        prep = prep_reserve(reg)
        actor = prep_publish(lock,reg,prep)
        cfg = prep_spec(lock,prep,"dev",N,{k:prep_model(weights(lock,reg),actor,k)})
    elif k in sil.ARMS:
        reg,_ = reserve(lock,bank)
        prep = prep_reserve(reg)
        actor = prep_publish(lock,reg,prep)
        w = weights(lock,reg)
        saved = sil.reserve(prep)
        nets = sil.publish(saved,w)
        cfg = sil.design(lock,saved,"dev",N,{k:sil.model(w,actor,nets,k)})
    else:
        reg,_ = reserve(lock,bank)
        w = deploy(lock,reg,BUNDLE,k)
        cfg = specification(lock,reg,"dev",N,{k:model(d,w)})
    return dict(identity=digest(cfg),design=cfg)


def report(runs):
    units = sum(sum(v["steps"] for v in rows) for rows in runs.values())
    lines = ["# 128 个开发开局，固定第一条训练流","",
        "这是开发集对照，与独立留出集分开统计。本表固定使用第一条训练流 9901，"
        "每种策略对每个种子只从头运行一次，直到团队自然胜负。","",
        "| 策略 | 至少四胜 | 赢过精英 | 见首领 | 首领胜 | 到第二幕 | 二幕遇战 | 首战胜 | 连胜两场 | 第三幕 | 全局胜 | 均层 | 最远 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pairs = [("merged","G-9901"),("G-9901","B-9901"),("B-9901","E-9901"),
             ("merged","M"),("E-9901","L-9901"),("L-9901","P-9901"),
             ("P-9901","long-G"),("long-G","long-B"),("long-B","long-E"),
             ("long-E","ready-deck"),("long-E","ready-camp"),("long-E","ready-both"),
             ("ready-camp","ready-both"),("ready-deck","ready-both"),
             ("long-E","sil-B"),("sil-B","sil-E"),("ready-both","ready-sil-B"),("ready-sil-B","ready-sil-E")]
    pairs.append((mirror.REF,mirror.KEY))
    pairs.append((visible.REF,visible.KEY))
    pairs.append((focus.REF,focus.KEY))
    pairs += [(adapt.REF,adapt.KEYS[0]),adapt.KEYS]
    for k,rows in runs.items():
        t = totals(rows)
        nums = [t[c] for c in ("four","elite","boss","boss_win","enter","fight2","first2","both2","act3","win")]
        lines.append(f"| {k} | "+" | ".join(map(str,nums))+f" | {t['floor']/N:.2f} | {t['best']} |")
    legend = "G 在合并策略上加通用战斗，B 再换首领战，E 再换第二幕前两战。"
    if "M" in runs:
        legend += "M 只给合并策略加选路。L 与 P 都给 E 加选路，L 只对眼前房间评分，P 还参考后续两层的公开节点。"
    if "long-E" in runs:
        legend += "long 系列从 P 继续训练，依次替换沿途、首领和第二幕头两场。"
    if "ready-both" in runs:
        legend += "ready 系列在 long-E 上分别改选牌、休息处与商店，最后同时开启两项改动。"
    if "sil-B" in runs:
        legend += "sil 与 ready-sil 分别在原续训与新整备策略上替换首领、第二幕前两战的自模仿权重。"
    if mirror.KEY in runs:
        legend += "mirror-B 从 long-E 开始，只对首领战权重做正反成对扰动训练。"
    if visible.KEY in runs:
        legend += "visible-B 保留 long-E 的其余策略，只修正首领 PPO 训练中的不可见血量处理。"
    if focus.KEY in runs:
        legend += "focus-deck 以 ready-deck 为起点，仅继续训练第一幕首领前卡牌奖励。"
    if adapt.KEYS[1] in runs:
        legend += "deck-B 与 deck-E 在 ready-deck 的构筑下分别重练首领、再重练第二幕前两战，使用独立的 768 个训练开局。"
    lines += ["",legend,"",
              "## 哪些种子的结局变化了","",
              "前两列计第一幕通过情况，两列相减就是净新增的过幕局数。最后两列比较每个种子的最高楼层。","",
              "| 对照 → 处理 | 仅处理过幕 | 仅对照过幕 | 处理走更远 | 处理走更近 |",
              "|---|---:|---:|---:|---:|"]
    for a,b in pairs:
        if b not in runs:
            continue
        def gain(x,y,k):
            return sum(v[k]>u[k] for u,v in zip(runs[x],runs[y],strict=True))
        lines.append(f"| {a} → {b} | {gain(a,b,'enter')} | {gain(b,a,'enter')} | "
                     f"{gain(a,b,'floor')} | {gain(b,a,'floor')} |")
    lines += ["",f"共 {len(runs)*N:,} 次完整队局、{units:,} 次受理决策，未记录到宿主错误或中止。"
              "替换首领和第二幕策略时均逐局核对干预前缀。没有遇到目标战的轨迹也要完全一致。","",
              "[方法](../ACTS.md) · [逐种子记录](scores/)",""]
    return "\n".join(lines).encode("utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    p.add_argument("--through",choices=("first","path","continue","ready","rescue","mirror","visible","focus","adapt"),default="continue")
    a = p.parse_args()
    lock,bank = training()
    keys = FIRST if a.through=="first" else FIRST+MAP if a.through=="path" else FIRST+MAP+LONG
    if a.through in ("ready","rescue","mirror","visible","focus","adapt"):
        keys += tuple(SCOPES)
    if a.through in ("rescue","mirror","visible","focus","adapt"):
        keys += sil.ARMS
    if a.through in ("mirror","visible","focus","adapt"):
        keys += (mirror.KEY,)
    if a.through in ("visible","focus","adapt"):
        keys += (visible.KEY,)
    if a.through in ("focus","adapt"):
        keys += (focus.KEY,)
    if a.through=="adapt":
        keys += adapt.KEYS
    runs,files = {},{}
    for k in keys:
        sub = "" if k in FIRST else "path" if k in MAP else "continue" if k in LONG else "ready" if k in SCOPES else "rescue"
        if k==mirror.KEY:
            sub = "mirror"
        if k==visible.KEY:
            sub = "visible"
        if k==focus.KEY:
            sub = "focus"
        if k in adapt.KEYS:
            sub = "adapt"
        src = a.export/sub/f"dev-{N}/share" if a.export else DEST/"scores"
        obj = load(src/(k+".json"))
        runs[k] = validate(obj,expected(lock,bank,k),k)
        files[f"scores/{k}.json"] = data_file(obj)
    compare_prefixes(runs)
    if "long-E" in runs:
        aligned(runs["long-G"],runs["long-B"],"boss")
        aligned(runs["long-B"],runs["long-E"],"early")
    if mirror.KEY in runs:
        aligned(runs[mirror.REF],runs[mirror.KEY],"boss")
    if visible.KEY in runs:
        aligned(runs[visible.REF],runs[visible.KEY],"boss")
    if adapt.KEYS[1] in runs:
        aligned(runs[adapt.REF],runs[adapt.KEYS[0]],"boss")
        aligned(runs[adapt.KEYS[0]],runs[adapt.KEYS[1]],"early")
    if "sil-E" in runs:
        for x,b,e in (("long-E","sil-B","sil-E"),("ready-both","ready-sil-B","ready-sil-E")):
            aligned(runs[x],runs[b],"boss")
            aligned(runs[b],runs[e],"early")
    files["README.md" if a.through=="continue" else a.through+".md"] = report(runs)
    for name,raw in files.items():
        path = DEST/name
        if a.export and not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        require(path.read_bytes()==raw,"different development report")
    print("PASS",len(keys),"policies on",N,"distinct development seeds")


if __name__=="__main__":
    main()
