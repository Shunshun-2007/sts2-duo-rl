"""Curated seed pairs from public scores, plus an optional local directory of verified replays."""
import argparse
from html import escape
from pathlib import Path
from act_base import require
from act_report import TARGET,data_file
from act_audit import read_scores,comparisons


def select(runs):
    n = len(runs["base"])
    require(n>0 and all(len(v)==n for v in runs.values()),"different panels")
    cases,used = [],set()
    def add(title,a,b,i,note):
        x,y = runs[a][i],runs[b][i]
        require(a!=b and x["seed"]==y["seed"] and x["priority"]==y["priority"],"different seeds or seats")
        if i not in used:
            used.add(i)
            cases.append(dict(title=title,index=i,seed=y["seed"],a=a,b=b,note=note))
    def choose(title,a,b,ok,note):
        # Select for readability only. Prefer the largest floor reached by the successful policy.
        available = [i for i,(x,y) in enumerate(zip(runs[a],runs[b],strict=True))
                     if i not in used and ok(x,y)]
        if available:
            i = max(available,key=lambda j:(runs[b][j]["floor"],runs[b][j]["battles"],-j))
            add(title,a,b,i,note)
    far,k = max(((j,key) for key in runs for j in range(n)),
                key=lambda p:(runs[p[1]][p[0]]["floor"],runs[p[1]][p[0]]["battles"],-p[0],p[1]))
    controls = [a for a,b in comparisons(runs) if b==k]+["base","merged"]
    baseline = next((a for a in controls if a!=k and runs[a][far]["trace"]!=runs[k][far]["trace"]),
                    next(a for a in controls if a!=k))
    add("所有策略中走得最远的一局",baseline,k,far,
        "先看两组分别止于哪一幕，再看一路打赢几场。这是单局最高纪录，不代表平均表现。")
    joint = [i for i,r in enumerate(runs["merged"]) if r["enter"] and i not in used and
             all(not runs[q][i]["enter"] for q in ("base","potion","card"))]
    if joint:
        i = max(joint,key=lambda j:(sum(runs[q][j]["boss"] for q in ("base","potion","card")),
                                    runs["merged"][j]["floor"],-j))
        add("两项合并才打过首领","potion","merged",i,
            "原模型和两项单独开启都未过幕。对照两边的卡牌奖励和首领入场状态。")
    lost = [j for j,(a,b) in enumerate(zip(runs["G-9901"],runs["B-9901"],strict=True))
            if j not in used and a["enter"] and not b["enter"]]
    if lost:
        add("首领专训丢掉的胜局","G-9901","B-9901",max(lost,key=lambda j:(runs["G-9901"][j]["floor"],-j)),
            "两边带着相同的牌和血量进入首领战。留意通用策略能取胜，换首领权重后却在这里出局。")
    choose("换了奖励牌，多走了几层","long-E","ready-deck",lambda x,y:not x["enter"] and y["enter"],
           "先看第一张拿法不同的奖励牌。换牌会影响后面遇到的局面，不能把胜负都归给这一张。")
    choose("同一首领开场，重练后获胜","ready-deck","deck-B",lambda x,y:x["boss"] and not x["enter"] and y["enter"],
           "构筑和首领开场相同。对照两套战斗权重如何分配手牌和用药时机。")
    choose("第二幕从未连胜到连胜","deck-B","deck-E",lambda x,y:x["fight2"] and not x["both2"] and y["both2"],
           "第一场开局必须相同。打完第一场后，血量、牌组和第二场开局都有可能改变。")
    choose("第二幕训练后失去连胜","deck-B","deck-E",lambda x,y:x["both2"] and not y["both2"],
           "对照另一种方向的变化。看看乙组是败在第二幕首战，还是赢了首战却没打赢第二战。")
    return cases


def outcome(r):
    status = ("整局获胜" if r["win"] else "进入第三幕" if r["act3"] else "第二幕开头连赢两战" if r["both2"]
              else "赢第二幕第一战" if r["first2"] else "进入第二幕" if r["enter"] else
              "见到首领，未过幕" if r["boss"] else "未到首领")
    return f"第 {r['floor']} 层，{r['battles']} 胜，{status}"


def markdown(items,runs):
    lines = ["# 几局值得对照的双静默猎手 A10 记录","",
             "先看最远的一局，再看同一改动带来的进步和退步。每组中的两支队伍都从同一个种子开始。"
             "这是按结果挑选的案例。判断实际效果请读[全样本配对报告](README.md)。","",
             "在下载的离线看板中打开“找一局看看”，点击同名按钮能切换到这对记录。"
             "要看每一步手牌和候选动作，按[准备流程](../ACTS.md#先跑两局自检)创建本机离线环境，"
             "将 `$Game` 指向自己的游戏目录后，在仓库根目录运行对应的 PowerShell 命令。","",
             "整批生成用 `.\\tools\\act_cases.ps1 -Game $Game -Fast`。如果本机已跑过所有正式评测，可加 "
             "`-FloorSummaries` 同时生成逐层记录。每轮只用一个离线宿主。",""]
    for j,t in enumerate(items,1):
        i,a,b = t["index"],t["a"],t["b"]
        lines += [f"## {j}. {t['title']}","",f"测试索引 {i}，种子 `{t['seed']}`。{t['note']}","",
                  f"- 甲组 `{a}` 走到{outcome(runs[a][i])}。",
                  f"- 乙组 `{b}` 走到{outcome(runs[b][i])}。","",
                  "```powershell",
                  ".\\tools\\quiet.ps1 acts Run -Options @{Phase='review';Game=$Game;Split='test';"
                  f"Index={i};Models=@('{a}','{b}');Fast=$true"+"}","```",""]
    lines += ["如需生成整本本机复盘，逐个运行上述命令后执行 `python -B -S tools/act_cases.py --local .local/acts-v2`。"
              "在该目录下打开 `stories/selected.html`。没有本机游戏时仍能在公开看板里比较两份成绩。","",
              "选取顺序为全局最高楼层、药水选牌合并才过幕、第一条训练流首领专训退步、换牌后过幕、"
              "新牌组首领战挽回败局、第二幕连胜增加与丢失。每个开局只选一次。按变好或变差一方的高楼层优先，"
              "合并案例优先选择其他三组都遇到首领的种子。缺少相应案例时跳过。",""]
    return "\n".join(lines).encode("utf-8")


def local_index(root,items,runs,pck):
    out = root/"stories"
    cards = []
    for j,t in enumerate(items,1):
        i,a,b = t["index"],t["a"],t["b"]
        name = f"choices-test-{i}-{a}-{b}.html"
        review = (out/name).read_text(encoding="utf-8")
        sides = []
        for side,k in zip(("甲","乙"),(a,b),strict=True):
            score = runs[k][i]
            require(t["seed"] in review and score["trace"] in review,"review trace mismatch")
            label = f"{side}组 · {k}"
            if pck:
                from act_story import find,render
                r = find(root,"test",k,len(runs[k]),i)
                require(r["trace"]==score["trace"],"local game does not match published trace")
                page = out/f"test-{k}-{t['seed']}.html"
                page.write_text(render(r,pck,k),encoding="utf-8",newline="\n")
                label = f'<a href="{escape(page.name)}">{escape(label)} · 逐层记录 ↗</a>'
            v = f"用药 {score['uses']} 次，选牌 {score['picks']} 次"
            sides.append(f"<div><b>{label}</b><p>{outcome(score)}</p><small>{v}</small></div>")
        cards.append(f'<article><header>0{j}　/　#{i}　·　{t["seed"]}</header><h2>{escape(t["title"])}</h2>'
                     f'<section>{"".join(sides)}</section><p>{escape(t["note"])}</p>'
                     f'<a class="go" href="{escape(name)}">对照每一步　→</a></article>')
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>双静默猎手 · 同种子复盘</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f5ef;color:#122e2a;font:16px/1.7 "Microsoft YaHei",sans-serif}
main{width:min(920px,94%);margin:32px auto 60px}article{padding:clamp(14px,3vw,28px);background:white;margin:20px 0;border-radius:14px;border:1px solid #dae4de}
header,small{color:#485f59;font-size:14px;overflow-wrap:anywhere}h1{font-size:clamp(25px,5vw,40px);line-height:1.3}
h2{margin:4px 0 16px;font-size:clamp(19px,3vw,24px)}p{margin:9px 0 14px}a{color:#216554}
section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
section div{padding:13px;background:#f4f6f1;border-radius:10px;overflow-wrap:anywhere}
section div+div{background:#e8f4f0}.go{display:inline-block;text-decoration:none;background:#10493d;color:white;font-weight:600;border-radius:9px;padding:8px 15px}
a:hover{text-decoration:underline}a:focus-visible{outline:3px solid #ba8c35}
@media(max-width:620px){section{grid-template-columns:1fr}}@media print{article{break-inside:avoid}}
</style><main><header>标准 A10　/　双静默猎手　/　留出评测</header><h1>同一个开局，两种走法</h1>
<p>每组是两套策略各控制一对猎手。点“对照每一步”，再点“首个分歧”，就能看到哪一席最先改变决定。分开后，相同步数未必对应相同局面。</p>
<p>这些例子特意挑了走得远和胜负翻转的对局。所有数值都来自各一次完整评测，复盘不会重复计分。</p>"""
    (out/"selected.html").write_text(html+"".join(cards)+"</main></html>",encoding="utf-8",newline="\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--local",type=Path)
    p.add_argument("--pck",type=Path,help="optionally include floor summaries from local completed tests")
    a = p.parse_args()
    require(not a.pck or a.local,"need local output for game data")
    scores,n,_ = read_scores(False)
    runs = {k:v["rows"] for k,v in scores.items()}
    cases = select(runs)
    for name,raw in (("CASES.md",markdown(cases,runs)),("cases.json",data_file(cases))):
        path = TARGET/name
        if a.write and not path.exists():
            path.write_bytes(raw)
        require(path.read_bytes()==raw,"different case choices")
    if a.local:
        local_index(a.local,cases,runs,a.pck)
    print("PASS",len(cases),"seed comparisons out of",n)


if __name__=="__main__":
    main()
