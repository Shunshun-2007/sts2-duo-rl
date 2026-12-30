/* Optional, headless QA for the standalone paired-game explorer. */
const {chromium}=require("playwright");
const {pathToFileURL}=require("url");
const fs=require("fs"), path=require("path"), assert=require("node:assert/strict");
(async()=>{
  const file=path.resolve(process.argv[2]||"docs/results-acts/index.html"),dest=process.argv[3];
  const browser=await chromium.launch({headless:true,executablePath:process.env.DUO_BROWSER||undefined,
    args:["--disable-background-networking","--disable-gpu","--mute-audio","--disable-sync","--renderer-process-limit=2"]});
  try {
    for(const width of [1260,375,320]){
      const page=await browser.newPage({viewport:{width,height:915},offline:true});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push("non-local asset")});
      page.setDefaultTimeout(20000);
      await page.goto(pathToFileURL(file).href);
      assert.deepEqual(errors,[]);
      if(dest){
        fs.mkdirSync(dest,{recursive:true});
        await page.screenshot({path:path.join(dest,String(width)+".png")});
      }
      const ok=await page.evaluate(()=>{
        const check=(x,s)=>{if(!x)throw new Error(s)};
        const testWidth=()=>check(document.documentElement.scrollWidth<=window.innerWidth+1,"horizontal overflow");
        testWidth();
        check($("effects").children.length===3 && $("extra-effects").children.length===13 &&
              d.order.length===32,"panel sizes");
        $("expand").click();testWidth();check($("expand").parentElement.open,"expand");
        $("expand").click();check(!$("expand").parentElement.open,"collapse");
        check($("all").children.length===d.order.length,"table");
        const final=summary["deck-E"],top=$("endpoints").children;
        for(const [j,key] of ["enter","first2","both2"].entries()){
          const denominator=j===0?n:final.fight2;
          check(top[j].querySelector("b").innerText===(denominator?fmt(final[key]/denominator):"—")&&
                top[j].innerText.includes(final[key]+" / "+denominator+" 局"),"headline "+key);
        }
        check(d.cases.length>0 && $("caseList").children.length===d.cases.length,"selected pairs");
        for(const [i,t] of d.cases.entries()){
          const btn=$("caseList").children[i];btn.click();
          check(btn.getAttribute("aria-pressed")==="true" && $("left").value===t.a &&
            $("right").value===t.b && $("caseNote").textContent===t.note &&
            $("games").children.length===1 && $("games").textContent.includes(t.seed),"selected pair");
          testWidth();
        }
        $("clearCases").click();
        check($("games").children.length===Math.min(8,n) && $("caseNote").textContent==="","clear selected pair");
        let cases=0,bossChecks=0;
        for(const el of $("presets").children){
          el.click();check(el.getAttribute("aria-pressed")==="true","tab");
          const l=$("left").value,r=$("right").value;
          const a=rows[l],b=rows[r];
          const t=$("bossStats");
          check(t.rows.length===d.foes.length-1,"boss profiles");
          for(let id=1;id<d.foes.length;id++){
            const data=t.rows[id-1].cells;
            check(data[0].innerText===d.foes[id],"encounter label");
            for(const [j,group] of [a,b].entries()){
              const seen=group.filter(g=>g.foe===id);
              const label=seen.length?seen.filter(g=>g.boss_win).length+" / "+seen.length:"—";
              check(data[j+1].textContent===label,"boss results");
            }
            data[0].querySelector("button").click();
            const union=a.filter((x,i)=>x.foe===id||b[i].foe===id).length;
            check(+$("foe").value===id&&$("games").children.length===Math.min(8,union),"boss filter");
            const same=a.filter((x,i)=>x.foe===id&&x.opening===b[i].opening&&b[i].foe===id).length;
            $("same").click();
            check(+data[3].textContent===same&&$("games").children.length===Math.min(8,same)&&
                  $("games").querySelectorAll(".same").length===Math.min(8,same),"same opening filter");
            $("clearCases").click();
            check($("foe").value==="0"&&!$("same").checked,"reset encounter");
            bossChecks++;
          }
          for(const [i,[k]] of stages.entries()){
            const spans=$("bars").children[i].querySelectorAll(".num");
            for(const [j,data] of [a,b].entries()){
              const expected=data.filter(row=>row[k]).length;
              check(parseInt(spans[j].textContent,10)===expected,"count "+k);
            }
          }
          const filters={
            all:()=>true,added:(x,y)=>y.enter&&!x.enter,lost:(x,y)=>x.enter&&!y.enter,
            both:(x,y)=>x.enter&&y.enter,boss:(x,y)=>x.boss||y.boss,early:(x,y)=>x.first2||y.first2,pair:(x,y)=>x.both2||y.both2
          };
          for(const [k,test] of Object.entries(filters)){
            $("filter").value=k;$("filter").oninput();
            const expected=a.filter((x,i)=>test(x,b[i])).length;
            check($("games").children.length===Math.min(expected,8),"filter "+k);
            cases++;
          }
          $("filter").value="all";$("filter").oninput();testWidth();
        }
        for(const b of $("all").querySelectorAll("button")){
          b.click();
          check($("right").value===b.dataset.code,"policy");
          testWidth();
        }
        $("sort").value="index";$("sort").oninput();
        if(n>8){$("more").click();check($("games").children.length===Math.min(16,n),"more")}
        for(const input of [d.seeds[0].toLowerCase(),"#0"]){
          $("lookup").value=input;$("lookup").oninput();
          check($("games").children.length===1&&$("games").textContent.includes(d.seeds[0]),"seed search");
        }
        $("lookup").value="!";$("lookup").oninput();
        check(!$("games").children.length && $("more").hidden,"no such seed");
        check(!/undefined|NaN|Infinity/.test(document.body.innerText),"nonfinite result");
        return {cases,n,bossChecks};
      });
      assert.deepEqual(errors,[]);
      console.log("PASS",width,ok);
      await page.close();
    }
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
