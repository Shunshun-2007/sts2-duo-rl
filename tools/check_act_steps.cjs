// Run only against generated, local review pages. Requires node and playwright.
const {chromium}=require("playwright");
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
(async()=>{
 const source=path.resolve(process.argv[2]);
 const custom=fs.statSync(source).isFile();
 const base=custom?path.dirname(source):source;
 if(custom)assert.equal(path.basename(source),"timeline.html");
 const dest=process.argv[3]&&path.resolve(process.argv[3]);
 if(dest)fs.mkdirSync(dest,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:process.env.DUO_BROWSER||undefined,
   args:["--disable-background-networking","--disable-gpu","--mute-audio","--disable-sync","--renderer-process-limit=2"]});
 try{
  for(const width of [1240,375,320]){
   const page=await browser.newPage({offline:true,viewport:{width,height:960}}),errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push("network")});
   async function go(name){
    const p=path.resolve(base,name);
    assert.equal(path.dirname(p),base);
    assert.ok(fs.existsSync(p),p);
    await page.goto(pathToFileURL(p).href+(custom?"#fork":""));
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"overflow "+name);
   }
   if(!custom)await go("step-list.html");
   const links=custom?["timeline.html"]:await page.evaluate(()=>Array.from(document.querySelectorAll('a[href^="steps-"]'),e=>e.getAttribute("href")));
   assert.ok(links.length>0&&links.length===new Set(links).size);
   let n=0,changed=0,fit=0,special=0;
   for(const name of links){
    await go(name);
    const answer=await page.evaluate(custom=>{
     const test=(ok,s)=>{if(!ok)throw Error(s+" in "+location.pathname+" width "+innerWidth)};
     test((custom&&runs.length===1)||(runs.length===2&&runs[0].game.seed===runs[1].game.seed),"unpaired records");
     if(custom){
      test(runs.every(r=>r.split==="diagnostic")&&document.body.innerText.includes("不计入正式成绩"),"scope");
      test(!document.querySelector("a[href]")&&!/开发集|独立留出/.test(document.body.innerText),"unexpected link or label");
      test($("diff").hidden===single&&$("switch").hidden===single,"comparison controls");
     }
     let n=0,fit=0,special=0;
     const size=()=>test(document.documentElement.scrollWidth<=innerWidth,"overflow");
     const expected=single?-1:runs[0].steps.findIndex((s,i)=>{
      const b=runs[1].steps[i];
      return !b||s.seat!==b.seat||s.options[s.selected].native!==b.options[b.selected].native;
     });
     test($("pair").hidden===single&&fork===expected,"fork");
     if(custom)test(j===Math.max(0,expected),"deep link");
     if(expected>=0){
      $("diff").click();test(j===expected,"first action");
      $("switch").click();test(j===expected&&index===1,"switch at divergence");
     }
     for(const [side,r] of runs.entries()){
      fill(side);
      for(const el of $("jump").children){if(!el.disabled){el.click();size()}}
      for(const [i,s] of r.steps.entries()){
       n++;
       if(s.menu_fit||s.special||i===expected||i===r.steps.length-1||i===0){
        move(i);
        test($("opts").querySelectorAll("tbody tr").length===s.options.length,"candidate count");
        test($("opts").querySelectorAll("tr.primary").length===1,"selected candidate");
        test(!$("opts").textContent.includes("1000000000"),"sentinel score");
        if(s.menu_fit){
         fit++;
         test($("opts").textContent.includes("估计变化")&&$("caption").textContent.includes("原首选"),"menu");
        }
        if(s.special){special++;test($("head").textContent.includes(s.special),"specialist")}
        size();
       }
      }
      $("prev").click();test(j===r.steps.length-2,"step back");
      $("next").click();test(j===r.steps.length-1,"step ahead");
     }
     fill(0,Math.max(0,expected));
     if(!custom)test(document.querySelector("a[href='step-list.html']"),"no return");
     return [n,Number(expected>=0),fit,special];
    },custom);
    n+=answer[0];changed+=answer[1];fit+=answer[2];special+=answer[3];
    if(name===links[0]&&dest)await page.screenshot({path:path.join(dest,"step-"+width+".png")});
   }
   assert.deepEqual(errors,[]);
   console.log("PASS",width,custom?"custom":"pairs",links.length,"steps",n,"forks",changed,"menus",fit,"specialists",special);
   await page.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
