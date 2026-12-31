// Run against local output only. Requires node and playwright.
const {chromium}=require("playwright");
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL,fileURLToPath}=require("node:url");
(async()=>{
 const src=path.resolve(process.argv[2]),dest=process.argv[3]&&path.resolve(process.argv[3]);
 if(dest)fs.mkdirSync(dest,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:process.env.DUO_BROWSER||undefined,
   args:["--disable-background-networking","--disable-gpu","--mute-audio","--disable-sync","--renderer-process-limit=2"]});
 try{
  for(const width of [1240,375,320]){
   const p=await browser.newPage({offline:true,viewport:{width,height:980}}),errors=[];
   p.on("pageerror",e=>errors.push(e.message));
   p.on("request",r=>{if(!r.url().startsWith("file:"))errors.push("network");});
   await p.goto(pathToFileURL(src).href);
   if(dest)await p.screenshot({path:path.join(dest,width+".png")});
   const v=await p.evaluate(()=>{
    const choose=(id,key)=>{el(id).value=key;el(id).dispatchEvent(new Event("input"))};
    const test=(ok,s)=>{if(!ok)throw Error(s+" width "+innerWidth)};
    const size=()=>test(document.documentElement.scrollWidth<=innerWidth,"overflow");
    const n=()=>document.querySelectorAll("article:not([hidden])").length;
    size();
    test(n()>0&&n()===rows.length,"missing rows");
    test(rows.every((r,i)=>!i||Number(r.dataset.far)<=Number(rows[i-1].dataset.far)),"farthest first");
    for(const {value} of el("panel").options){
     choose("panel",value);
     for(const {value:k} of el("change").options){
      choose("change",k);
      const count=rows.filter(({dataset:d})=>(!value||value===d.panel)&&(!k||
        (k==="early"?Number(d.early)!==0:Number(d.enter)===({win:1,lost:-1,same:0})[k]))).length;
      test(n()===count,"bad filter");size();
     }
    }
    el("reset").click();
    choose("q","#"+rows[0].dataset.id);
    test(n()===rows.filter(r=>r.dataset.id===rows[0].dataset.id).length,"index search");
    choose("q",rows[0].querySelector("code").textContent.toLowerCase());test(n()>0,"seed search");
    choose("q","!none");test(n()===0,"empty");el("reset").click();test(n()===rows.length,"reset");
    return {n:n(),urls:[...document.links].map(a=>a.href),pairs:rows.map(r=>r.querySelector(".replay").href)};
   });
   assert.equal(v.n,v.pairs.length);
   for(const url of v.urls)assert.ok(fs.existsSync(fileURLToPath(url)),"missing page");
   const sample=width===1240?v.pairs:[v.pairs[0]];
   for(const link of sample){
    await p.goto(link);
    assert.ok(await p.evaluate(()=>location.hash==="#fork"&&j===Math.max(fork,0)&&
              !document.getElementById("pair").hidden&&document.documentElement.scrollWidth<=innerWidth));
   }
   assert.deepEqual(errors,[]);
   console.log("PASS",width,v.n,"cases",v.urls.length,"local links",sample.length,"jump targets");
   await p.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
