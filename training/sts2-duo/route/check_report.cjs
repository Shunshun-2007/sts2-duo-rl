/* Optional QA for the downloaded offline page. Invoke with node check_report.cjs <report-dir> [screenshots-dir]. */
const {chromium}=require("playwright");
const {pathToFileURL}=require("url"),fs=require("fs"),path=require("path"),assert=require("assert/strict");
const dir=path.resolve(process.argv[2]),save=process.argv[3];
(async()=>{
 const b=await chromium.launch({headless:true,executablePath:process.env.DUO_BROWSER||undefined,args:["--disable-background-networking","--mute-audio","--disable-gpu"]});
 try{
  for(const width of [1280,384,336]){
   const page=await b.newPage({viewport:{width,height:935},offline:true});
   const errors=[];
   page.on("pageerror",e=>errors.push(e.message));
   page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
   page.setDefaultTimeout(8000);
   await page.goto(pathToFileURL(path.join(dir,"index.html")).href);
   assert.deepEqual(errors,[]);
   const shot=async label=>{if(save){fs.mkdirSync(save,{recursive:true});await page.screenshot({path:path.join(save,"dash-"+label+"-"+width+".png")})}};
   await shot("top");
   if(save&&await page.locator("#stage-box").isVisible()){
    await page.locator("#stage-box").screenshot({path:path.join(save,"dash-stages-"+width+".png")});
   }
   if(save&&await page.locator('#fight-filter option[value="5"]').count()){
    await page.locator("#fight-filter").selectOption("5");
    await page.locator("section").filter({has:page.locator("#fight-filter")}).screenshot({path:path.join(save,"dash-health-"+width+".png")});
   }
   const result=await page.evaluate(()=>{
     const issues=[];
     const inspect=(name)=>{
       if(document.documentElement.scrollWidth>innerWidth+1)issues.push("overflow "+name);
       if(/NaN|undefined|Infinity|\bnull\b/.test(document.body.innerText))issues.push("undefined "+name);
       if(!el("curve").querySelectorAll("circle").length)issues.push("curve "+name);
       if(el("model").value!==current||el("scope").textContent!==current)issues.push("choice "+name);
       if(el("table").querySelectorAll("tbody>tr").length!==Object.keys(data.sets[group].models).length)issues.push("table "+name);
       if(el("kpi").children.length!==4)issues.push("tiles");
     };
     let cases=0;
     for(const k of order){
       Array.from(el("panels").children).find(x=>x.dataset.key===k).click();
       if(k!==group)issues.push("group "+k);
       for(const key of Object.keys(data.sets[k].models)){
         Array.from(el("table").querySelectorAll("button")).find(x=>x.dataset.key===key).click();
         const ref=data.sets[k].models[key];
         const path=data.sets[k].battles?.[key];
         if(path){
           const rows=[...el("stages").querySelectorAll("tbody tr")];
           if(rows.length!==path.stages.length||el("stage-model").textContent!==key||el("stage-box").hidden)issues.push("stage "+key);
           let deaths=path.outside;
           for(const [i,s] of path.stages.entries()){
             const cells=[...rows[i].querySelectorAll("td")].map(x=>x.textContent);
             if(+cells[1]!==s.lost+s.won||+cells[2]!==s.won||+cells[3]!==s.lost||cells[4]!==ratio(s.won,s.won+s.lost))issues.push("stage numbers "+key);
             deaths+=s.lost;
           }
           if(ref.n!==ref.clear+deaths||!el("guide").textContent)issues.push("stage totals "+key);
         }
         const menu=el("fight-filter");
         if(ref.play.by_health){
           const h=ref.play.by_health;
           if(menu.options.length!==Object.keys(h).length)issues.push("health count "+key);
           for(const n of Object.keys(h)){
             menu.value=n;menu.dispatchEvent(new Event("change"));
             const a=h[n].all, cells=el("fourth").querySelectorAll("tbody tr:first-child td");
             if(cells[1].textContent!==(a.n?a.wins+" / "+a.n:"—")||cells[2].textContent!==ratio(a.wins,a.n))issues.push("health band "+key);
           }
         }
         if(el("kpi").querySelector(".big").textContent!==ref.clear+" / "+ref.n)issues.push("wins "+key);
         if(!el("source").href.endsWith(k+"/"+key+".json"))issues.push("score link "+key);
         inspect(k+"/"+key);
         cases++;
       }
       for(const id of ["sort","metric"]){
         for(const opt of Array.from(el(id).options)){
           el(id).value=opt.value;
           el(id).dispatchEvent(new Event("change"));
           inspect(id+"/"+opt.value);
         }
       }
     }
     for(const name of Object.keys(data.training)){
       el("train").value=name;el("train").dispatchEvent(new Event("change"));
       inspect("training "+name);
       const t=data.training[name];
       if(el("curve").querySelectorAll("circle").length!==(1+t.epochs)*Object.keys(t.modes).length)issues.push("plot "+name);
     }
     el("metadata").parentElement.open=true;
     inspect("metadata");
     return {cases,issues};
   });
   assert.deepEqual(errors,[]);assert.deepEqual(result.issues,[]);
   await page.locator("#budget").scrollIntoViewIfNeeded();await shot("chart");
   console.log("PASS",width,result.cases,"evaluations, selectors, battle counts, curves, offline, layout");
   await page.close();
  }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
