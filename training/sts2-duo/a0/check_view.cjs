/* Validate the two standalone reports using a separate, muted headless browser. */
const { chromium }=require("playwright"),fs=require("fs"),path=require("path"),assert=require("assert/strict"),{pathToFileURL}=require("url");
const dir=path.resolve(process.argv[2]||path.join(__dirname,"results")),save=process.argv[3];
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.DUO_BROWSER||undefined,args:["--disable-background-networking","--mute-audio"]});
 try{
  let visited=0;
  for (const file of ["replay.html","index.html"]) {
   if (!fs.existsSync(path.join(dir,file))) continue;
   for(const width of [1280,384]){
    const page=await browser.newPage({viewport:{width,height:945},offline:true});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));page.on("request",r=>{if (!r.url().startsWith("file:"))errors.push(r.url())});
    page.setDefaultTimeout(6000);
    const check=async()=>{
      assert.deepEqual(errors,[]);
      assert.ok(!(await page.locator("main").innerText()).includes("undefined"),"unbound result");
      const bounds=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
      assert.ok(bounds[0]<=bounds[1]+1,"horizontal page overflow "+file+" "+bounds.join(" / "));
    };
    const shot=async label=>{if(save){fs.mkdirSync(save,{recursive:true});await page.screenshot({path:path.join(save,label+"-"+width+".png")})}};
    await page.goto(pathToFileURL(path.join(dir,file)).href,{waitUntil:"load",timeout:25000});
    await check();
    if(file==="replay.html"){
      const test=await page.evaluate(()=>{
        const problems=[];
        for(let n=0;n<runs.length;n++){
          fill(n);
          const run=runs[n];
          const sample=[0,run.steps.length-1,fork];
          const groups=new Set();
          for (let i=0;i<run.steps.length;i++){
            const s=run.steps[i],kind=s.kind;
            if (!groups.has(kind)){groups.add(kind);sample.push(i)}
            if(!s.options.length||s.selected<0||s.selected>=s.options.length||!s.options.every(o=>Number.isFinite(o.score))
              ||s.options[s.selected].score!==Math.max(...s.options.map(x=>x.score)))problems.push(n+"/"+i);
          }
          for(const i of sample.filter(x=>x>=0)){
            move(i);
            if(document.querySelectorAll("#opts tbody tr").length!==run.steps[i].options.length||
               document.querySelectorAll("#opts .primary").length!==1||$("opts").innerText.includes("undefined")||
               $("state").innerText.includes("undefined")||Number($("point").value)!==i+1)problems.push(n+"/"+i+"/data");
            if(document.documentElement.scrollWidth>innerWidth+1)problems.push(n+"/"+i+"/width");
          }
          if(!single&&twin<0)problems.push("unpaired "+n);
        }
        fill(0);
        return {problems,count:runs.length,steps:runs.reduce((a,r)=>a+r.steps.length,0)};
      });
      assert.deepEqual(test.problems,[]);
      await page.click("#next");assert.equal(await page.inputValue("#point"),"2");
      await page.click("#prev");assert.equal(await page.inputValue("#point"),"1");
      if(await page.isVisible("#switch")){
        if(!await page.locator("#diff").isDisabled())await page.click("#diff");const first=await page.inputValue("#point");
        await page.click("#switch");assert.equal(first,await page.inputValue("#point"));
        await page.click("#switch");
      }
      await page.selectOption("#case","0");
      await page.getByRole("button",{name:/第四战|精英战/}).first().evaluate(el=>{if(!el.disabled)el.click()});
      await page.evaluate(()=>window.scrollTo(0,0));await check();await shot("steps");
      await page.check("#raw");await check();
      await page.getByRole("button",{name:"末步"}).click();
      assert.equal(await page.locator("#next").isDisabled(),true);
      console.log("timeline",width,test);
    }else{
      await shot("entry");
      const test=await page.evaluate(()=>exercise());assert.deepEqual(test.errors,[]);
      await check();
      await page.selectOption("#panel","dev");
      if(await page.locator('#model option[value="off_shop"]').count())await page.selectOption("#model","off_shop");
      await page.selectOption("#metric","four");
      await check();await page.locator("#ablate").scrollIntoViewIfNeeded();await shot("ablate");
      if(await page.locator('#panel option[value="confirm"]').count())await page.selectOption("#panel","confirm");await check();
      console.log("dashboard",width,test);
    }
    await check();await page.close();visited++;
   }
  }
  assert.ok(visited);console.log("OK",visited,"offline views");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
