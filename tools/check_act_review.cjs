/* Optional offline rendering test of a decision review, including paired divergence navigation. */
const {chromium}=require("playwright");
const {pathToFileURL}=require("url");
const fs=require("fs"),path=require("path"),assert=require("node:assert/strict");
(async()=>{
  const file=path.resolve(process.argv[2]),dest=process.argv[3];
  const browser=await chromium.launch({headless:true,executablePath:process.env.DUO_BROWSER||undefined,
    args:["--disable-background-networking","--disable-gpu","--mute-audio","--disable-sync","--renderer-process-limit=2"]});
  try{
    for(const width of [1280,375,320]){
      const page=await browser.newPage({viewport:{width,height:930},offline:true});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push("network asset")});
      await page.goto(pathToFileURL(file).href);
      const result=await page.evaluate(()=>{
        const test=(v,s)=>{if(!v)throw Error(s)};
        const fit=()=>test(document.documentElement.scrollWidth<=window.innerWidth+1,"page too wide");
        test(!$("home")&&runs.length===$("case").length,"policy list");
        test(document.title.includes("A10")&&!document.body.innerText.includes("自选种子"),"wrong provenance");
        let switches=0,cases=0;
        for(let r=0;r<runs.length;r++){
          fill(r);
          test(index===r&&j===0&&!$("case").options[r].text.startsWith("undefined"),"initial state");
          fit();
          if(!single){
            test(twin>=0&&!$("pair").hidden,"missing pair summary");
            if(fork>=0){
              $("diff").click();
              test(j===fork&&$("pair").textContent.includes(String(j+1)),"first difference");
              const action=runs[index].steps[j];
              $("switch").click();
              const other=runs[index].steps[j];
              test(index!==r&&j===fork&&action.options[action.selected].native!==other.options[other.selected].native,
                    "pair switched to wrong step");
              switches++;
              fill(r);
            }
          }
          for(const el of $("jump").children){
            if(el.disabled)continue;
            el.click();
            const data=runs[index].steps[j];
            test($("opts").querySelectorAll("tbody tr").length===data.options.length,"actions");
            test($("opts").querySelectorAll("tbody tr.primary").length===1,"chosen");
            test($("point").value===String(j+1),"display index");
            fit();
            cases++;
          }
          $("raw").click();fit();$("raw").click();
          $("prev").click();$("next").click();
          test($("next").disabled,"last decision");
        }
        fill(0);
        if(fork>=0)move(fork);
        return {runs:runs.length,cases,switches};
      });
      assert.deepEqual(errors,[]);
      if(dest){
        fs.mkdirSync(dest,{recursive:true});
        await page.screenshot({path:path.join(dest,String(width)+".png")});
      }
      console.log("PASS",width,result);
      await page.close();
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
