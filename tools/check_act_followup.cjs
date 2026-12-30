const { chromium }=require("playwright");
const fs=require("fs"),path=require("path"),assert=require("node:assert/strict"),{pathToFileURL}=require("url");
(async()=>{
 const src=path.resolve(process.argv[2]),dir=path.resolve(process.argv[3]);
 const browser=await chromium.launch({headless:true,executablePath:process.env.DUO_BROWSER,
    args:["--disable-background-networking","--disable-gpu","--mute-audio","--disable-sync","--renderer-process-limit=2"]});
 fs.mkdirSync(dir,{recursive:true});
 try{
  for(const width of [1240,375,320]){
   const p=await browser.newPage({viewport:{width,height:940},offline:true}),errors=[];
   p.on("pageerror",e=>errors.push(e.message));
   p.on("request",r=>{if(!r.url().startsWith("file:"))errors.push("network");});
   await p.goto(pathToFileURL(src).href);
   await p.screenshot({path:path.join(dir,width+".png")});
   const stats=await p.evaluate(()=>{
     const $=id=>document.getElementById(id),data=JSON.parse($("data").textContent);
     const test=(x,label)=>{if(!x)throw Error(label+" at "+innerWidth)};
     const size=()=>test(document.documentElement.scrollWidth<=innerWidth,"overflow");
     let n=0,k=0;
     const change=(id,value,name="change")=>{$(id).value=value;$(id).dispatchEvent(new Event(name))};
     for(const [i,g] of data.entries()){
       $("tabs").children[i].click();
       test($("pair").options.length===g.pairs.length,"switch panels");
       for(const [j,v] of g.pairs.entries()){
         change("pair",j);size();
         const side=g.groups[v.b].rows;
         const col=v.metric==="enter"?3:5;
         const wins=side.filter(r=>r[col]).length;
         test($("result").textContent.includes((wins*100/side.length).toFixed(2)+"%"),"outcome");
         const net=(v.wins-v.loss)/g.starts.length;
         test(Number($("change").textContent)===Number((net*100).toFixed(2)),"wrong difference");
         const counts=[g.starts.length,v.wins,v.loss,wins-v.wins,g.starts.length-v.loss-wins];
         for(const [l,num] of counts.entries()){
           $("filters").children[l].click();
           test(document.querySelectorAll(".case").length===Math.min(num,8),"case count");
           test($("next").disabled===(num<=8),"pagination");
           if(num>8){$("next").click();test(!$("prev").disabled,"previous");$("prev").click()}
           size();k++;
         }
         $("filters").children[0].click();
         for(const by of ["order","far","gain","drop","best"]){
           change("sort",by);size();
           if(by==="order")test(document.querySelector(".case b").textContent==="#0","first index")
         }
         change("find",g.starts[5].toLowerCase(),"input");test(document.querySelectorAll(".case").length===1,"seed");
         change("find","#3","input");test(document.querySelector(".case b").textContent==="#3","index");
         change("find","!empty","input");test(document.querySelectorAll(".case").length===0,"empty");
         change("find","","input");n++;
       }
     }
     document.getElementById("tabs").lastElementChild.click();document.getElementById("finder").scrollIntoView();
     return {cohorts:data.length,comparisons:n,filters:k};
   });
   await p.screenshot({path:path.join(dir,width+"-rows.png")});
   assert.deepEqual(errors,[]);
   console.log("PASS",width,stats);
   await p.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
