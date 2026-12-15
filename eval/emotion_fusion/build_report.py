"""Render <work>/analysis.json (+ <work>/narrative.json) into <work>/report.html.

One self-contained page: inline SVG charts drawn by a few lines of JS from the
embedded numbers (nothing is typed in by hand), light + dark, mobile-first.

usage: python -m eval.emotion_fusion.build_report <work_dir>
"""
import html
import json
import sys
from pathlib import Path

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Emotion fusion: overnight result</title>
<style>
:root{--bg:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--base:#8a8a8a;--ac:#257de0;--tx:#f47230;--fu:#00b894;--od:#6a4ce2;--heat:37,125,224}
@media(prefers-color-scheme:dark){:root{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;
--base:#8a8a8a;--ac:#338ced;--tx:#e76624;--fu:#00a888;--od:#9887ef;--heat:51,140,237}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,sans-serif}
main{max-width:760px;margin:0 auto;padding:16px}
h1{font-size:1.35rem;line-height:1.25;margin:.4em 0}h2{font-size:1.08rem;margin:1.6em 0 .4em}
p,li{margin:.45em 0}.sub{color:var(--ink2);font-size:.9rem}
.card{background:var(--card);border-radius:12px;padding:14px;margin:12px 0;overflow:hidden}
.headline{font-size:1.05rem}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px;margin-top:10px}
.tile{border:1px solid var(--grid);border-radius:10px;padding:8px 10px}.tile b{display:block;font-size:1.35rem}
.tile span{color:var(--ink2);font-size:.8rem}
select{font:inherit;padding:6px 8px;border-radius:8px;border:1px solid var(--axis);background:var(--card);color:var(--ink);max-width:100%}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px}.controls label{font-size:.8rem;color:var(--ink2);display:flex;flex-direction:column;gap:2px}
svg{display:block;width:100%;height:auto}svg text{fill:var(--ink);font-size:12px}svg .t2{fill:var(--ink2);font-size:11px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.8rem;color:var(--ink2);margin-top:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
details{background:var(--card);border-radius:12px;padding:10px 14px;margin:10px 0}summary{cursor:pointer;font-weight:600}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:.8rem;width:100%}th,td{text-align:left;padding:4px 6px;border-bottom:1px solid var(--grid);white-space:nowrap}
td.n{text-align:right;font-variant-numeric:tabular-nums}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--card);padding:5px 8px;border-radius:6px;font-size:.78rem;display:none;max-width:240px;z-index:9}
.cms{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}
</style></head><body><main>
<h1>__TITLE__</h1>
<p class="sub">Lane emotion-fusion, overnight 2026-12-15. All numbers come from files on this Mac; nothing here is invented.</p>
<div class="card headline">__HEADLINE__<div class="tiles" id="tiles"></div></div>

<h2>Who is right how often</h2>
<div class="card">
<div class="controls">
<label>Test set<select id="selSet"></select></label>
<label>Measure<select id="selMetric"><option value="accuracy">Accuracy</option><option value="macro_f1">Macro-F1 (all classes count equally)</option></select></label>
<label>Colour shows<select id="selColor"><option value="family">Kind of system</option><option value="vsbase">Better or worse than always-neutral</option></select></label>
</div>
<div id="bars"></div><div class="legend" id="barLegend"></div>
<p class="sub" id="barNote"></p></div>

<h2>What each system confuses (MELD test, TV dialogue)</h2>
<div class="card"><div class="cms" id="cms"></div>
<p class="sub">Rows: the human label. Columns: what the system said. Each row adds to 100%. A good system is dark on the diagonal.</p></div>

<h2>Does mixing in more voice help? (diagnostic)</h2>
<div class="card"><div id="sweep"></div>
<p class="sub">Accuracy on the MELD probe dialogues (kept apart from the test set, used for this picture only) as the mix moves from text only (left) to voice only (right). Nothing was chosen from this curve.</p></div>

<h2>Plain-language conclusions</h2>
<div class="card">__CONCLUSIONS__</div>

<h2>What labelled audio is on this Mac</h2>
<div class="card scroll">__INVENTORY__</div>

<details><summary>Full table (every system, every test set)</summary><div class="scroll" id="tbl"></div></details>
<details><summary>Tuning on DEV, calibration, method notes</summary><div id="dev"></div>__METHOD__</details>
<div id="tip"></div>
</main>
<script>
const A=__DATA__;const L=A.labels;
const SETS=[["meld_test","MELD test: natural TV dialogue (primary)"],["ravdess","RAVDESS: acted, other corpus"],["cremad_test","CREMA-D test: acted, same corpus as training"]].filter(s=>A[s[0]]);
const fam=n=>n.startsWith("S0")?"base":n.startsWith("S1")?"ac":n.startsWith("S2")?"tx":n.startsWith("S3")?"od":"fu";
const FAM={base:"Always neutral (baseline)",ac:"Voice model alone",tx:"Words alone (Claude Haiku)",fu:"Voice + words combined",od:"Production tone model (odyssey_dim)"};
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const pct=x=>(100*x).toFixed(1)+"%";
const tip=document.getElementById("tip");
function hov(el,t){el.addEventListener("mousemove",e=>{tip.style.display="block";tip.textContent=t;tip.style.left=Math.min(e.clientX+12,innerWidth-250)+"px";tip.style.top=(e.clientY+14)+"px"});
 el.addEventListener("mouseleave",()=>tip.style.display="none");el.addEventListener("click",e=>{tip.style.display="block";tip.textContent=t;tip.style.left="12px";tip.style.top=(e.clientY+14)+"px"})}
const S=(t,a,p)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e};
function rowsFor(set){const r=A[set].rows.slice();for(const k in A[set].subsets){r.push(A[set].subsets[k][0])}return r}
function bars(){const set=selSet.value,m=selMetric.value,cm=selColor.value,rows=rowsFor(set),ci=m=="accuracy"?"acc_ci":"f1_ci";
 const base=A[set].rows[0][m];const W=400,lh=46,left=8,top=18,pw=W-left-60,H=top+rows.length*lh+26;
 const box=document.getElementById("bars");box.innerHTML="";const g=S("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"Bar chart of "+m+" by system"},box);
 const x=v=>left+pw*v;
 for(let t=0;t<=1.0001;t+=0.25){S("line",{x1:x(t),x2:x(t),y1:top,y2:H-22,stroke:css("--grid")},g);const tx=S("text",{x:x(t),y:H-8,"text-anchor":t==0?"start":"middle",class:"t2"},g);tx.textContent=Math.round(t*100)+"%"}
 S("line",{x1:x(base),x2:x(base),y1:top-4,y2:H-22,stroke:css("--ink2"),"stroke-dasharray":"4 3"},g);
 const bl=S("text",{x:x(base)+4,y:top-6,class:"t2"},g);bl.textContent="always-neutral";
 rows.forEach((r,i)=>{const y=top+i*lh;const f=fam(r.system);
  let col=css("--"+f);if(cm=="vsbase"){col=f=="base"?css("--base"):(r[ci][0]>base?css("--fu"):r[ci][1]<base?css("--tx"):css("--base"))}
  const lab=S("text",{x:left,y:y+13},g);lab.textContent=r.system+(r.n!=A[set].n?`  (subset n=${r.n})`:"");
  const b=S("rect",{x:x(0),y:y+19,width:Math.max(1,pw*r[m]),height:14,rx:4,fill:col},g);
  S("line",{x1:x(r[ci][0]),x2:x(r[ci][1]),y1:y+26,y2:y+26,stroke:css("--ink"),"stroke-width":2},g);
  for(const e of r[ci])S("line",{x1:x(e),x2:x(e),y1:y+21,y2:y+31,stroke:css("--ink"),"stroke-width":2},g);
  const v=S("text",{x:Math.min(x(r[ci][1])+6,W-52),y:y+30},g);v.textContent=pct(r[m]);
  const hit=S("rect",{x:0,y:y,width:W,height:lh,fill:"transparent"},g);
  hov(hit,`${r.system}: ${pct(r[m])} (95% interval ${pct(r[ci][0])} to ${pct(r[ci][1])}), n=${r.n}`+(r.abstain_rate!=null?`; falls back to neutral on ${pct(r.abstain_rate)} of clips`:""));});
 const lg=document.getElementById("barLegend");lg.innerHTML="";
 const items=cm=="family"?Object.keys(FAM).filter(k=>rows.some(r=>fam(r.system)==k)).map(k=>[css("--"+k),FAM[k]]):[[css("--fu"),"Interval entirely above always-neutral"],[css("--tx"),"Interval entirely below"],[css("--base"),"Cannot tell apart from always-neutral"]];
 for(const [c,t] of items){const s=document.createElement("span");s.innerHTML=`<i style="background:${c}"></i>`+t;lg.appendChild(s)}
 document.getElementById("barNote").textContent=`n = ${A[set].n} clips. Whiskers: 95% bootstrap interval (2,000 resamples). Dashed line: always answering "neutral". `+(A.notes&&A.notes[set]||"");}
function cmChart(title,M){const d=document.createElement("div");const h=document.createElement("div");h.className="sub";h.textContent=title;d.appendChild(h);
 const c=30,l=34,W=l+6*c+4,H=l+6*c+4;const g=S("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"Confusion matrix "+title},d);
 const ab=L.map(s=>s.slice(0,3));
 ab.forEach((a,i)=>{const t=S("text",{x:l+i*c+c/2,y:l-8,"text-anchor":"middle",class:"t2"},g);t.textContent=a;const u=S("text",{x:l-5,y:l+i*c+c/2+4,"text-anchor":"end",class:"t2"},g);u.textContent=a});
 M.forEach((row,i)=>{const s=row.reduce((a,b)=>a+b,0);row.forEach((v,j)=>{const f=s?v/s:0;
  const r=S("rect",{x:l+j*c+1,y:l+i*c+1,width:c-2,height:c-2,rx:3,fill:`rgba(${css("--heat")},${(0.06+0.94*f).toFixed(3)})`},g);
  if(s){const t=S("text",{x:l+j*c+c/2,y:l+i*c+c/2+4,"text-anchor":"middle",style:`font-size:10px;fill:${f>0.55?"#fff":css("--ink")}`},g);t.textContent=Math.round(100*f)}
  hov(r,`Human said ${L[i]}, system said ${L[j]}: ${v} of ${s} clips (${pct(f)})`)})});
 return d}
function sweep(){let sw=A.meld_probe&&A.meld_probe.w_sweep_accuracy;const box=document.getElementById("sweep");if(!sw){box.textContent="No probe data.";return}
 const E=Object.entries(sw).map(([k,v])=>[Number(k),v]).sort((a,b)=>a[0]-b[0]);const ks=E.map(e=>e[0]);sw=Object.fromEntries(E);const W=400,H=230,l=40,r=14,t=16,b=40;const vals=E.map(e=>e[1]);
 const lo=Math.floor(Math.min(...vals)*20)/20,hi=Math.ceil(Math.max(...vals)*20)/20;
 const x=k=>l+(W-l-r)*k,y=v=>t+(H-t-b)*(1-(v-lo)/(hi-lo||1));const g=S("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"Accuracy by voice weight"},box);
 for(let v=lo;v<=hi+1e-9;v+=0.05){S("line",{x1:l,x2:W-r,y1:y(v),y2:y(v),stroke:css("--grid")},g);const tx=S("text",{x:l-6,y:y(v)+4,"text-anchor":"end",class:"t2"},g);tx.textContent=Math.round(v*100)+"%"}
 S("path",{d:ks.map((k,i)=>(i?"L":"M")+x(k)+" "+y(sw[k])).join(" "),fill:"none",stroke:css("--fu"),"stroke-width":2},g);
 ks.forEach(k=>{const c=S("circle",{cx:x(k),cy:y(sw[k]),r:5,fill:css("--fu"),stroke:css("--card"),"stroke-width":2},g);hov(c,`Voice weight ${k}: accuracy ${pct(sw[k])} (probe, n=${A.meld_probe.n})`);
  const tx=S("text",{x:x(k),y:H-22,"text-anchor":"middle",class:"t2"},g);tx.textContent=k});
 const a=S("text",{x:l,y:H-5,class:"t2"},g);a.textContent="0 = words only";const z=S("text",{x:W-r,y:H-5,"text-anchor":"end",class:"t2"},g);z.textContent="1 = voice only";}
function table(){let h="<table><tr><th>Test set</th><th>System</th><th>n</th><th>Accuracy</th><th>95% interval</th><th>Macro-F1</th><th>95% interval</th><th>Falls back to neutral</th></tr>";
 for(const [k,name] of SETS)for(const r of rowsFor(k).concat(...Object.values(A[k].subsets).map(s=>s.slice(1))))
  h+=`<tr><td>${name.split(":")[0]}</td><td>${r.system}</td><td class=n>${r.n}</td><td class=n>${pct(r.accuracy)}</td><td class=n>${pct(r.acc_ci[0])} to ${pct(r.acc_ci[1])}</td><td class=n>${r.macro_f1.toFixed(3)}</td><td class=n>${r.f1_ci[0].toFixed(3)} to ${r.f1_ci[1].toFixed(3)}</td><td class=n>${r.abstain_rate!=null?pct(r.abstain_rate):""}</td></tr>`;
 document.getElementById("tbl").innerHTML=h+"</table>";
 const d=A.dev;let s=`<p>DEV = ${d.set}, ${d.n} clips. Always-neutral ${pct(d.always_neutral)}; voice model (SMALL) ${pct(d.acoustic_small.accuracy)}; words alone ${pct(d.text_haiku55.accuracy)}.</p>`+
 `<p>Chosen on DEV: temperature T = ${d.T} (voice model's log-loss ${d.acoustic_small.nll_raw.toFixed(3)} to ${d.acoustic_small.nll_T.toFixed(3)}, calibration error ${d.acoustic_small.ece_raw.toFixed(3)} to ${d.acoustic_small.ece_T.toFixed(3)}); best voice weight = ${d.w_dev}; abstain bar = ${d.tau} (DEV accuracy ${pct(d.F4.accuracy)}, falls back to neutral on ${pct(d.F4.abstain_rate)}).</p><table><tr><th>Test set</th><th>Log-loss raw</th><th>after T</th><th>Calibration error raw</th><th>after T</th></tr>`;
 for(const [k,name] of SETS){const c=A[k].calibration;s+=`<tr><td>${name.split(":")[0]}</td><td class=n>${c.nll_raw.toFixed(3)}</td><td class=n>${c.nll_T.toFixed(3)}</td><td class=n>${c.ece_raw.toFixed(3)}</td><td class=n>${c.ece_T.toFixed(3)}</td></tr>`}
 s+="</table><p>Paired differences in accuracy (95% interval):</p><table><tr><th>Test set</th><th>Comparison</th><th>Difference</th><th>Interval</th></tr>";
 for(const [k,name] of SETS)for(const c in A[k].paired){const p=A[k].paired[c];s+=`<tr><td>${name.split(":")[0]}</td><td>${c}</td><td class=n>${(100*p.diff).toFixed(1)} pts</td><td class=n>${(100*p.ci[0]).toFixed(1)} to ${(100*p.ci[1]).toFixed(1)}</td></tr>`}
 document.getElementById("dev").innerHTML=s+"</table>";}
for(const [k,n] of SETS){const o=document.createElement("option");o.value=k;o.textContent=n;selSet.appendChild(o)}
[selSet,selMetric,selColor].forEach(e=>e.addEventListener("change",bars));bars();sweep();table();
if(A.meld_test){const R=Object.fromEntries(A.meld_test.rows.map(r=>[r.system,r]));const box=document.getElementById("cms");
 for(const [n,t] of [["S1 acoustic SMALL","Voice model alone"],["S2 text haiku-5-5","Words alone (Haiku 5.5)"],["F2 avg fusion w=0.5","Voice + words (equal mix)"]])if(R[n])box.appendChild(cmChart(`${t}: ${pct(R[n].accuracy)} right`,R[n].confusion));
 const T=document.getElementById("tiles");for(const [n,t] of [["S0 always-neutral","Always neutral"],["S1 acoustic SMALL","Voice model alone"],["S2 text haiku-5-5","Words alone"],["F2 avg fusion w=0.5","Voice + words"]]){const d=document.createElement("div");d.className="tile";d.innerHTML=`<b>${pct(R[n].accuracy)}</b><span>${t}<br>${pct(R[n].acc_ci[0])} to ${pct(R[n].acc_ci[1])}</span>`;T.appendChild(d)}}
matchMedia("(prefers-color-scheme:dark)").addEventListener("change",()=>{bars();document.getElementById("sweep").innerHTML="";sweep()});
</script></body></html>"""


def main():
    work = Path(sys.argv[1])
    data = json.loads((work / "analysis.json").read_text())
    nar = json.loads((work / "narrative.json").read_text())
    data["notes"] = nar.get("notes", {})
    inv = "<table><tr><th>Set</th><th>What</th><th>Transcript?</th><th>Emotion labels</th><th>Licence rule</th><th>Used here</th></tr>"
    for row in nar["inventory"]:
        inv += "<tr>" + "".join(f"<td style='white-space:normal'>{html.escape(str(c))}</td>" for c in row) + "</tr>"
    page = (PAGE.replace("__TITLE__", html.escape(nar["title"]))
            .replace("__HEADLINE__", nar["headline_html"])
            .replace("__CONCLUSIONS__", nar["conclusions_html"])
            .replace("__METHOD__", nar["method_html"])
            .replace("__INVENTORY__", inv + "</table>")
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    (work / "report.html").write_text(page)
    print("wrote", work / "report.html", len(page))


if __name__ == "__main__":
    main()
