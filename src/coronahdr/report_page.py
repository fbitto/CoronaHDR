"""Self-contained report. No external dependencies or network requests."""


def render(data):
    import json
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',',':')).replace('<', '\\u003c')
    return PAGE.replace('/*DATA*/',payload)


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>CoronaHDR · Alignment</title>
<style>
*{box-sizing:border-box}body{background:#101418;color:#eaf1f6;font:15px/1.55 system-ui;margin:auto;max-width:1280px;padding:3vw}
h1,h2,p{margin:8px 0}h1{font-size:clamp(26px,4vw,48px);letter-spacing:-.04em}h2{font-size:20px}
header,section,details{margin:16px 0;padding:20px;background:#1a2026;border:1px solid #303b44;border-radius:16px}
header{background:radial-gradient(circle at 88% 50%,#11161b 0 50px,#ffda91 51px,#cb802d55 53px,transparent 130px),#19232c}
header>*{max-width:75%}small,b,summary{color:#ffbd66}small{letter-spacing:.14em}p,pre{color:#b4c5d1}pre{white-space:pre-wrap;overflow-wrap:anywhere}
button,select{background:#273440;color:#fff;border:1px solid #485b69;padding:8px;border-radius:8px;max-width:100%}
button,select,tr,summary{cursor:pointer}button:hover,tr:hover,.active{background:#304657}input{accent-color:#ffc069;flex:1}
.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.split{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.replay-split{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center}.replay-split.with-frequency{grid-template-columns:5fr 6fr 5fr}.frequency-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;text-align:center;font-size:12px}.frequency-grid img{display:block;width:100%;height:auto;aspect-ratio:1;object-fit:contain;background:#10171e;border-radius:4px}.frequency-grid canvas{border-radius:4px}.frequency-note{text-align:center;font-size:12px;margin:6px 0}.frequency-legend{display:inline-block;width:90px;height:7px;background:linear-gradient(to right,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4)}
canvas{width:100%;display:block;background:#10171e;border-radius:10px;touch-action:none}#surface{cursor:grab}#plot{cursor:crosshair}
.scroll{overflow:auto;max-height:430px}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #31404b}th{position:sticky;top:0;background:#202a33;color:#8fe0ef}
#cards{display:flex;overflow:auto;gap:12px}article{min-width:215px;background:#121921;padding:12px;border-radius:10px}img{width:190px;height:128px;object-fit:contain}
@media(max-width:720px){.split,.replay-split,.replay-split.with-frequency{display:block}canvas{margin:8px 0}header{background:#19232c}header>*{max-width:100%}}
</style>
<header><small>CORONAHDR　 /　 ALIGNMENT REPORT</small><h1 id="title"></h1><div id="overview"></div><p id="counts"></p><select aria-label="Master" id="mode"></select></header>
<section><h2>Reference candidates</h2><p>Relative scores within this stack. Higher is better. The automatic choice uses median exposure.</p><div id="cards"></div></section>
<section><div class="row"><h2>FFT explorer</h2><select id="pairs" aria-label="Registration pair"></select></div>
<p id="shift"></p><div id="replay"><div id="replay-views" class="replay-split"><canvas id="surface" width="640" height="414"></canvas>
<div id="frequency" hidden><div class="frequency-grid"><div><label id="moving-spectrum-caption">Moving spectrum</label><img id="moving-spectrum" alt="Moving FFT magnitude"></div><div><label id="parent-spectrum-caption">Parent spectrum</label><img id="parent-spectrum" alt="Parent FFT magnitude"></div><div>Cross-spectrum phase · center<img id="phase-spectrum" alt="Cross-spectrum phase diagnostic"></div><div>Masked correlation · lag<canvas id="lag-map" width="270" height="258"></canvas></div></div><p class="frequency-note">Low <span class="frequency-legend"></span> High · shared log magnitude</p><p class="frequency-note"><b id="fft-calculation"></b><br>Phase wrapped −π to +π · phase shown for inspection</p></div>
<canvas id="overlay" width="640" height="414"></canvas></div>
<p>Drag the surface to rotate · Scroll to zoom · Orange moves toward cyan. This replay shows the pair shift before rotational refinement.</p>
<div class="row"><button id="play">Play</button><input id="seek" aria-label="Shift applied" type="range" min="0" max="1000" value="1000"><output id="pct">100%</output><button id="reset">Reset view</button></div></div></section>
<section><div class="row"><h2>Frame history</h2><select id="metric" aria-label="Chart measurement"></select><select id="filter" aria-label="Filter frames"></select></div>
<p>Click a point or row to inspect a frame. Original zero-based indices. +X right, +Y down, positive angles clockwise. Shifts at the source center before cropping.</p>
<canvas id="plot" width="1100" height="215"></canvas><h2 id="focus"></h2><p id="comparison"></p>
<p id="decision"></p>
<div id="poses" hidden><div class="split"><div><b>Initial translation</b><canvas id="before" width="720" height="480"></canvas></div>
<div><b>Final alignment</b><canvas id="after" width="720" height="480"></canvas></div></div>
<p>Orange is the selected frame. Cyan is the fixed reference. Both views use masked thumbnails at the same scale. Small corrections may be invisible here.</p></div>
<div id="stages"></div><details><summary>Measurements, verification and matrix</summary><pre id="audit"></pre></details>
<div class="scroll"><table><thead><tr><th>Frame</th><th>Source</th><th>Seconds</th><th>Selection</th><th>Alignment</th><th>X px</th><th>Y px</th><th>Degrees</th><th>Match</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<details><summary>Coverage and processing warnings</summary><pre id="warnings"></pre></details>
<script>
'use strict';
const data=/*DATA*/, $=id=>document.getElementById(id), text=(id,s)=>$(id).textContent=s,
 fmt=(v,n=2)=>Number.isFinite(v)?v.toFixed(n):'—', pairxy=v=>fmt(v[1])+', '+fmt(v[0]),
 options=(id,items)=>$(id).replaceChildren(...items.map(([v,label])=>new Option(label,v)));
let rows=[],visible=[],current,selected,angle=-.65,zoom=1,images=[],timer,points=[];
text('title',data.name);
options('mode',Object.keys(data.outputs).map(m=>[m,m+' master']));
options('metric',[['x_px','X · pixels'],['y_px','Y · pixels'],['angle_deg','Rotation · degrees'],['correlation','Correlation'],['matched_error','Matched error'],['verification_error_px','Verification · pixels'],['relative_residual','Relative residual']]);
options('filter',['all','accepted','recovered','overridden','rotated','translation','translation_fallback','excluded','rejected'].map(x=>[x,x.replaceAll('_',' ')]));
options('pairs',data.pairs.map((p,i)=>[i,p.path.join(' → ')]));
function cards(){
 $('cards').replaceChildren();
 if(!data.ranking.length)text('cards','Ranking unavailable for this job.');
 data.ranking.forEach((r,i)=>{
 let el=document.createElement('article'),img=new Image(),label=document.createElement('b'),note=document.createElement('p');
 img.src='data:image/png;base64,'+r.thumbnail;img.alt=r.name;
 label.textContent='#'+(i+1)+' · '+r.score+(r.index===rows[0].reference?' · Selected':'')+(r.automatic?' · Auto':'')+(!r.eligible?' · Insufficient data':'');
 note.textContent=(Number.isFinite(r.inner_fraction)?'Inner usable '+Math.round(r.inner_fraction*100)+'% · ':'')+Object.entries(r.quality).map(([k,v])=>k+' '+Math.round(v)).join(' · ');
 if(Number.isFinite(r.bracket_support))note.textContent+=' · Bracket agreement '+r.bracket_support;
 el.append(label,img,document.createElement('br'),r.name,note);$('cards').append(el);
 })}
function surface(){
 const c=$('surface').getContext('2d'),g=current.scores,n=g.length,m=(n-1)/2,a=Math.cos(angle),b=Math.sin(angle);
 c.clearRect(0,0,640,414);
 function pos(x,y,z){x=x/m-1;y=y/m-1;return [320+zoom*184*(a*x-b*y),232+zoom*(85*(b*x+a*y)-143*z)]}
 let faces=[];
 for(let j=0;j<n-1;j++)for(let i=0;i<n-1;i++){
 let corners=[[i,j],[i+1,j],[i+1,j+1],[i,j+1]],h=corners.reduce((s,[x,y])=>s+g[y][x],0)/4;
 faces.push({depth:b*i+a*j,h,p:corners.map(([x,y])=>pos(x,y,g[y][x]))})}
 for(let f of faces.sort((u,v)=>u.depth-v.depth)){
 c.beginPath();f.p.forEach(p=>c.lineTo(...p));c.closePath();c.fillStyle='hsl('+(205-166*f.h)+' 76% '+(34+22*f.h)+'%)';c.fill();c.strokeStyle='#0a162855';c.stroke()}
 c.fillStyle='white';c.font='17px system-ui';c.beginPath();c.arc(...pos(m,m,g[m][m]),5,0,7);c.fill();
 c.fillText('FFT peak   '+fmt(g[m][m],5),18,27);c.fillText('+X',...pos(n-1,m,0));c.fillText('+Y',...pos(m,n-1,0))
}
let drag;
$('surface').onpointerdown=e=>{drag=e.clientX;$('surface').setPointerCapture(e.pointerId)};
$('surface').onpointermove=e=>{if(drag!=null){angle+=(e.clientX-drag)/100;drag=e.clientX;surface()}};
$('surface').onlostpointercapture=()=>drag=null;
$('surface').onwheel=e=>{e.preventDefault();zoom=Math.min(3,Math.max(.5,zoom*Math.exp(-e.deltaY*.001)));surface()};
$('reset').onclick=()=>{angle=-.65;zoom=1;surface()};
function overlay(){
 let t=+$('seek').value/1000;text('pct',Math.round(100*t)+'%');
 if(!current||images.length!==2)return;
 let c=$('overlay').getContext('2d'),[h,w]=current.shape,k=Math.min(640/w,414/h);
 c.clearRect(0,0,640,414);c.save();c.translate((640-w*k)/2,(414-h*k)/2);c.scale(k,k);c.beginPath();c.rect(0,0,w,h);c.clip();
 c.globalCompositeOperation='lighter';c.drawImage(images[1],0,0);
 c.drawImage(images[0],current.refined[1]*t/current.step,current.refined[0]*t/current.step);c.restore()
}
function pause(){clearInterval(timer);timer=null;text('play','Play')}
$('play').onclick=()=>{if(timer)return pause();text('play','Pause');if(+$('seek').value>=1000)$('seek').value=0;
timer=setInterval(()=>{$('seek').value=+$('seek').value+8;overlay();if(+$('seek').value>=1000)pause()},20)};
$('seek').oninput=()=>{pause();overlay()};
async function showFrequency(p){
 const f=p?.frequency;
 $('frequency').hidden=!f;$('replay-views').classList.toggle('with-frequency',!!f);
 if(!f)return;
 text('moving-spectrum-caption','Moving spectrum · '+p.path[0]);text('parent-spectrum-caption','Parent spectrum · '+p.path[1]);
 ['moving-spectrum','parent-spectrum','phase-spectrum'].forEach((id,i)=>{$(id).src='data:image/png;base64,'+f.images[i]});
 text('fft-calculation','Peak ('+fmt(p.coarse[1]/p.factor,0)+', '+fmt(p.coarse[0]/p.factor,0)+') bins × '+p.factor+' px → ΔX '+fmt(p.coarse[1],0)+' px · ΔY '+fmt(p.coarse[0],0)+' px');
 const c=$('lag-map').getContext('2d');c.clearRect(0,0,270,258);
 const img=new Image();img.src='data:image/png;base64,'+f.images[3];await img.decode();if(current!==p)return;
 const [y0,y1,x0,x1]=f.bounds_yx.map(v=>v*p.factor), left=46,top=10,size=205;
 const point=(y,x)=>[left+(x-x0)*size/(x1-x0),top+(y-y0)*size/(y1-y0)];
 c.drawImage(img,left,top,size,size);c.strokeStyle='#b7c1cc';c.lineWidth=1;c.strokeRect(left,top,size,size);
 c.fillStyle='#b7c1cc';c.font='11px system-ui';c.textAlign='right';c.fillText(y0,42,18);c.fillText(y1,42,215);
 c.textAlign='left';c.fillText(x0,left-10,230);c.textAlign='right';c.fillText(x1,left+size+5,230);
 c.textAlign='center';c.fillText('ΔX (native px)',148,250);c.save();c.translate(14,115);c.rotate(-Math.PI/2);c.fillText('ΔY (native px)',0,0);c.restore();
 const a=point(0,0),b=point(...p.coarse),angle=Math.atan2(b[1]-a[1],b[0]-a[0]);
 const circle=(q,color,r)=>{c.strokeStyle=color;c.lineWidth=2;c.beginPath();c.arc(...q,r,0,2*Math.PI);c.stroke()};
 c.strokeStyle='#ffbc5d';c.lineWidth=2;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
 if(Math.hypot(b[0]-a[0],b[1]-a[1])>1){c.fillStyle='#ffbc5d';c.beginPath();c.moveTo(...b);c.lineTo(b[0]-9*Math.cos(angle-.48),b[1]-9*Math.sin(angle-.48));c.lineTo(b[0]-9*Math.cos(angle+.48),b[1]-9*Math.sin(angle+.48));c.closePath();c.fill()}
 circle(b,'#fff',5);circle(a,'#6be0e6',4);c.fillStyle='#ecfaff';c.textAlign='left';
 if(a[0]===b[0]&&a[1]===b[1])c.fillText('0,0 · Peak',a[0]+8,a[1]-5);else{c.fillText('0,0',a[0]+8,a[1]-5);c.fillText('Peak',b[0]+8,b[1]-8)}
}
async function replay(p){
 pause();current=p;images=[];$('replay').hidden=!p;$('pairs').selectedIndex=data.pairs.indexOf(p);
 showFrequency(p).catch(()=>{if(current===p){$('frequency').hidden=true;$('replay-views').classList.remove('with-frequency')}});
 if(!p){text('shift','No FFT pair recorded for this frame.');return}
 surface();text('shift','X, Y in pixels   ·   Coarse '+pairxy(p.coarse)+'   ·   Refined '+pairxy(p.refined)+'   ·   Total '+pairxy(p.total));
 $('overlay').getContext('2d').clearRect(0,0,640,414);
 let loaded=await Promise.all(p.images.map(async(src,i)=>{
 let img=new Image();img.src='data:image/png;base64,'+src;await img.decode();
 let canvas=document.createElement('canvas');canvas.width=img.width;canvas.height=img.height;
 let c=canvas.getContext('2d');c.drawImage(img,0,0);let v=c.getImageData(0,0,img.width,img.height);
 for(let j=0;j<v.data.length;j+=4){v.data[j+1]*=i ? .84 : .16;v.data[j+(i?0:2)]=0}
 c.putImageData(v,0,0);return canvas}));
 if(p===current){images=loaded;overlay()}
}
function graph(){
 const k=$('metric').value,c=$('plot').getContext('2d'),values=visible.map(r=>r[k]).filter(Number.isFinite);
 c.clearRect(0,0,1100,215);points=[];c.fillStyle='#a5bccc';c.font='16px system-ui';
 if(!values.length){c.fillText('No measurements available',24,90);return}
 let lo=Math.min(...values),hi=Math.max(...values);
 for(let i=0;i<4;i++){let y=25+i*51;c.fillText(fmt(hi-(hi-lo)*i/3,3),8,y+5);c.fillRect(100,y,970,.5)}
 visible.forEach(r=>{if(!Number.isFinite(r[k]))return;
 let x=110+950*r.index/Math.max(1,rows.length-1),y=25+153*(hi-r[k])/(hi-lo||1);
 points.push({x,y,r});c.fillStyle=r===selected?'#ffbf68':'#70d9ee';c.beginPath();c.arc(x,y,r===selected?7:4,0,7);c.fill();
 if(r===selected||r.index%Math.ceil(rows.length/12)===0)c.fillText(r.index,x-5,204)})
}
$('plot').onclick=e=>{let b=$('plot').getBoundingClientRect(),x=e.offsetX*1100/b.width,y=e.offsetY*215/b.height;
 let dist=p=>Math.hypot(x-p.x,y-p.y);let p=points.sort((a,b)=>dist(a)-dist(b))[0];if(p){select(p.r);$('rows').querySelector('.active')?.scrollIntoView({block:'nearest'})}};
async function comparePoses(r){
 $('poses').hidden=true;
 if(!r?.matrix_yx||r.index===r.reference||!Number.isFinite(r.initial_x_px)||!Number.isFinite(r.initial_y_px))return;
 const src=data.ranking.find(t=>t.index===r.index),ref=data.ranking.find(t=>t.index===r.reference);
 if(!src?.step_px||!ref?.step_px)return;
 const [moving,fixed]=await Promise.all([src,ref].map(async (item,i)=>{
  const img=new Image();img.src='data:image/png;base64,'+item.thumbnail;await img.decode();
  const layer=document.createElement('canvas');layer.width=img.width;layer.height=img.height;
  const c=layer.getContext('2d');c.drawImage(img,0,0);
  const pixels=c.getImageData(0,0,img.width,img.height);
  for(let j=0;j<pixels.data.length;j+=4){pixels.data[j+(i?0:2)]=0;pixels.data[j+1]*=i ? .68 : .32}
  c.putImageData(pixels,0,0);return layer
 }));
 if(selected!==r)return;
 for(const [id,m] of [['before',[[1,0,r.initial_y_px],[0,1,r.initial_x_px]]],['after',r.matrix_yx]]){
  const c=$(id).getContext('2d'),k=Math.min(720/fixed.width,480/fixed.height);
  c.clearRect(0,0,720,480);c.save();c.translate((720-k*fixed.width)/2,(480-k*fixed.height)/2);
  c.scale(k,k);c.drawImage(fixed,0,0);c.globalCompositeOperation='lighter';
  c.translate(.5,.5);c.scale(1/ref.step_px,1/ref.step_px);c.translate(-ref.origin_xy[0],-ref.origin_xy[1]);
  c.transform(m[1][1],m[0][1],m[1][0],m[0][0],m[1][2],m[0][2]);
  c.translate(...src.origin_xy);c.scale(src.step_px,src.step_px);c.drawImage(moving,-.5,-.5);c.restore()
 }
 $('poses').hidden=false
}
function select(r,p){
 selected=r;graph();replay(p||data.pairs.find(q=>q.path[0]===r?.index));
 comparePoses(r);
 text('decision',r?.rotation==='translation_fallback'?
  'Translation retained. This frame contributes to the master at its original shift with no rotation. '+
  (r.rollback?'The rotation would have left pixels near the limb without a contribution.':
   /support/i.test(r.reason)?'Too little usable corona was visible in both images to verify rotation.':
   /verification/i.test(r.reason)?'The independent fit did not confirm the proposed rotation.':
   'The proposed rotation did not show a reliable improvement.'):
  r?.applied_pass?'Applied pass '+r.applied_pass+'.':'');
 text('focus',r?'Frame '+r.index+' · '+r.filename:'No matching frames');
 text('comparison',r?'Initial X/Y '+fmt(r.initial_x_px)+' / '+fmt(r.initial_y_px)+' → Final '+fmt(r.x_px)+' / '+fmt(r.y_px)+' px · '+fmt(r.angle_deg,4)+'° · '+(r.reason||r.status):'');
 $('stages').replaceChildren();
 for(const pass of r?.passes||[]){
  const entry=document.createElement('p'),label=document.createElement('b');
  label.textContent=['','1 · FFT','2 · ECC','3 · Stack'][pass.stage]+'   '+fmt(pass.clockwise_deg,4)+'°';
  entry.append(label,'   ·   Correlation '+fmt(pass.before,5)+' → '+fmt(pass.after,5)+'   ·   '+(r.applied_pass===pass.stage?'Applied':pass.reason||'Not used in final pose'));
  $('stages').append(entry)
 }
 text('audit',r?JSON.stringify(r,null,2):'');
 Array.from($('rows').children).forEach((tr,i)=>tr.classList.toggle('active',visible[i]===r))
}
function table(){
 let f=$('filter').value;visible=rows.filter(r=>f==='all'||r.status===f||r.rotation===f);$('rows').replaceChildren();
 visible.forEach(r=>{let tr=$('rows').insertRow();tr.onclick=()=>select(r);
 [r.index,r.filename,r.exposure_s,r.status,r.rotation,fmt(r.x_px),fmt(r.y_px),fmt(r.angle_deg,4),fmt(r.correlation,5)].forEach(v=>tr.insertCell().textContent=v??'—')});
 select(visible.find(r=>data.pairs.some(p=>p.path[0]===r.index))||visible[0])
}
function update(){
 let mode=$('mode').value;rows=data.rows.filter(r=>r.mode===mode);
 let exp=rows.map(r=>r.exposure_s).filter(Number.isFinite);
 text('overview',[data.camera,exp.length?Math.min(...exp)+' – '+Math.max(...exp)+' s':'','Reference '+rows[0].reference,data.seconds+' s processing'].filter(Boolean).join(' · '));
 text('counts',rows.filter(r=>!['excluded','rejected'].includes(r.status)).length+'/'+rows.length+' integrated · '+['recovered','overridden','rotated','translation_fallback','excluded','rejected'].map(s=>rows.filter(r=>r.status===s||r.rotation===s).length+' '+s.replaceAll('_',' ')).join(' · '));
 text('warnings',JSON.stringify(data.outputs[mode],null,2));cards();table()
}
$('pairs').onchange=()=>{let p=data.pairs[+$('pairs').value];if($('filter').value!=='all'){$('filter').value='all';table()}select(rows.find(r=>r.index===p.path[0]),p)};
$('mode').onchange=update;$('filter').onchange=table;$('metric').onchange=graph;update()
</script></html>"""
