"use strict";
const $=id=>document.getElementById(id);
const esc=s=>String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#39;");
const glyph={
  disk:"m4 5-2 9v4a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-4l-2-9a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1ZM2 13h20M6 16.5h1m3 0h1",
  globe:"M12 2a10 10 0 1 0 .01 0M2 12h20M12 2q-8 10 0 20M12 2q8 10 0 20",
  close:"m5 5 14 14M5 19 19 5",
  ring:"M12 4a7 7 0 1 1-.01 0M12 7a4 4 0 1 1-.01 0M2 21h20",
  bend:"M2 5h4c9 0 3 12 12 12h4M2 8h4c6 0 0 12 12 12h4",
  cube:"M12 2 2.7 7.3v9.4L12 22l9.3-5.3V7.3L12 2Zm0 20V12L2.7 7.3M12 12l9.3-4.7M7.3 4.6l9.4 5.2",
  guide:"M2 14 17 5l5 3v4L7 21l-5-3v-4Zm0 0 5 3 15-9M7 17v4",
  chart:"M3 3v18h18M6 15l4-5 4 3 6-8",
  edit:"M16 4l4 4M3 21l5-1L21 7a2.6 2.6 0 0 0-4-4L4 16 3 21Z",
  open:"M3 18V5a1 1 0 0 1 1-1h5l3 3h7a1 1 0 0 1 1 1v2M3 19l3-8h16l-3 9H4a1 1 0 0 1-1-1Z",
  download:"M12 3v12m-5-5 5 5 5-5M3 15v5h18v-5",
  play:"M6 4v16l13-8Z",stop:"M5 5h14v14H5Z",
  plus:"M12 4v16M4 12h16",minus:"M4 12h16",down:"m6 9 6 6 6-6",
  grid:"M3 3h18v18H3ZM9 3v18M15 3v18M3 9h18M3 15h18",
  tag:"M3 3h9l10 10-9 9L3 12ZM8 7a1 1 0 1 0 .01 0Z",
  fit:"M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5M8 8h8v8H8Z",
  expand:"M4 10V4h6m4 0h6v6m0 4v6h-6M4 14v6h6",
  layers:"m2 8 10-5 10 5-10 5Zm0 4 10 5 10-5M2 16l10 5 10-5",
  source:"M12 10a2 2 0 1 1-.01 0M8 7a6.7 6.7 0 0 0 0 10m8-10a6.7 6.7 0 0 1 0 10M5 4a10.8 10.8 0 0 0 0 16M19 4a10.8 10.8 0 0 1 0 16",
  target:"M12 4a8 8 0 1 1-.01 0M12 9a3 3 0 1 1-.01 0M12 1v4m0 14v4M1 12h4m14 0h4",
  trash:"M3 6h18M9 3h6M6 6l1 15h10l1-15M10 10v7m4-7v7",
  chip:"M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  reload:"M20 11a8 8 0 1 0-2 7M20 4v7h-7",
};
function icon(name){return `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${glyph[name]}"/></svg>`}
document.querySelectorAll("[data-icon]").forEach(node=>{
  node.insertAdjacentHTML("afterbegin",icon(node.dataset.icon));
  if(node.title&&!node.textContent)node.setAttribute("aria-label",node.title);
});
setupLabels();setupCatalog();setupStorage();
const backendNames={"numpy":"CPU · NumPy FP64","torch.float32":"CPU · Torch FP32","torch.float64":"CPU · Torch FP64","torch.cuda.float32":"GPU · CUDA FP32","torch.cuda.float64":"GPU · CUDA FP64"};
const groups={objects:"器件",sources:"光源",detectors:"探测器"};
const states={queued:"排队中",running:"运行中",paused:"内存保护暂停",completed:"已完成",cancelled:"已取消",failed:"运行失败"};
const inProgress=job=>job&&["queued","running","paused"].includes(job.status);
const closeGroups=new Set();
const graph=new ModelView($("scene"),select);
let config,backends=[],selection={list:"domain",index:0},nm=false,dirty=false,revision=0;
let job,historyList=[],shownId,pending=false,cancelling=false,pollTimer,toastTimer;
let report,plotRevision=0,figureUrl,requestSeq=0;
let showPorts=true,mode3d=false,mirrorSupport=false,colorScale="linear",chosenComponent=null;
let conformalSupport=false,phaseFitSupport=false;
const MAX_GRID_CELLS=32_000_000;
const exceedsGridBudget=shape=>shape.reduce((count,n)=>count*n,1)>MAX_GRID_CELLS;
function interfaceLabel(o){
  if(localGrid(o))return T("共形 · 对角近似","Conformal · diagonal");
  return o.conformal_tensor?T("共形 · XY 耦合","Conformal · XY coupled"):
    o.conformal?T("共形 · 对角近似","Conformal · diagonal"):
    o.yee_average?T("介电常数平均","Average ε"):T("关闭","Off");
}
const phaseFitTitle=()=>T("轴向色散拟合","Axial dispersion fit");
function phaseFitIssue(c){
  if(!phaseFitSupport)return T("当前服务不支持轴向色散拟合。","This server does not support axial dispersion fitting.");
  if(localGrid(c))return T("恢复均匀网格后可启用。","Reset to a uniform grid to enable fitting.");
  if(c.background_k||c.objects.some(o=>o.k))return T("拟合要求所有材料无损。","Fitting requires lossless materials.");
  if(!c.sources.length)return T("添加光源以指定拟合波长。","Add a source to set the fit wavelength.");
  if(c.sources.some(s=>s.wavelength_nm!==c.sources[0].wavelength_nm))
    return T("请将所有光源设为同一中心波长。","Set all sources to the same center wavelength.");
  return "";
}
function phaseFitSummary(info){
  if(!info)return "";
  const range=(a,b)=>a===b?meshNumber(a):meshNumber(a)+" – "+meshNumber(b);
  return meta(T("拟合波长","Fit wavelength"),meshNumber(info.wavelength_nm)+" nm")+
    meta(T("物理折射率 n","Physical index n"),range(info.min_index,info.max_index))+
    meta(T("Yee 更新折射率","Yee update index"),range(info.min_fitted_index,info.max_fitted_index));
}
function phaseFitFields(c){
  if(!phaseFitSupport&&!c.phase_fit)return "";
  const issue=phaseFitIssue(c);
  let html='<label class="interface-choice">'+phaseFitTitle()+choices("phase_fit",!!c.phase_fit,
    {false:T("关闭","Off"),true:T("拟合中心波长","Fit at center wavelength")},issue?["true"]:[])+"</label>";
  html+=`<p class="help">${T("默认关闭。仅用于均匀网格上的轴向窄带传播相位。薄膜透射及斜入射精度可能下降。",
    "Off by default. Use only for narrowband propagation phase along uniform grid axes. Thin-film transmission and oblique incidence may become less accurate.")}</p>`;
  if(issue)html+=`<p class="help">${issue}</p>`;
  if(c.phase_fit)html+=`<div id="phase-fit-summary" aria-live="polite">${phaseFitSummary(recordingInfo?.phase_fit)}</div>`;
  return html+`<details class="interface-help"><summary>${T("拟合条件与范围","Fit conditions and scope")}</summary>
    <p class="help">${T("在中心波长匹配均匀材料沿网格轴的传播相位。需要均匀网格、无损材料和同中心波长光源。每个介质波长至少四格，并须通过 CFL 稳定性校验。斜向传播、界面和其他波长仍需检查网格收敛。",
      "Matches grid-axis propagation phase in homogeneous material at the center wavelength. Use a uniform grid, lossless materials and one shared source wavelength. Each material wavelength needs at least four cells and the fit must pass the CFL stability check. Verify mesh convergence for oblique paths, interfaces and other wavelengths.")}</p></details>`;
}
function phaseFitResult(c){
  return meta(phaseFitTitle(),c.phase_fit?T("中心波长","Center wavelength")+" · "+c.sources[0].wavelength_nm+" nm":T("关闭","Off"));
}
let chart={kind:"field",component:"Ez",plane:"xy",index:0,detector:0};
function toast(text,bad=false,translated=false){
  const m=$("message");m.textContent=bad&&!translated?localizedError(text):text;m.className=bad?"bad":"";m.hidden=false;
  clearTimeout(toastTimer);toastTimer=setTimeout(()=>m.hidden=true,bad?6500:3200);
}
function confirmAction(question,description,label){
  const box=$("confirm");
  $("question").textContent=question;$("description").textContent=description;$("accept").textContent=label;
  return new Promise(resolve=>{
    box.returnValue="no";box.onclose=()=>resolve(box.returnValue==="yes");box.showModal();
  });
}
async function api(url,body,binary=false){
  const headers={"Accept-Language":locale};
  const res=await fetch(url,body===undefined?{headers}:{method:"POST",headers:{...headers,"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(!res.ok){
    const err=await res.json().catch(()=>({}));
    throw Object.assign(new Error(localizedError(T(err.error,err.error_en||err.error))||T("请求失败","Request failed")+" ("+res.status+")"),
      {missing:!!err.missing,status:res.status,code:err.code,confirmation:err.confirmation});
  }
  return binary?res.blob():res.json();
}
function confirmMemory(info,name){
  const dialog=$("memory-check"),ok=$("memory-accept"),cancel=$("memory-cancel");
  const mib=n=>n.toLocaleString("en-US")+" MiB";
  $("memory-title").textContent=T("当前可用内存低于建议值","Available RAM is below the recommendation");
  $("memory-project").textContent=name;
  $("memory-budget").innerHTML=
    meta(T("预计任务内存","Estimated task RAM"),mib(info.estimated_mib))+
    meta(T("系统预留","System reserve"),mib(info.reserve_mib))+
    meta(T("建议可用内存","Recommended free RAM"),mib(info.recommended_mib))+
    meta(T("当前可用内存","Available now"),mib(info.available_mib))+
    meta(T("缺口","Shortfall"),mib(info.recommended_mib-info.available_mib));
  $("memory-warning").textContent=T(
    "建议先释放内存或缩小模型。继续运行可能导致系统变慢、计算暂停或失败。",
    "Free RAM or reduce the model size first. Continuing may slow your system, pause the solver or cause a failure.");
  const guard=Number.isFinite(info.pause_mib)&&Number.isFinite(info.minimum_mib)?
    T(`可用内存低于 ${mib(info.pause_mib)} 时暂停，恢复至 ${mib(info.minimum_mib)} 时继续。`,
      `The solver pauses below ${mib(info.pause_mib)} and resumes at ${mib(info.minimum_mib)} free. `):
    T("内存保护仍会运行，余量恢复后自动继续。","Memory protection remains active and resumes the solver when RAM recovers. ");
  $("memory-protection").textContent=guard+(Number.isFinite(info.expires_in_s)?
    T(`请在 ${info.expires_in_s} 秒内确认。`,`Confirm within ${info.expires_in_s} seconds.`):"");
  cancel.textContent=T("取消","Cancel");
  ok.textContent=T("仍然开始","Start anyway");ok.disabled=false;
  return new Promise(resolve=>{
    dialog.returnValue="cancel";
    dialog.onclose=()=>{dialog.onclose=null;resolve(dialog.returnValue==="start")};
    cancel.onclick=()=>dialog.close("cancel");
    ok.onclick=()=>{if(!ok.disabled){ok.disabled=true;dialog.close("start")}};
    dialog.showModal();
  });
}
async function submitSolver(url,body,name,current){
  // The token authorizes a single retry of exactly the reviewed input.
  // All other errors (including an expired token) require a fresh user action.
  const snapshot=JSON.stringify(body);
  try{return await api(url,body)}
  catch(error){
    const info=error.confirmation;
    if(error.status!==409||error.code!=="memory_confirmation"||typeof info?.token!=="string"||!/^[a-f0-9]{32}$/.test(info.token)||
       ![info.available_mib,info.estimated_mib,info.reserve_mib,info.recommended_mib].every(n=>Number.isFinite(n)&&n>=0)||
       info.available_mib>=info.recommended_mib||info.available_mib<info.minimum_mib)throw error;
    if(!current())throw Error(T("任务状态已变更，请重新开始。","Task state changed. Start again."));
    if(!await confirmMemory(info,name))return null;
    if(!current()||JSON.stringify(body)!==snapshot){
      throw Error(T("项目已变更，请重新开始。","The project changed. Start again."));
    }
    return api(url,{config:body,memory_confirmation:info.token});
  }
}
function download(blob,name){
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);a.download=name;document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function status(text,tone=""){
  $("status").textContent=text;$("status").title=text;$("status").className=tone;
}
function select(list,index){
  if(modeView.busy&&selection.list==="modes"&&list!=="modes")return;
  if(list==="smatrix")return openMatrix();
  selection={list,index};closeGroups.delete(list);renderTree();renderFields();$("fields").scrollTop=0;graph.set(config,selection);
}
function renderTree(){
  function item(list,index,name,type,symbol){
    const active=selection.list===list&&selection.index===index;
    if(active)$("property-item").textContent=$("property-item").title=name;
    const domain=["domain","analysis","modes","smatrix"].includes(list);
    return `<div class="entry ${domain?"":"child"} ${active?"chosen":""}">
      <button class="item" data-list="${list}" data-index="${index}" aria-pressed="${active}" title="${esc(name)}">
        ${icon(symbol)}<span>${esc(name)}</span></button>
      ${domain?"":`<button class="remove" data-remove="${list}" data-index="${index}" title="${T("删除","Remove")} ${esc(name)}">${icon("trash")}</button>`}
      <small title="${esc(type)}">${esc(type)}</small></div>`;
  }
  const dimension=config.shape.some(v=>v===1)?"2D":"3D";
  let html=item("domain",0,t("仿真区域"),[dimension,mirrorLabel(config)].filter(Boolean).join(" · "),"cube");
  html+=item("modes",0,T("截面模式","Section modes"),modeTreeText(),"layers");
  const recording=config.optical==="ring"?(config.sources[0]?.waveform==="gaussian"?
    T("微环光谱","Ring spectrum"):T("微环单波长","Ring · single λ")):analysisNames()[analysisType()];
  html+=item("analysis",0,t("采集设置"),recording,"chart");
  if(smAvailable)html+=item("smatrix",0,T("S 参数","S-parameters"),T("独立激励","Port sweep"),"grid");
  for(const key of Object.keys(groups)){
    const closed=closeGroups.has(key);
    html+=`<button class="group ${closed?"closed":""}" data-group="${key}" aria-expanded="${!closed}">${icon("down")}${t(groups[key])} <span>${config[key].length}</span></button>`;
    if(!closed)config[key].forEach((o,i)=>{
      const type=o.type||"point";
      const label=key==="sources"?"E"+o.polarization+" · "+sourceSummary(o):
        type==="gds"?gdsLayerLabel(o):optionsFor(key)[type];
      html+=item(key,i,exampleName(o.name),label,symbol(key,type));
    });
  }
  $("tree").innerHTML=html;
}
const selectedItem=()=>["domain","analysis","modes"].includes(selection.list)?config:config[selection.list][selection.index];
const scale=()=>nm?config.spacing_nm:1;
const format=n=>Number(n.toPrecision(10));
function choices(key,value,options,disabled=[]){
  return `<select id="${key}" data-field="${key}">`+Object.entries(options).map(([v,label])=>
    `<option value="${esc(v)}" ${String(value)===v?"selected":""}${disabled.includes(v)?" disabled":""}>${esc(t(label))}</option>`).join("")+"</select>";
}
function input(key,value,suffix="",type="number"){
  const el=`<input id="${key}" data-field="${key}" type="${type}" ${type==="number"?'step="any"':'maxlength="80"'} value="${esc(value)}">`;
  return suffix?`<span class="suffix">${el}<span>${t(suffix)}</span></span>`:el;
}
function row(label,control){return `<label class="row">${t(label)}${control}</label>`}
function meta(key,value){return `<div class="meta">${esc(t(key))}<b>${esc(value)}</b></div>`}
// Half-open intervals include the complete support used by the solver,
// including auxiliary samples outside the nominal emitter or probe.
function periodicY(c=config){return c?.capture?.kind==="rt"||c?.analysis?.kind==="rt"||c?.optical==="tff"||c?.optical==="grating"}
function axisPml(c,i){return c.shape[i]===1||i>0&&periodicY(c)?0:c.pml}
function periodicLabel(c){
  return c.shape[2]>1?T("X 向 PML · Y、Z 向周期","X PML · Y and Z periodic"):T("X 向 PML · Y 向周期","X PML · Y periodic");
}
function sensorBounds(o,c=config){
  const current=o.type==="current"||o.type==="soft";
  const modal=o.profile==="mode"&&(o.type==="plane"||o.type==="line"&&o.direction);
  const normal=modal?c.shape.findIndex((n,i)=>n>1&&o.size[i]===1):-1;
  return c.shape.map((n,i)=>{
    if(n===1)return [0,1];
    const margin=i===normal?1:0;
    const pad=axisPml(c,i);
    const upstream=o.type==="plane"&&!modal&&o.size?.[i]===1;
    return [pad+margin+Number(current||upstream),n-pad-margin];
  });
}
function pmlLimit(c=config){
  let limit=128;
  c.shape.forEach((n,i)=>{
    const interior=c.symmetry?.["xyz"[i]]?2:1;
    if(n>1&&!(i>0&&periodicY(c)))limit=Math.min(limit,Math.floor((n-interior)/2));
  });
  for(const o of [...c.sources,...c.detectors]){
    const bounds=sensorBounds(o,{shape:c.shape,pml:0,optical:c.optical,analysis:c.analysis,capture:c.capture});
    c.shape.forEach((n,i)=>{
      if(n===1||i>0&&periodicY(c))return;
      const p=o.position[i];
      limit=Math.min(limit,p-bounds[i][0],bounds[i][1]-p-(o.size?.[i]??1));
    });
  }
  return Math.max(0,limit);
}
function sampleOffset(o,i,shape=config.shape){
  if(nm&&o.position&&localGrid(config)&&shape[i]>1&&(o.size?.[i]??1)===1)
    return sampleAtCenter(o.polarization?"E"+o.polarization:o.component,i)?.5:0;
  // Geometry edges use the low domain face as origin. An isolated
  // tangential E node on a mirror axis sits on the low cell face.
  if(o.polarization&&config.symmetry?.["xyz"[i]]&&o.polarization!=="xyz"[i])return 0;
  if(+i===0&&focusPlane(config,config.detectors.indexOf(o)))return 0;
  return nm&&shape[i]>1&&(o.size?.[i]??1)===1 ? .5 : 0;
}
function mirrorNodeSpan(o,i,c=config){
  // Match remesh._values. A tangential scalar line includes both Yee
  // endpoints. N source nodes span N−1 intervals along a mirrored axis.
  return o.type==="line"&&o.polarization&&o.size?.[i]>1&&
    c.symmetry?.["xyz"[i]]&&o.polarization!=="xyz"[i];
}
function vectorOffset(o,key,i){
  if(key==="position")return sampleOffset(o,i);
  return key==="size"&&nm&&mirrorNodeSpan(o,i)?-1:0;
}
function rangeText(lo,hi,offset=0){
  const number=n=>format((n+offset)*scale());
  if(lo>hi)return T("无可用范围","No space");
  return (lo===hi?number(lo):number(lo)+"–"+number(hi))+" "+(nm?"nm":t("格点"));
}
function sensorIssue(o,c=config){
  const bounds=sensorBounds(o,c);
  for(let i=0;i<3;i++){
    const p=o.position[i],size=o.size?.[i]??1,[lo,hi]=bounds[i];
    if(p>=lo&&p+size<=hi)continue;
    const offset=sampleOffset(o,i,c.shape);
    const axis="XYZ"[i],region=rangeText(lo,hi-1,offset),start=rangeText(lo,hi-size,offset);
    const label=o.polarization?T("光源","Source"):T("探测器","Probe");
    const name=o.name||label;
    if(lo>=hi)return T(`${name} 的 ${axis} 轴无有效位置，请增大网格或减小 PML。`,
      `No valid ${axis} positions for ${name}. Increase the grid or reduce PML.`);
    const sizeHint=p>=lo&&p<hi?T("，最大尺寸 ",". Maximum size ")+rangeText(hi-p,hi-p,nm&&mirrorNodeSpan(o,i,c)?-1:0):"";
    return T(`${name} 超出 ${axis} 轴有效区。避开 PML 后可用 ${region}，当前尺寸允许起点 ${start}`,
      `${name} exceeds the valid ${axis} region. Outside PML: ${region}. Allowed start: ${start}`)+sizeHint;
  }
  return "";
}
function gridIssue(c){
  if(exceedsGridBudget(c.shape))return T("网格数超过 3200 万。","Grid exceeds 32 million cells.");
  const limit=pmlLimit(c);
  if(!Number.isInteger(c.pml)||c.pml<0||c.pml>128)
    return T(`PML 厚度须为 0–${limit} 层的整数。`,`PML thickness must be an integer from 0 to ${limit} cells.`);
  const axis=c.shape.findIndex((n,i)=>n>1&&n<=2*axisPml(c,i));
  if(axis>=0){
    const n="XYZ"[axis];
    return T(`${n} 轴至少需要 ${2*c.pml+1} 格。当前网格允许 PML 为 0–${limit} 层。`,
      `${n} needs at least ${2*c.pml+1} cells. Allowed PML thickness is 0–${limit} cells.`);
  }
  for(const item of [...c.sources,...c.detectors]){
    const error=sensorIssue(item,c);
    if(error)return error+T(`。PML 厚度上限 ${limit} 层。`,`. PML limit: ${limit} cells.`);
  }
  return "";
}
function checkPlacement(o,changes){
  const proposed={...o,...changes};
  const error=o===config?gridIssue(proposed):sensorIssue(proposed);
  if(!error)return true;
  renderFields();toast(error,true,true);return false;
}
function sensorInterval(o,key,i){
  const [lo,hi]=sensorBounds(o)[i];
  return key==="position"?[lo,hi-(o.size?.[i]??1)]:[mirrorNodeSpan(o,i)?2:1,hi-o.position[i]];
}
function updatePmlLimit(){
  const input=$("pml_nm");if(!input)return;
  const max=pmlLimit();
  input.min=0;input.max=format(max*config.spacing_nm);input.step="any";
  input.title=T(`关闭设 0，启用至少 2 层，最大 ${input.max} nm（${max} 层）`,`Use 0 or at least 2 cells. Maximum ${input.max} nm (${max} cells)`);
}
function vector(label,key,v){
  const selected=selectedItem();
  const sensor=selected.position&&(key==="position"||key==="size");
  const offset=i=>vectorOffset(selected,key,i);
  const bounds=i=>{
    if(!sensor)return "";
    const [min,max]=sensorInterval(selected,key,i);
    return ` min="${format((min+offset(i))*scale())}" max="${format((max+offset(i))*scale())}" title="${rangeText(min,max,offset(i))}"`;
  };
  let hint="";
  if(sensor&&key==="size"&&v.some((_,i)=>mirrorNodeSpan(selected,i))){
    hint=`<small class="help">${T("镜像轴上的切向电场线源包含两个端点，N 个节点的跨度为 (N−1)Δ。",
      "A tangential line source on a mirror axis includes both endpoints. N nodes span (N−1)Δ.")}</small>`;
  }
  if(sensor&&key==="position"){
    const valid=v.map((_,i)=>"XYZ"[i]+" "+rangeText(...sensorInterval(selected,key,i),offset(i)));
    hint=`<small class="safe-range">${T("有效起点","Valid starts")} · ${valid.join(" · ")}</small>`;
    if(nm){
      const info=focusPlane(config,config.detectors.indexOf(selected))?
        T("焦点剖面的 X 坐标取 iΔ，和出射面采用同一基准。","Profile X uses iΔ, the same origin as the exit plane."):
        selected.polarization&&mirrorAxes(config).length?
        T("单格镜像轴上的切向 E 取 iΔ，其他单格轴取单元中心。延展轴取起始边界。",
          "A single tangential E node on a mirror axis uses iΔ. Other single-cell axes use cell centers. Spans start at the low face."):
        T("单格轴按单元中心，延展轴按起始边界。","Single-cell axes use cell centers. Spanning axes use the starting face.");
      hint+=`<small class="help">${info}</small>`;
    }
  }
  const axes="XYZ";
  return `<div class="row-label">${t(label)}<small>${nm?"nm":t("格点")}</small></div><div class="triple">`+
    v.map((a,i)=>key!=="shape"&&config.shape[i]===1&&(key==="size"?a===1:a===0)
      ?`<label><span>${axes[i]}</span><input disabled value="—" aria-label="${axes[i]}"></label>`
      :`<label><span>${axes[i]}</span><input type="number" step="${scale()}"${bounds(i)} data-field="${key}" data-axis="${i}" aria-label="${t(label)} ${axes[i]}" value="${format((a+offset(i))*scale())}"></label>`).join("")+"</div>"+hint;
}
function physicalDimensions(shape,dx){
  return shape.map(n=>format(n*dx/1000)).join(" × ")+" μm";
}
function cellInterval(low,high,dx,edges){
  return "["+meshNumber((edges?.[low]??low*dx)/1000)+", "+meshNumber((edges?.[high]??high*dx)/1000)+") µm";
}
function pmlRanges(c){
  if(!c?.pml||!c.shape)return "";
  const ranges=c.shape.map((n,i)=>{
    const pad=axisPml(c,i);
    return pad?meta("XYZ"[i],cellInterval(pad,n-pad,c.spacing_nm,c._mesh_edges_nm?.[i])):"";
  }).join("");
  return `<div class="pml-ranges"><p>${T("非 PML 区间 · 从模型低端起算","Non-PML intervals from the model origin")}</p>${ranges}
    <p>${T("建模页开启 PML 后，虚线标示内区投影。区间含左端、不含右端。","With PML visible in Model, dashes outline the projected interior. Intervals exclude the upper endpoint.")}</p></div>`;
}
function dropMeshItem(list,index){
  const anchor=config._physical;
  if(!anchor)return;
  const prefix=list[0], fields=Object.create(null);
  for(const [key,pair] of Object.entries(anchor.fields)){
    const m=/^([osd])(\d+)(\..*)$/.exec(key);
    if(!m||m[1]!==prefix||Number(m[2])<index)fields[key]=pair;
    else if(Number(m[2])>index)fields[prefix+(Number(m[2])-1)+m[3]]=pair;
  }
  anchor.fields=fields;
  if(list==="sources"){
    const waves=Object.create(null);
    for(const [i,wave] of Object.entries(anchor.waves)){
      if(+i!==index)waves[+i>index?+i-1:i]=wave;
    }
    anchor.waves=waves;
  }
}
function dimensionsNote(o){
  const v=o===config?config.shape:o.size;
  if(!v)return "";
  return meta("物理尺寸",physicalDimensions(v.filter((_,i)=>config.shape[i]>1),config.spacing_nm))+
    (o===config?meta("边界条件",periodicY()?periodicLabel(config):t(config.pml?"PML 吸收层":"无 PML"))+meta("网格总数",cells())+pmlRanges(config):"");
}
function sourceProfile(o){
  if(o.type==="point"||o.type==="soft")return t(sourceLabels[o.type]);
  if(o.profile==="mode")return o.type==="plane"?T("矢量基模","Vector mode 0"):T("基模","Mode 0");
  if(o.profile!=="gaussian")return t("均匀");
  return o.type==="line"?T("四次超高斯","Super-Gaussian"):t("高斯");
}
function temporalProfile(o){
  return o.type==="soft"?T("采样序列","Samples"):t(o.waveform==="gaussian"?"高斯脉冲":"连续波");
}
function sourceSummary(o){return sourceProfile(o)+" · "+temporalProfile(o)}
function directionLabel(o,shape,pml){
  const {propagation,line,plane}=sourceGeometry(o,shape,pml);
  if(propagation===undefined||!(line||plane))return "";
  if(plane&&o.profile!=="mode")return "+"+"XYZ"[propagation];
  const sign=line&&o.profile==="mode"?o.direction||0:0;
  return (sign===1?"+":sign===-1?"−":"±")+"XYZ"[propagation];
}
// A modal line spans the transverse coordinate in an active 2D plane.
// The second permitted polarization is normal to that simulation plane.
function sourceGeometry(o,shape=config.shape,pml=config.pml){
  const axes=[0,1,2],active=axes.filter(i=>shape[i]>1);
  const span=axes.filter(i=>o.size?.[i]>1);
  const plane=o.type==="plane"&&span.length===2;
  const line=o.type==="line"&&active.length===2&&span.length===1&&active.includes(span[0]);
  const normal=axes.find(i=>!active.includes(i));
  const propagation=active.find(i=>!span.includes(i));
  const lineMode=line&&o.size[span[0]]>=3;
  const planeMode=!!mode3d&&plane&&active.length===3&&
    span.every(i=>o.size[i]>=mode3d.min_cells)&&o.size[span[0]]*o.size[span[1]]<=mode3d.max_cells&&
    o.position?.[propagation]>pml&&o.position[propagation]<shape[propagation]-pml-1;
  const mode=lineMode||planeMode;
  const allowed=line&&o.profile==="mode"?[span[0],normal]:plane?span:axes;
  return {allowed,mode,line,plane,normal,propagation};
}
function orientSource(o,to){
  const from=sourceGeometry(o).propagation;
  if(from===to||from===undefined)return;
  const span=i=>Math.max(1,config.shape[i]-2*config.pml);
  const margin=o.profile==="mode"&&(o.type==="plane"||o.direction)?1:0;
  const minimum=o.profile==="mode"?(o.type==="plane"?mode3d.min_cells:3):2;
  const upstream=Number(o.type==="plane"&&o.profile!=="mode");
  if(span(from)<minimum||span(to)<=2*margin+upstream){
    toast(T("横截面过窄，请调整 PML 或网格。","The transverse section is too narrow. Adjust PML or the grid."),true);
    return;
  }
  // Carry the launch depth to the new axis. Keep the transverse span in
  // physical cells and clamp its centre to the interior outside the PML.
  const start=o.position[from],offset=o.position[to]+o.size[to]/2-config.shape[to]/2;
  const width=Math.min(o.size[to],span(from));
  o.size[to]=1;o.size[from]=width;
  o.position[to]=Math.max(config.pml+margin+upstream,Math.min(start,config.pml+span(to)-1-margin));
  o.position[from]=config.pml+Math.round(Math.min(span(from)-width,Math.max(0,(span(from)-width)/2+offset)));
  if(o.polarization==="xyz"[to])o.polarization="xyz"[from];
}
function sourceFields(o){
  const {mode:fits,allowed,line,normal,plane,propagation}=sourceGeometry(o);
  const hollow=intersectsHollowCore(o),mode=fits&&!hollow;
  let html="";
  const measurement=!!config.optical;
  if(measurement)html+=meta(T("空间分布","Profile"),sourceProfile(o));
  else if(o.type!=="point"){
    const profiles={};
    if((mode&&!periodicY())||o.profile==="mode")profiles.mode=plane?T("三维矢量基模","3D vector mode"):T("二维基模","2D guided mode");
    profiles.plane="均匀";profiles.gaussian=o.type==="line"?T("四次超高斯","Super-Gaussian"):"高斯";
    html+=row("空间分布",choices("profile",o.profile||"plane",profiles));
    if(!o.profile||o.profile==="plane")html+=`<p class="help">${T("整个源截面的振幅相同。","Amplitude is uniform across the source.")}</p>`;
  }
  if((line||plane)&&propagation!==undefined){
    const axes=Object.fromEntries([0,1,2].filter(i=>config.shape[i]>1).map(i=>[i,"XYZ"[i]]));
    html+=measurement?meta(T("传播轴","Propagation axis"),axes[propagation]):row(T("传播轴","Propagation axis"),choices("propagation",propagation,axes));
    if(plane&&o.profile==="mode")html+=meta(T("入射方向","Launch"),directionLabel(o,config.shape,config.pml)+" · "+T("双向","Bidirectional"));
    if(plane&&o.profile!=="mode"){
      html+=meta(T("入射方向","Launch"),directionLabel(o,config.shape,config.pml));
      html+=`<p class="help">${T("电磁场配对注入，上游留一格非 PML 介质。有限孔径或非均匀截面仍可产生散射。","Paired E/H injection needs one upstream cell outside PML. Finite or nonuniform apertures may scatter.")}</p>`;
    }
    if(line&&o.profile==="mode"&&measurement)html+=meta(T("入射方向","Launch"),directionLabel(o,config.shape,config.pml));
    else if(line&&o.profile==="mode"){
      const axis=axes[propagation];
      html+=row(T("入射方向","Launch"),choices("direction",o.direction??0,{
        1:"+"+axis, "-1":"−"+axis, 0:"±"+axis+" · "+T("双向","Both directions")
      }));
    }
  }
  const components=Object.fromEntries(allowed.map(i=>["xyz"[i],"E"+"xyz"[i]]));
  const vectorMode=plane&&o.profile==="mode";
  html+=measurement?meta(o.profile==="mode"?T("主偏振","Primary E"):t("偏振"),"E"+o.polarization):row(o.profile==="mode"?T("主偏振","Primary E"):"偏振",choices("polarization",o.polarization,components));
  if(o.profile==="mode")html+=meta(T("模式阶数","Mode order"),T("0 · 所选偏振族基模","0 · Fundamental of selected polarization"));
  if(mode&&vectorMode){
    html+=`<p class="help">${T("注入两个切向电场，纵向场由场方程产生。请在无损直段覆盖芯层和四侧包层，前后各留一格非 PML 区。","Both tangential E fields are injected. The longitudinal field evolves naturally. Span the core and cladding on a lossless straight section, one cell clear of PML on each side.")}</p>`;
  }else if(mode&&o.profile==="mode"){
    const label=(o.polarization==="xyz"[normal]?"TM":"TE")+"_"+"xyz"[normal];
    html+=`<p class="help">${label} · ${T("线源需覆盖无损芯层和两侧包层，单向激励须在传播轴两侧各留一格非 PML 介质。","Cover the lossless core and cladding on both sides. A directional launch needs one non-PML cell on each side along the propagation axis.")}</p>`;
  }
  if(hollow){
    html+=`<p class="help">${T("此截面与空芯反谐振光纤相交，束缚模求解器无法求取空气芯泄漏模。请选择非模态激励或将激励移到独立馈入段。","This section intersects a hollow-core fiber. The bound-mode solver cannot target its leaky air-core mode. Use a non-modal profile or move the excitation to a separate input guide.")}</p>`;
  }
  if(o.type==="plane"&&o.profile==="gaussian"){
    html+=`<p class="help">${T("面内两个方向的振幅均为高斯分布，宽度随源尺寸变化。","Gaussian amplitude along both in-plane axes. Width follows the source dimensions.")}</p>`;
  }
  if(o.type==="line"&&o.profile==="gaussian"&&!measurement){
    html+=`<p class="help">${T("线源包络 exp[−2(r/R)⁴] 未做导模匹配，可能向包层辐射。R 为线源最远采样点到中心的距离。","This line profile, exp[−2(r/R)⁴], may radiate into the cladding. R is the largest sample distance from the center.")}</p>`;
  }
  if(mode3d&&vectorMode&&propagation!==undefined){
    const spans=config.shape.map((n,i)=>i===propagation?1:n-2*config.pml);
    if(spans.every((n,i)=>i===propagation||n>=mode3d.min_cells)&&
        spans.some((n,i)=>o.size[i]!==n)&&spans.reduce((a,b)=>a*b,1)<=mode3d.max_cells){
      html+=`<button type="button" class="tint" id="expand-source">${T("扩展至非 PML 截面","Fill the non-PML section")}</button>`;
    }
  }
  if(mode3d&&plane&&!fits){
    const n=mode3d.min_cells,max=mode3d.max_cells;
    html+=`<p class="help">${T(`三维导模需要两边各至少 ${n} 格，总面积不超过 ${max} 格，法向两侧各留一格非 PML 区。`,`For a 3D mode, each side needs at least ${n} cells, with at most ${max} cells in total. Keep one cell clear of PML on both normal sides.`)}</p>`;
  }
  if(o.type==="line"&&!fits&&!periodicY())html+=`<p class="help">${T("二维导模需要至少 3 格的线源。三维矢量导模请使用面源。","For a 2D mode use a line spanning at least three cells. A 3D vector mode requires a plane source.")}</p>`;
  if(plane&&!mode3d)html+=`<p class="help">${T("当前服务未启用三维矢量导模。","This service does not expose 3D vector modes.")}</p>`;
  return html;
}
function opticsNote(){
  const pulse=config.sources[0]?.waveform==="gaussian";
  if(config.optical==="fwg")return `<p class="help">${T("轴上强度 |Ey|² 以无器件时的轴上峰值归一化。","On-axis |Ey|² is normalized to the on-axis peak without the device.")}</p>`;
  if(config.optical==="ring")return (selection.list==="objects"?ringSelector():"")+recordingDetails();
  const method=pulse?T("高斯脉冲覆盖一段波长，可计算反射谱和透射谱。","A Gaussian pulse spans multiple wavelengths for reflectance and transmittance spectra."):
    T("连续波测量单个波长。切换到高斯脉冲可测光谱。","Continuous wave measures one wavelength. Use a Gaussian pulse to obtain a spectrum.");
  return `<p class="help">${method} ${T("法向入射","Normal incidence")} · ${periodicLabel(config)}</p>`;
}
function mirrorAxes(c){
  return ["x","y","z"].filter(axis=>[1,-1].includes(c.symmetry?.[axis]));
}
function mirrorLabel(c){
  return mirrorAxes(c).map(axis=>axis.toUpperCase()+(c.symmetry[axis]===1?"+":"−")).join(" ");
}
function mirrorGrid(info){
  return meta(T("求解网格","Solver grid"),info.shape.join(" × "))+
    meta(T("含保护格","With guard cells"),cells(info.shape)+" · "+Number((100*info.fraction).toFixed(2))+"%");
}
function mirrorBudget(data){
  const info=data?.symmetry_info;
  if(!info||!mirrorAxes(config).length)return "";
  return mirrorGrid(info)+meta(T("预计内存","Estimated RAM"),data.estimated_mib+" MiB");
}
function checkMirrorResponse(c,data){
  if(!mirrorAxes(c).length)return;
  if(!mirrorSupport)throw Error(T("此服务不支持镜像对称，请升级服务或关闭对称。","Update the service or turn off mirror symmetry."));
  if(!data.symmetry_info||data.config&&mirrorLabel(data.config)!==mirrorLabel(c))
    throw Error(T("服务未确认缩域网格，请检查镜像设置。","No reduced grid confirmed by the service. Check mirror symmetry."));
}
function mirrorFields(c){
  const axes=mirrorAxes(c);
  if(!mirrorSupport&&!axes.length)return "";
  const labels={"0":T("关闭","Off"),"1":T("+ 对称","+ Symmetric"),"-1":T("− 反对称","− Antisymmetric")};
  let html=`<fieldset class="mirror"><legend>${T("镜像对称 · FDTD","Mirror symmetry · FDTD")}</legend>`;
  for(const [i,axis] of ["x","y","z"].entries()){
    const value=c.symmetry?.[axis]||0;
    if(c.shape[i]===1&&!value)continue;
    const mid=meshNumber(c.shape[i]*c.spacing_nm/2);
    html+=`<label><span>${axis.toUpperCase()} <small>${mid} nm</small></span>
      <select id="mirror-${axis}" data-field="symmetry" data-axis="${axis}" aria-describedby="mirror-help">`+
      Object.entries(labels).map(([v,label])=>`<option value="${v}" ${+v===value?"selected":""}${+v&&(!mirrorSupport||c.shape[i]<4||c.conformal||localGrid(c))?" disabled":""}>${label}</option>`).join("")+
      "</select></label>";
  }
  html+=`<p class="help" id="mirror-help">${T("坐标标示各轴中面。+ 表示切向 E 偶、法向 E 奇，− 表示切向 E 奇、法向 E 偶。",
    "Positions mark midplanes. + means even tangential E and odd normal E. − reverses both.")}</p>`;
  if(c.conformal)html+=`<p class="help">${T("使用镜像前，请先关闭共形或切换到介电常数平均。","Before using mirrors, switch off conformal treatment or select Average ε.")}</p>`;
  if(axes.length){
    const ranges=axes.map(axis=>axis.toUpperCase()+" 0–"+meshNumber(c.shape["xyz".indexOf(axis)]*c.spacing_nm/2)+" nm");
    html+=`<div class="mirror-key">${T("计算范围预览","Solved region preview")} · ${ranges.join(" · ")}</div>
      <p class="help">${T("取低坐标侧，探测器和结果保留全域坐标。","The solver keeps the lower side. Probes and results use full coordinates.")}</p>
      <div id="mirror-budget" role="status">${mirrorBudget(recordingInfo)}</div>`;
    if(c.capture||c.analysis||c.optical){
      html+=`<p class="help">${T("请在采集设置中选择「仅记录场和探测器」，或关闭对称。","Select Fields and probes in recording settings or turn off symmetry.")}</p>
        <button type="button" id="mirror-recording" class="tint">${t("采集设置")}</button>`;
    }
    html+=`<p class="help">${T("无损介质及光源须关于所选中面对称，非均匀介质须开启 Yee 平均。源主分量应为偶函数，例如 Ey 关于 Y 选 −，关于 Z 选 +。",
      "Use lossless, mirror-symmetric media and centered sources. Enable Yee averaging for nonuniform media. The main source component must be even. For Ey choose Y− or Z+.")}</p>
      <details><summary>${T("边界和光源要求","Boundary and source requirements")}</summary>
        <p class="help">${T("镜面处 + 等效 PMC，− 等效 PEC。镜像轴两端以 PEC 截止，PML 由低侧镜像还原。普通全域的外端条件不同，尤其在 PML 为零时，请使用相同双端 PEC 的全域参考。",
          "At the mirror, + is PMC and − is PEC. Both outer ends use PEC, with the lower PML mirrored. For comparison use a full grid with PEC at both ends, especially without PML. The ordinary full grid has different end conditions.")}</p>
        <p class="help">${T("镜像轴至少 4 格，两侧 PML 之间至少 2 格。不可与周期边界共用。",
          "Each mirror axis needs at least 4 cells, including at least 2 outside PML. Periodic boundaries are incompatible.")}</p>
        <p class="help">${T("只支持点源、线源和导模面源。导模沿镜面传播。非均匀二维模型只支持面内电偏振。不支持电流探测器。",
          "Use point, line or modal plane sources. Launch modes parallel to the mirror. Nonuniform 2D models require in-plane E. Current probes are unsupported.")}</p>
      </details>`;
  }
  return html+"</fieldset>";
}
function renderFields(){
  if(selection.list==="modes"){showModeSettings();return}
  if(modeView.visible)hideModeSettings();
  if(selection.list==="analysis"){
    $("fields").innerHTML=measurementForm()+(smAvailable?
      '<button id="sm-entry" class="tint">'+icon("grid")+T("配置多端口 S 矩阵","Configure S-matrix")+'</button>':"");
    return;
  }
  const o=selectedItem(),list=selection.list;
  let html=list==="domain"?"":row("名称",input("name",exampleName(o.name),"","text"));
  if(list==="objects"&&o.type==="gds"){
    $("fields").innerHTML=html+gdsProperties(o);
    return;
  }
  if(list==="objects"){
    const d=spec(o.type);
    const switching=demoKind&&!dirty&&selection.index===0;
    const label=switching?T("切换示例","Example"):"几何类型";
    const options=switching?exampleChoices():optionsFor(list);
    html+=row(label,choices("type",switching?demoKind:o.type,options));
    if(switching)html+=pairedExample();
    if(config.optical&&o.type===config.optical){
      html+=opticsNote();
      html+=`<button id="optics-wave" type="button" class="tint">${T("编辑测量光源","Edit measurement source")}</button>`;
    }
    if(o.type==="mzi"){
      const phase=config.objects.findIndex(part=>part.type==="waveguide"&&part.name==="Phase section");
      if(phase>=0)html+=`<button class="tint" type="button" data-phase="${phase}">${T("编辑下臂相移区","Edit lower-arm phase section")} · n = ${esc(config.objects[phase].n)}</button>`;
    }
    if(o.name==="Phase section"&&o.type==="waveguide"&&config.objects.some(part=>part.type==="mzi")){
      html+=`<p class="help">${T("修改此段折射率 n 可调节下臂相移。其余波导材料保持不变。","Adjust this segment’s index n to shift the lower arm’s phase independently.")}</p>`;
    }
    if(o.type==="phc_waveguide"){
      const row=o.params?.defect??d.params.defect.default;
      html+=`<p class="help">${controlName(row?"phc_w1":"phc_w0")} · ${row?T("移除中心一排孔，观察缺陷导引。","The center row is removed to guide light."):T("保留中心一排孔，观察阻挡和反射。","The center row is present to test blocking and reflection.")}</p>`;
    }else if(!qualified.has(o.type)){
      const note=o.type==="hc_arf"?T("仅限手动几何。此处不支持空芯泄漏模求解。","Manual geometry only. Leaky hollow-core modes are unsupported."):
        T("手动几何，暂无通过验证的独立示例。","Manual geometry. No verified project is available for this device.");
      html+=`<p class="help">${note}</p>`;
    }
    html+=materialEditor(o);
    if(d.secondary)html+=row("次折射率",input("n2",o.n2??1.46));
    if(!["waveguide","box"].includes(o.type)){
      html+=config.optical===o.type?meta(T("几何轴","Geometry axis"),(o.axis||"x").toUpperCase()):row(T("几何轴","Geometry axis"),choices("axis",o.axis||"x",{x:"X",y:"Y",z:"Z"}));
      for(const [key,param] of Object.entries(d.params)){
        if(config.optical===o.type&&key==="exact_layers")continue;
        const port=o.params?.port_cells;
        if(port&&key==="width"||port&&key==="gap"&&o.params.gap_cells)continue;
        if(!port&&["transition_cells","gap_cells","pitch_cells","flare_cells"].includes(key))continue;
        if(o.type==="fwg"){
          const focus=o.params?.focal_cells;
          if(focus&&["periods","duty","angle"].includes(key)||!focus&&key==="wavelength_cells")continue;
        }
        const value=o.params?.[key]??param.default;
        if(key.endsWith("_cells")){
          const label=T(param.label,param.label_en).split(" (")[0];
          const hint=param.min>0?`${param.min} – ${param.max} ${t("格点")}`:
            key==="straight_cells"?T("0 为圆环","0 = circular"):["port_cells","focal_cells"].includes(key)?T("0 为模板","0 = template"):T("0 为自动","0 = auto");
          const unit=nm?scale():1;
          const suffix=value?(nm?format(value)+" "+t("格点"):format(value*config.spacing_nm)+" nm"):hint;
          html+=row(esc(label)+" ("+(nm?"nm":t("格点"))+")",`<span class="suffix cell-param"><input type="number" data-field="param" data-key="${key}" min="${param.min*unit}" max="${param.max*unit}" step="${param.step===1?unit:"any"}" value="${format(value*unit)}" title="${hint}"><span>${suffix}</span></span>`);
          continue;
        }
        html+=row(esc(T(param.label,param.label_en)),`<input type="number" data-field="param" data-key="${key}" min="${param.min}" max="${param.max}" step="${param.step}" value="${esc(value)}" title="${param.min} – ${param.max}">`);
      }
    }
    html+=vector("起点","start",o.start)+vector("尺寸","size",o.size);
    html+=`<div class="note">${dimensionsNote(o)}</div>`;
  }else if(list==="sources"){
    html+=meta(t("光源"),t(sourceLabels[o.type]));
    if(o.type!=="soft"){
      html+=row(T("时间波形","Time waveform"),choices("waveform",o.waveform,{continuous:"连续波",gaussian:"高斯脉冲"}));
      html+=sourceFields(o);
      html+=row(T("初始相位","Phase"),input("phase_deg",o.phase_deg??0,"°"));
      if(config.optical)html+=opticsNote();
      if(config.analysis||config.capture)html+=`<p class="help">${analysisNames()[analysisType()]}</p>`;
      if(o.waveform==="gaussian"&&meshReport){
        const fwhm=Math.min(2*o.wavelength_nm/299.792458,meshReport.actual_duration_fs/5);
        html+=meta(T("振幅半高全宽","Amplitude FWHM"),meshNumber(fwhm)+" fs");
        html+=meta(T("功率半高全宽","Power FWHM"),meshNumber(fwhm/Math.SQRT2)+" fs");
      }
    }else{
      html+=meta(t("偏振"),"Ez");
      html+=`<label class="samples">${T("电压序列（仿真单位）","Voltage samples (simulation units)")}
        <textarea data-field="samples" rows="3">${esc(o.samples.join(", "))}</textarea>
        <small>${T("逗号或空格分隔，每步一个采样，末尾补零。","Separate samples with commas or spaces. One sample per step, zero-padded.")}</small></label>`;
    }
    html+=row("波长 λ",input("wavelength_nm",o.wavelength_nm,"nm"));
    html+=o.type==="soft"
      ?row(T("电压倍率","Voltage scale"),input("amplitude",o.amplitude,"×"))
      :row("振幅",input("amplitude",o.amplitude,T("仿真单位","simulation units")));
    html+=vector(o.size?"起点":"位置","position",o.position);
    if(o.type==="plane"||o.type==="line")html+=vector("尺寸","size",o.size);
    if(o.type==="plane"&&o.profile!=="mode")html+=`<p class="help">${T("两个方向的尺寸须大于 1，偏振方向平行于源平面。","Two extents must exceed one cell. Use in-plane polarization.")}</p>`;
  }else if(list==="detectors"){
    html+=meta(t("探测器"),t(detectorLabels[o.type||"point"]));
    html+=meta(T("记录通道","Channels"),"Ex · Ey · Ez · Hx · Hy · Hz"+(o.type==="current"?" · Iᶻ":""));
    html+=vector(o.size?"起点":"采样位置","position",o.position);
    if(o.type==="line"||o.type==="block"){
      html+=vector("尺寸","size",o.size);
      html+=`<p class="help">${T("结果页可选分量或模长。时域和频谱采用区域平均，模长先逐格计算再平均。","Select a component or magnitude in Results. Traces and spectra use the spatial mean. Magnitudes are evaluated per cell before averaging.")}</p>`;
    }else html+=`<p class="help">${T("在结果页切换分量和模长。","Choose a component or magnitude in Results.")}</p>`;
  }else{
    html+=materialEditor(o);
    html+=vector("仿真区域尺寸","shape",o.shape);
    if(o.shape.includes(1))html+=`<p class="help">${T("仅一格的方向不计入二维物理尺寸。","Single-cell axes are omitted from the 2D physical size.")}</p>`;
    if(localGrid(o)){
      html+=meta(T("Yee 介质界面","Yee interfaces"),interfaceLabel(o));
      html+='<p class="help">'+T("局部加密自动启用全域无损对角共形。属性中的格数为设计网格，求解网格见求解设置。恢复均匀网格后可编辑镜像和介质界面。","Local refinement uses lossless full-domain diagonal conformal interfaces. Properties use design cells. Solver settings show the actual grid. Reset to uniform to edit mirrors and interfaces.")+'</p>';
    }else{
      html+=mirrorFields(o);
      const options={false:interfaceLabel({}),true:interfaceLabel({yee_average:true})};
      if(conformalSupport||o.conformal)options.conformal=interfaceLabel({conformal:true});
      if(o.conformal_tensor||conformalSupport&&o.shape[2]===1&&!periodicY(o))options.tensor=interfaceLabel({conformal_tensor:true});
      const lossy=o.background_k||o.objects.some(v=>v.k);
      const blocked=lossy?["true","conformal","tensor"]:mirrorAxes(o).length?["conformal","tensor"]:[];
      html+='<label class="interface-choice">'+T("Yee 介质界面","Yee interfaces")+
        choices("yee_average",o.conformal_tensor?"tensor":o.conformal?"conformal":o.yee_average??false,options,blocked)+'</label>';
      if(lossy)html+='<p class="help">'+T("当前材料含损耗，请关闭界面平均与共形。","Lossy materials require the Off setting.")+'</p>';
      else if(conformalSupport&&blocked.length)html+='<p class="help">'+T("启用共形前，请关闭所有镜像轴。","Disable every mirror axis to enable conformal treatment.")+'</p>';
      if(o.conformal_tensor){
        html+=`<p class="help">${T("无损 XY 全域。斜界面限幅耦合 Ex 与 Ey，PML 保留对角项。导模源与端口须位于均匀直段。仅激励 Ez 时与对角近似相同。","Lossless full XY domain. Sloped interfaces couple Ex and Ey with a stability limiter. PML remains diagonal. Place modal sources and ports in straight leads. Ez alone follows the diagonal solution.")}</p>`;
      }else if(o.conformal){
        html+=`<p class="help">${T("无损全域。按连续轮廓计算各电场分量的材料占比，法向调和平均，切向算术平均。仅保留张量对角项，斜界面请加密复核。","Lossless full domain. Continuous contours give the fill at each E component. Normal ε uses a harmonic mean and tangential ε an arithmetic mean. Only diagonal terms are retained. Check sloped interfaces on a finer mesh.")}</p>`;
      }else if(o.yee_average){
        html+=`<p class="help">${T("限无损模型。二维面内电场取相邻两格介电常数的平均，面外分量不变。三维各分量取横截面相邻四格的平均。","Lossless models only. In 2D the in-plane E components average two adjacent permittivities and the normal component is unchanged. In 3D each E component averages four transverse cells.")}</p>`;
      }
      if(o.conformal)html+=`<details class="interface-help"><summary>${T("适用几何与预览","Geometry and preview limits")}</summary>
        <p class="help">${T("支持直波导、长方体、GDS 多边形、居中圆柱或椭圆柱，以及有明确端口宽度的受支持平面器件。曲面需要共同挤出轴，带状器件须同向扫描。旧像素模板与孔阵列请使用常规网格。",
          "Use straight guides, boxes, GDS polygons, centered circular or elliptical cylinders, or supported planar devices with explicit port widths. Align extrusion axes and strip scan directions. Use a regular grid for pixel templates and hole arrays.")}</p>
        <p class="help">${T("共形改变介质系数，格距与格数不变。材料占用图只显示格心分类。请在模式截面检查分量系数，并加密网格复核。",
          "Conformal treatment changes material coefficients at fixed grid spacing and size. The mask shows cell-center occupancy. Inspect the normal component in a mode section and check mesh convergence.")}</p></details>`;
    }
    html+=phaseFitFields(o);
    html+=meta(T("PML 有效厚度","Allowed PML"),"0–"+format(pmlLimit()*config.spacing_nm)+" nm · "+pmlLimit()+" "+t("层"));
    html+=`<div class="note">${dimensionsNote(o)}</div>`;
  }
  if(o.type==="line"&&o.profile!=="mode")html+=`<p class="help">${T("仅一个方向的尺寸可大于 1。","Exactly one extent must exceed one cell.")}</p>`;
  $("fields").innerHTML=html;
}
function cells(shape=config.shape){return shape.reduce((a,b)=>a*b,1).toLocaleString("en-US")}
function showStats(){
  const shape=$("model").hidden?report?.shape:graph.refinement?.shape||config?.shape;
  $("stats").textContent=shape?shape.join(" × ")+"　·　"+cells(shape)+T(" 个格点"," cells"):"";
}
// Physical targets stay separate from the integer mesh used by the solver.
// The server owns the reference geometry, Courant step and rounding policy.
let meshReport=null,meshing=false;
const meshField=key=>["spacing_nm","pml_nm","duration_fs"].includes(key);
const meshValue=key=>key==="spacing_nm"?config.spacing_nm:
  meshReport?.[key]??(key==="pml_nm"?config.pml*config.spacing_nm:null);
const meshNumber=n=>Number(n.toPrecision(8));
function meshSummary(r){
  if(!r)return "";
  const dim=values=>values.filter((_,i)=>config.shape[i]>1).map(n=>meshNumber(n/1000)).join(" × ")+" µm";
  const summary=dim(r.actual_shape_nm);
  const notes=(r.notes||[]).map(n=>`<p>${esc(T(n.zh,n.en))}</p>`).join("");
  const delta=(actual,target,unit)=>{
    const d=actual-target;
    return (Math.abs(d)<1e-10?0:meshNumber(d))+" "+unit;
  };
  const details=[
    [T("目标区域","Target region"),dim(r.shape_nm)],
    [T("实际区域","Meshed region"),summary],
    [T("PML 偏差","PML error"),delta(r.actual_pml_nm,r.pml_nm,"nm")],
    [T("时长偏差","Duration error"),delta(r.actual_duration_fs,r.duration_fs,"fs")],
    [T("末次采样 E / H","Last E / H samples"),meshNumber(r.last_e_fs)+" / "+meshNumber(r.last_h_fs)+" fs"]
  ];
  return `<summary>${T("实际区域","Meshed region")} ${summary}<span>${T("最大量化偏差","Max. rounding error")} ${meshNumber(r.max_error_nm)} nm</span>${notes?`<b>${T("查看提示","See notes")}</b>`:""}</summary>
    <div class="mesh-info">${details.map(([l,v])=>meta(l,v)).join("")}</div>
    <p>${T("更改步长时保留目标物理尺寸和时长，按新网格重新取整。输入框显示目标值，下方为实际值。仿真时长为步数乘以 Δt。","Cell size changes preserve target dimensions and duration. Inputs show targets, captions show the rounded mesh values. Duration equals steps × Δt.")}</p>${notes}`;
}
function updateMeshReport(r){
  meshReport=r;
  if(!r)return;
  for(const key of ["pml_nm","duration_fs"]){
    const node=$(key);
    if(node&&node!==document.activeElement){
      node.value=format(meshValue(key));node.disabled=false;
    }
  }
  const summary=$("mesh-report");
  if(summary)summary.innerHTML=meshSummary(r);
  const labels={
    "cell-count":(graph.refinement?graph.refinement.shape.join(" × ")+" · ":"")+cells(graph.refinement?.shape)+T(" 格"," cells"),
    "time-delta":"Δt = "+meshNumber(r.dt_fs)+" fs",
    "pml-actual":config.pml+" "+t("层")+" · "+meshNumber(r.actual_pml_nm)+" nm",
    "time-actual":config.steps+" "+t("步")+" · "+meshNumber(r.actual_duration_fs)+" fs"
  };
  for(const [id,text] of Object.entries(labels))if($(id))$(id).textContent=text;
  updatePmlLimit();
}
function renderSolver(){
  const back=Object.fromEntries(backends.map(b=>[b,backendNames[b]||b]));
  const target=(key,unit)=>input(key,meshValue(key)==null?"":format(meshValue(key)),unit);
  $("solver").innerHTML=`<div class="title"><h2>${icon("chip")}${t("求解设置")}</h2>${refinementButton()}<small id="estimate" role="status"></small></div>
    <div class="runbar"><label>${t("计算后端")}${choices("backend",config.backend,back)}<small id="cell-count"></small></label>
    <label>${localGrid(config)?T("基础网格步长","Base cell size"):t("网格步长")}${target("spacing_nm","nm")}<small id="time-delta"></small></label>
    <label>${t("PML 厚度")}${target("pml_nm","nm")}<small id="pml-actual"></small></label>
    <label>${T("仿真时长","Duration")}${target("duration_fs","fs")}<small id="time-actual"></small></label></div>
    <details id="mesh-report"></details>`;
  updateMeshReport(meshReport);
}
async function commitMesh(data){
  checkMirrorResponse(config,data);
  requireMesh(data.config,data.mesh);
  remeshModes(config,data.config);
  config=data.config;meshReport=data.report;dirty=true;demoKind="";
  graph.set(config,selection);
  renderSolver();renderTree();renderFields();
  await validate(data);
}
async function editMesh(key,value,node){
  const restore=()=>{node.value=meshValue(key)==null?"":format(meshValue(key))};
  if(meshing){restore();return}
  if(!Number.isFinite(value)||value<0||value===0&&key!=="pml_nm"){
    restore();toast(T("请输入有效的物理量。","Enter a valid physical value."),true,true);return;
  }
  if(meshValue(key)!=null&&value===format(meshValue(key)))return;
  const before=invalid,version=++revision;
  meshing=true;invalid=T("正在重新划分网格","Rebuilding mesh");
  runButton();if(!inProgress(job))status(invalid,"busy");
  $("model").inert=true;
  $("save").disabled=true;
  try{
    const data=await api("/api/remesh",{config,spacing_nm:config.spacing_nm,[key]:value});
    if(version!==revision)return;
    await commitMesh(data);
  }catch(e){
    if(version!==revision)return;
    restore();invalid=before;
    if(!inProgress(job))status(invalid||t("就绪"),invalid?"bad":"");
    toast(e.message,true);
    // An edit made during initial validation interrupted that request.
    if(before)await validate();
  }finally{
    $("model").inert=false;
    $("save").disabled=false;
    meshing=false;runButton();
  }
}
let invalid="";
async function validate(prevalidated){
  const version=++revision;
  if(graph.refinement){graph.refinement=null;graph.draw()}
  refreshRecording(null);
  if($("phase-fit-summary"))$("phase-fit-summary").textContent="";
  if($("mirror-budget"))$("mirror-budget").innerHTML="";
  invalid=T("正在检查","Validating");runButton();
  const estimate=$("estimate");
  estimate.className="";estimate.textContent=invalid;
  showStats();updatePmlLimit();
  try{
    if(localGrid(config)&&!refinementAvailable)throw Error(T("当前服务不支持局部网格，请更新服务。","Update the server to use local refinement."));
    if(config.phase_fit&&!phaseFitSupport)throw Error(phaseFitIssue(config));
    if(!config.sources.length){
      if(config.objects.some(o=>o.gds)){
        await resolveMaterials(version);if(version!==revision)return;
        if(localGrid(config)){
          const data=prevalidated||await api("/api/validate",config);
          if(version!==revision)return;
          showRefinement(config,data);updateMeshReport(data.report);
        }
      }
      invalid=T("请先添加光源","Add a source to continue");
      estimate.textContent=invalid;
      if(!inProgress(job))status(invalid);
      measurementState();runButton();return;
    }
    const error=gridIssue(config);
    if(error)throw Error(error);
    await resolveMaterials(version);if(version!==revision)return;
    if(config.conformal&&!conformalSupport)throw Error(T("当前服务不支持共形界面。","This server does not support conformal interfaces."));
    if(config.conformal_tensor&&(config.shape[2]!==1||periodicY(config)))throw Error(T("XY 耦合不支持三维或周期边界。请改用对角近似。","XY coupling excludes 3D and periodic boundaries. Choose the diagonal approximation."));
    if(config.conformal&&Object.keys(config.symmetry||{}).length)throw Error(T("共形界面要求全域计算。请关闭镜像缩域。","Conformal interfaces require the full domain. Disable mirror symmetry."));
    if((config.yee_average||config.conformal)&&(config.background_k||config.objects.some(o=>o.k))){
      throw Error(T("界面平均与共形仅适用于无损介质。请在仿真区域中关闭 Yee 介质界面。","Averaging and conformal treatment require lossless media. Set Yee interfaces to Off in Simulation region."));
    }
    for(const source of config.sources){
      if(source.profile==="mode"&&!sourceGeometry(source).mode){
        throw Error(T("当前截面不支持导模，请检查光源尺寸和 PML 间距。","Check the modal source size and its distance from PML."));
      }
    }
    const data=prevalidated||await api("/api/validate",config);
    if(version!==revision)return;
    if(config.phase_fit&&!data.phase_fit)throw Error(T("服务未确认色散拟合，请重新校验。","Server did not confirm the dispersion fit. Validate the model again."));
    checkMirrorResponse(config,data);
    showRefinement(config,data);
    updateMeshReport(data.report);
    refreshRecording(data);
    if($("phase-fit-summary"))$("phase-fit-summary").innerHTML=phaseFitSummary(data.phase_fit);
    if($("mirror-budget"))$("mirror-budget").innerHTML=mirrorBudget(data);
    invalid="";
    const scratch=data.temporary_mib??data.recording?.temporary_mib;
    const budgets=[[T("预计内存","Estimated RAM"),data.estimated_mib],[T("结果文件","Results on disk"),data.output_mib]];
    if(scratch>0)budgets.push([T("临时磁盘","Scratch space"),scratch]);
    estimate.textContent=budgets.map(([label,n])=>`${label} ${n} MiB`).join("  ·  ");
  }catch(e){
    if(version!==revision)return;
    invalid=localizedError(e.message);estimate.className="bad";estimate.textContent=invalid;
    toast(invalid,true);
  }
  if(!inProgress(job))status(invalid||t("就绪"),invalid?"bad":"");
  measurementState();runButton();
}
function updateProjectWidth(){
  $("project").style.width=Math.max(84,Array.from($("project").value).reduce((n,c)=>n+(/[^\x00-\xff]/.test(c)?16:9),17))+"px";
}
async function confirmPmlMigration(c){
  if(!c.pml || c.pml_model==="matched" || (c.schema_version===2 && !("pml_model" in c)))return true;
  return confirmAction(T("迁移旧版吸收边界","Update historical absorbing boundaries"),
    T("新计算统一使用匹配 PML，反射和场分布可能与旧结果不同。原始项目和历史结果不变。",
      "New runs use matched PML. Reflections and fields may differ. The original file and saved results remain unchanged."),
    T("迁移并载入","Update and load"));
}
function loadModel(c,modified=false,kind=""){
  smDraft=null;
  if("pml_model" in c || !c.schema_version){
    c={...c,schema_version:2};
    delete c.pml_model;
  }
  resetSectionModes();
  demoKind=kind;meshReport=null;graph.display="outline";
  config=c;dirty=modified;closeGroups.clear();
  $("project").value=exampleName(c.name);updateProjectWidth();
  renderSolver();select(c.objects.length?"objects":"domain",0);graph.view(graph.flatView||"3D");validate();
}
function modified(){
  const hadExample=demoKind&&selection.list==="objects"&&selection.index===0;
  dirty=true;demoKind="";renderTree();graph.set(config,selection);validate();
  if(hadExample)renderFields();
}
function fieldChanged(event){
  if(event.target.dataset.ms)return changeModeSetting(event.target);
  if(event.target.dataset.analysis)return changeMeasurement(event.target);
  const el=event.target,key=el.dataset.field;if(!key)return;
  const solver=el.closest("#solver"),o=solver?config:selectedItem(),axis=el.dataset.axis;
  let value=el.type==="number"?el.valueAsNumber:el.value.trim();
  if(key==="symmetry"){
    const symmetry={...config.symmetry};
    if(+value)symmetry[axis]=+value;else delete symmetry[axis];
    if(Object.keys(symmetry).length)config.symmetry=symmetry;else delete config.symmetry;
    modified();renderFields();
    $("mirror-"+axis)?.focus({preventScroll:true});return;
  }
  if(solver&&meshField(key))return editMesh(key,value,el);
  if(key==="material"||key==="background_material"){
    changeMaterial(o,value);renderFields();modified();return;
  }
  if(key==="type"){
    if(demoKind&&!dirty&&selection.index===0){
      const control=value.startsWith("control:");
      const kind=control?value.slice(8):value,dim=modelDimension(config);
      const spacing=soiKinds.has(kind)&&soiKinds.has(demoKind)?config.spacing_nm:undefined;
      return openExample(kind,control,exampleDimensions[kind]?.includes(dim)?dim:undefined,spacing);
    }
    configureObject(o,value);renderFields();modified();return;
  }
  if((value===""||Number.isNaN(value))&&key!=="samples"){
    el.value=key==="param"?(o.params?.[el.dataset.key]??spec(o.type).params[el.dataset.key].default)*(el.dataset.key.endsWith("_cells")?scale():1):
      axis===undefined?o[key]:format((o[key][axis]+vectorOffset(o,key,axis))*scale());
    toast(T("数值或名称不能为空","Enter a value or name."),true);return;
  }
  if(key==="yee_average"){
    if(value==="tensor")o.conformal_tensor=true;else delete o.conformal_tensor;
    if(value==="conformal"||value==="tensor")o.conformal=true;else delete o.conformal;
    o.yee_average=value==="true"||!!o.conformal;
    renderFields();modified();return;
  }
  if(key==="phase_fit"){
    if(value==="true")o.phase_fit=true;else delete o.phase_fit;
    renderFields();modified();return;
  }
  if(key==="direction"){
    value=Number(value);
    if(!checkPlacement(o,{direction:value}))return;
  }
  if(key==="profile"){
    const direction=o.type==="line"&&value==="mode"?(o.profile==="mode"?o.direction:1):undefined;
    if(!checkPlacement(o,{profile:value,direction}))return;
    if(direction!==undefined)o.direction=direction;else delete o.direction;
  }
  if(key==="propagation"){
    const oriented={...o,position:[...o.position],size:[...o.size]};
    orientSource(oriented,+value);
    if(!checkPlacement(o,oriented))return;
    Object.assign(o,oriented);renderFields();modified();return;
  }
  if(axis!==undefined){
    const offset=vectorOffset(o,key,axis);
    const raw=value/scale()-offset,v=Math.round(raw);
    const min=key==="position"||key==="start"?0:key==="size"&&mirrorNodeSpan(o,axis)?2:1;
    const max=key==="shape"?Math.floor(MAX_GRID_CELLS/o.shape.reduce((n,w,i)=>i===+axis?n:n*w,1)):
      config.shape[axis];
    if(!Number.isSafeInteger(v)||Math.abs(raw-v)>1e-6||v<min||v>max){
      el.value=format((o[key][axis]+offset)*scale());
      const interval=o.position?sensorInterval(o,key,+axis):[min,max];
      const reason=key==="shape"&&v>max?T("网格数超过 3200 万。","Grid exceeds 32 million cells. "):"";
      toast(reason+"XYZ"[axis]+" "+T("有效范围","Valid range")+" "+rangeText(...interval,offset)+
        (nm?" · Δ "+config.spacing_nm+" nm":T("，仅限整数。"," (integers only).")),true);return;
    }
    if(key==="shape"||o.position&&(key==="position"||key==="size")){
      const vector=[...o[key]];vector[axis]=v;
      if(!checkPlacement(o,{[key]:vector})){
        el.value=format((o[key][axis]+offset)*scale());return;
      }
    }
    o[key][axis]=v;
  }else if(key==="param"){
    const p=el.dataset.key,schema=spec(o.type).params[p];
    const unit=p.endsWith("_cells")?scale():1;
    value/=unit;
    if(schema.step===1&&Math.abs(value-Math.round(value))<1e-6)value=Math.round(value);
    if(value<schema.min||value>schema.max||schema.step===1&&!Number.isInteger(value)){
      el.value=(o.params?.[p]??schema.default)*unit;
      toast(T("有效范围","Valid range")+" "+schema.min*unit+" – "+schema.max*unit+" · Δ "+format(schema.step*unit),true);return;
    }
    o.params??={};o.params[p]=value;
  }else if(key==="samples"){
    const samples=value.split(/[\s,，;；]+/).filter(Boolean).map(Number);
    if(!samples.length||samples.some(v=>!Number.isFinite(v))||samples.length>config.steps){
      el.value=o.samples.join(", ");toast(T("采样数应为 1 至仿真步数之间","Enter between one sample and the number of time steps."),true);return;
    }
    o.samples=samples;
  }else{
    o[key]=value;
  }
  for(const src of config.sources){
    const geometry=sourceGeometry(src);
    if(!geometry.allowed.includes("xyz".indexOf(src.polarization))){
      src.polarization="xyz"[geometry.allowed[0]];
      toast(T("已选用横向偏振","Selected transverse polarization")+" E"+src.polarization);
    }
  }
  modified();
  if(key==="param"||key==="wavelength_nm"||key==="direction"||key==="profile"||key==="shape"||key==="position"||key==="polarization"||key==="size"||key==="waveform"||key==="k"||key==="background_k")renderFields();
  else if(key==="n"||key==="background_n"){
    const menu=$(materialKeys(o)[0]);
    if(menu&&!o[materialKeys(o)[0]])menu.value=fixedMedium(o);
    const tmp=document.createElement("div");
    tmp.innerHTML=indexFields(o);
    if($("coefficients"))$("coefficients").textContent=tmp.querySelector("#coefficients").textContent;
  }
}
$("fields").onchange=$("solver").onchange=fieldChanged;
$("fields").onclick=event=>{
  if(event.target.closest("#sm-entry")?.id==="sm-entry")return openMatrix();
  if(selection.list==="modes")return modeFieldClick(event);
  if(event.target.closest("#mirror-recording")?.id==="mirror-recording"){select("analysis",0);return}
  const grid=event.target.closest("[data-soi-grid]")?.dataset?.soiGrid;
  if(grid&&soiKinds.has(demoKind)&&!dirty&&selection.list==="objects"&&selection.index===0)
    return openExample(demoKind,false,3,+grid);
  const pair=event.target.closest("[data-pair]")?.dataset?.pair;
  if(pair&&demoKind&&!dirty&&selection.list==="objects"&&selection.index===0)
    return openExample(demoKind.replace(/^control:/,""),demoKind.startsWith("control:"),+pair);
  const action=event.target.closest("[data-analysis-action]");
  if(action?.dataset?.analysisAction)return measurementAction(action);
  if(event.target.closest("#optics-wave")?.id==="optics-wave"){select("sources",0);return}
  const phase=event.target.closest("[data-phase]");
  if(phase){select("objects",+phase.dataset.phase);return}
  if(!event.target.closest("#expand-source"))return;
  const source=selectedItem(),{propagation}=sourceGeometry(source);
  const position=[...source.position],size=[...source.size];
  for(let i=0;i<3;i++)if(i!==propagation){
    position[i]=config.pml;size[i]=config.shape[i]-2*config.pml;
  }
  if(!checkPlacement(source,{position,size}))return;
  Object.assign(source,{position,size});renderFields();modified();
};
$("tree").onclick=async event=>{
  const b=event.target.closest("button");if(!b||!config)return;
  const {list,group,index,remove}=b.dataset;
  if(list)select(list,+index);
  if(group){if(closeGroups.has(group))closeGroups.delete(group);else closeGroups.add(group);renderTree()}
  if(remove){
    const name=config[remove][index].name;
    if(await confirmAction(T("删除对象","Delete item"),T(`将从当前模型移除「${name}」。`,`Remove “${name}” from this model?`),T("删除","Delete"))){
      if(!removeMeasurementIndex(remove,+index))return;
      dropMeshItem(remove,+index);config[remove].splice(+index,1);select("domain",0);modified();
    }
  }
};
$("project").oninput=updateProjectWidth;
$("project").onchange=()=>{
  if(!config)return;
  config.name=$("project").value.trim()||config.name;$("project").value=config.name;dirty=true;validate();
};
$("units").onclick=e=>{
  const b=e.target.closest("button");if(!b||!config)return;
  nm=b.dataset.unit==="nm";
  $("units").querySelectorAll("button").forEach(el=>{
    el.classList.toggle("active",el===b);el.setAttribute("aria-pressed",el===b);
  });
  renderFields();
};
document.addEventListener("click",e=>{
  document.querySelectorAll(".popover").forEach(p=>{
    const trigger=p.querySelector("button"),popup=p.querySelector(".menu");
    popup.hidden=!trigger.contains(e.target)||!popup.hidden;
    trigger.setAttribute("aria-expanded",String(!popup.hidden));
  });
});
document.addEventListener("keydown",e=>{
  if(e.key==="Escape"){
    document.querySelectorAll(".popover .menu:not([hidden])").forEach(m=>{
      const trigger=m.previousElementSibling;
      m.hidden=true;trigger.setAttribute("aria-expanded","false");trigger.focus();
    });
    if($("viewport").classList.contains("wide"))$("expand").click();
  }
  if(e.key==="Enter"&&e.target.tagName==="INPUT")e.target.blur();
});
$("views").onclick=e=>{const view=e.target.closest("button")?.dataset.view;if(view)graph.view(view)};
for(const key of ["tags","grid","pml"]){
  $(key+"-toggle").onclick=event=>{
    graph.flags[key]=!graph.flags[key];
    event.currentTarget.setAttribute("aria-pressed",graph.flags[key]);graph.draw();
  };
}
$("zoom-in").onclick=()=>graph.zoomBy(1.25);
$("zoom-out").onclick=()=>graph.zoomBy(.8);
$("fit").onclick=()=>graph.fit();
$("expand").onclick=()=>{
  const expanded=$("viewport").classList.toggle("wide");
  $("expand").setAttribute("aria-pressed",expanded);$("expand").title=t(expanded?"退出展开 (Esc)":"展开视口");
  $("expand").setAttribute("aria-label",$("expand").title);
};
$("open").onclick=()=>$("file").click();
$("file").onchange=async()=>{
  const file=$("file").files[0];$("file").value="";if(!file)return;
  try{
    if(file.size>262144)throw new Error(T("项目文件不得超过 256 KiB","Project files must not exceed 256 KiB."));
    const doc=JSON.parse(await file.text());
    if(doc?.mode_project===1)return await importModeProject(doc);
    const result=await api("/api/validate",doc);
    checkMirrorResponse(doc,result);
    requireMesh(doc,result.mesh);
    if(!await confirmPmlMigration(doc))return;
    if(dirty&&!await confirmAction(T("导入项目","Import project"),T("当前未导出的修改将被替换。","Unsaved changes will be replaced."),t("导入")))return;
    loadModel(result.config);page("model");toast(T("已导入 ","Imported ")+exampleName(config.name));
  }catch(e){toast(e instanceof SyntaxError?T("无法解析 JSON 项目","Invalid project JSON"):e.message,true)}
};
$("save").onclick=async()=>{
  if(!config)return;
  try{
    if(modeActive())return await saveModeProject();
    const serialized=JSON.stringify(config);
    await api("/api/validate",JSON.parse(serialized));
    download(new Blob([serialized],{type:"application/json"}),config.name+".json");
    dirty=JSON.stringify(config)!==serialized;
  }catch(e){toast(e.message,true)}
};
function runButton(){
  const active=inProgress(job),b=$("run");
  if(modeView.visible)updateModeStatus();
  b.disabled=modeView.busy||meshing||pending||cancelling||!config||(!active&&!!invalid);
  b.classList.toggle("stop",!!active);
  b.innerHTML=icon(active?"stop":"play")+t(cancelling?"取消中":active?"取消仿真":pending?"正在提交":"运行仿真");
}
const jobPath=id=>"/api/jobs/"+encodeURIComponent(id);
function updateJob(record){
  clearTimeout(pollTimer);job=record;const active=inProgress(job);
  const frac=Math.max(0,Math.min(100,100*record.step/record.steps));
  $("progress").hidden=!active;$("progress").value=frac;
  const incident=record.kind==="smatrix"?smProgress(record)+" · ":"";
  const msg=t(states[record.status])+"　"+incident+record.step+" / "+record.steps+T(" 步　"," steps　")+Number(record.elapsed_s).toFixed(1)+" s";
  status(msg,active?(record.status==="paused"?"wait":"busy"):record.status==="failed"?"bad":"");
  if(active){
    pollTimer=setTimeout(poll,480);
    if(!$("results").hidden&&shownId===record.id){
      const msgNode=$("running-message");if(msgNode)msgNode.textContent=msg;
    }
  }else{
    cancelling=false;
    if(record.status==="failed")toast(localizedError(record.error,record.error_en)||t("运行失败"),true);
    if(record.status==="completed"&&$("results").hidden)toast(record.kind==="smatrix"?
      T("端口扫描完成，可在「结果」查看 S 参数","Sweep complete. Open Results for S-parameters."):
      T("仿真完成，可在「结果」查看场分布","Simulation complete. Open Results to inspect the fields."));
    if(!$("results").hidden)refreshHistory(record.id);
  }
  runButton();
}
async function poll(){
  try{
    const id=job.id,record=await api(jobPath(id));
    if(job.id===id&&inProgress(job))updateJob(record);
  }catch(e){status(t("连接中断，正在重试"),"wait");pollTimer=setTimeout(poll,2000)}
}
$("run").onclick=async()=>{
  if(pending||cancelling||modeView.busy||meshing||(!inProgress(job)&&(!config||invalid)))return;
  pending=true;runButton();
  try{
    if(inProgress(job)){
      const id=job.id;cancelling=true;
      const latest=await api(jobPath(id)+"/cancel",{});
      if(job.id===id&&inProgress(job))updateJob(latest);
    }else{
      const version=revision;
      const next=await submitSolver("/api/run",config,"FDTD · "+exampleName(config.name),
        ()=>version===revision&&!inProgress(job));
      if(!next)return;
      shownId=next.id;report=null;updateJob(next);
      if(!$("results").hidden)refreshHistory(next.id);
    }
  }catch(e){cancelling=false;toast(e.message,true)}
  finally{pending=false;runButton()}
};
function page(name){
  if(name!=="results"&&!$("results").hidden){requestSeq++;invalidatePlot()}
  $("model").hidden=name!=="model";$("results").hidden=name!=="results";
  modeHeader();
  for(const key of ["model","results"]){
    const tab=$(key+"-tab");
    tab.classList.toggle("current",name===key);
    tab.setAttribute("aria-current",name===key?"page":"false");
  }
  $("hint").hidden=name!=="model";
  showStats();
  if(name==="results")refreshHistory(shownId);else graph.draw();
}
$("model-tab").onclick=()=>page("model");
$("results-tab").onclick=()=>page("results");
$("refresh").onclick=()=>refreshHistory(shownId);
function outputMessage(title,detail){
  invalidatePlot();
  $("analysis-bar").hidden=$("analysis-notice").hidden=true;
  $("output").innerHTML=`<div class="empty">${icon("chart")}<h2>${esc(title)}</h2><p id="running-message">${esc(detail)}</p></div>`;
}
function listHistory(){
  $("history").innerHTML=historyList.map(r=>{
    const date=new Date(r.created*1000).toLocaleString(T("zh-CN","en-GB"),{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false});
    return `<button data-job="${esc(r.id)}" class="job ${r.id===shownId?"active":""}" aria-pressed="${r.id===shownId}">
      <span title="${esc(exampleName(r.name))}">${esc(exampleName(r.name))}</span><div class="meta">${date}<b data-state="${esc(r.status)}">${t(states[r.status])}</b></div></button>`;
  }).join("");
}
async function refreshHistory(preferred){
  try{
    historyList=(await api("/api/jobs")).jobs;
    const active=historyList.find(inProgress);
    if(active&&!inProgress(job))updateJob(active);
    if(!historyList.length){
      $("history").innerHTML="";$("details").innerHTML="";
      $("run-heading").hidden=true;
      outputMessage(T("暂无仿真结果","No results yet"),T("在建模页确认参数后运行仿真。","Check your model and run a simulation."));return;
    }
    await openResult(historyList.find(r=>r.id===preferred)?.id||historyList[0].id);
  }catch(e){$("run-heading").hidden=true;outputMessage(T("读取记录失败","Cannot open run history"),e.message)}
}
$("history").onclick=e=>{
  const item=e.target.closest("[data-job]");if(item)openResult(item.dataset.job);
};
$("restore").onclick=()=>restoreRun(false);
$("details").onclick=e=>{
  if(e.target.closest("#ring-spectrum"))return restoreRun(true);
};
async function restoreRun(spectrum){
  const id=shownId,seq=requestSeq;
  const current=()=>id&&id===shownId&&seq===requestSeq&&!$("results").hidden&&
    !$("run-heading").hidden&&$("restore").value===id;
  if(!current())return;
  try{
    const saved=await api(jobPath(id)+"/config");
    const ports=historyList.find(j=>j.id===id)?.kind==="smatrix"?await api(jobPath(id)+"/ports"):null;
    if(!current()||!await confirmPmlMigration(saved)||!current())return;
    if(dirty&&!await confirmAction(T("载入历史模型","Load saved model"),T("当前未导出的修改将被替换。","Unsaved changes will be replaced."),T("载入","Load")))return;
    if(!current())return;
    if(spectrum){
      if(saved.optical!=="ring"||!saved.sources[0])return;
      saved.sources[0].waveform="gaussian";
    }
    loadModel(saved,!!spectrum);page("model");
    if(ports){
      smDraft=ports;smWave=ports.samples===1?"continuous":"gaussian";
      smGrid=smGridKey(config);smDurationFs=smInitialDuration(config);
      return openMatrix();
    }
    if(spectrum){
      select("analysis",0);
      toast(T("已切换到高斯脉冲。核对资源后运行新任务，历史记录不变。","Gaussian pulse selected. Check resources before starting a new run. The original run is unchanged."));
    }
  }catch(err){if(current())toast(err.message,true)}
}
async function openResult(id){
  const r=historyList.find(j=>j.id===id);if(!r)return;
  const same=report&&shownId===id;
  const seq=++requestSeq;shownId=id;listHistory();
  if(!same)report=null;
  showStats();
  $("run-name").textContent=$("run-name").title=exampleName(r.name);
  $("restore").value=id;
  $("run-heading").hidden=false;
  const info=meta("计算后端",backendNames[r.backend]||r.backend)+meta("仿真步数",r.steps)+meta("用时",Number(r.elapsed_s).toFixed(2)+" s");
  $("details").innerHTML=info;
  if(r.status!=="completed"){
    outputMessage(t(states[r.status]),localizedError(r.error,r.error_en)||(inProgress(r)?r.step+" / "+r.steps+T(" 步"," steps"):T("未生成完整结果","No complete result is available.")));return;
  }
  outputMessage(T("正在读取结果","Loading results…"),"");
  try{
    const data=await api(jobPath(id)+"/result");
    if(seq!==requestSeq)return;
    report=data;showStats();
    if(r.kind==="smatrix")return showMatrix(data,id,info);
    const skip=report.shape.indexOf(1);
    const plane=skip===0?"yz":skip===1?"xz":"xy";
    if(!same){
      colorScale="linear";chosenComponent=null;
      initialChart(plane);
    }
    const model=modelLabel(data.config);
    const launch=data.config.sources.map(source=>{
      const axis=directionLabel(source,data.shape,data.config.pml);
      return meta(T("源","Source")+" · "+source.name,[sourceProfile(source),temporalProfile(source),"E"+source.polarization,axis].filter(Boolean).join(" · "));
    }).join("");
    const average=phaseFitResult(data.config)+meta(T("Yee 介质界面","Yee interfaces"),interfaceLabel(data.config))+
      (data.tensor_info?meta(T("斜界面格数","Tilted cells"),data.tensor_info.tilted_cells)+
       meta(T("非零耦合对","Coupled pairs"),data.tensor_info.coupled_pairs)+
       meta(T("受限幅的耦合对","Limited pairs"),data.tensor_info.limited_pairs):"");
    const mirrors=mirrorLabel(data.config);
    const symmetry=mirrors?meta(T("镜像对称","Mirror symmetry"),mirrors+" · "+T("全域结果","Full-domain results"))+
      (data.symmetry_info?mirrorGrid(data.symmetry_info):""):"";
    const edges=data.config._mesh_edges_nm;
    const spacing=edges?meta(T("基础步长","Base step"),data.spacing_nm+" nm")+localAxes(data.config).map(i=>{
      let lo=Infinity,hi=0;
      for(let j=1;j<edges[i].length;j++){
        const h=edges[i][j]-edges[i][j-1];lo=Math.min(lo,h);hi=Math.max(hi,h);
      }
      return meta("Δ"+"xyz"[i],meshNumber(lo)+" – "+meshNumber(hi)+" nm");
    }).join(""):meta("步长",data.spacing_nm+" nm");
    $("details").innerHTML=meta(T("任务编号","Run ID"),id.slice(0,12))+info+launch+average+symmetry+meta(T("模型","Model"),model)+meta(mirrors?T("全域网格","Full grid"):"网格",data.shape.join(" × "))+spacing+
      '<div id="result-summary"></div>'+
      meta("物理尺寸",edges?localAxes(data.config).map(i=>meshNumber(edges[i].at(-1)/1000)).join(" × ")+" µm":physicalDimensions(data.shape.filter(n=>n!==1),data.spacing_nm))+
      meta("模拟时长",meshNumber(data.dt_s*data.steps*1e15)+" fs · "+data.steps+" "+t("步"))+
      meta("Δt",meshNumber(data.dt_s*1e15)+" fs")+
      (Number.isInteger(data.config?.pml)?meta("PML 厚度",format(data.config.pml*data.spacing_nm)+" nm · "+data.config.pml+" "+t("层")):"")+
      pmlRanges(data.config)+
      `<p class="help">${edges?T("非均匀网格以模型低端为原点。分量坐标使用实际 Yee 位置，模长取同索引分量并标在格心，未做交错插值。","Nonuniform coordinates start at the lower face. Components use Yee locations. Magnitudes combine same-index samples at cell centers without staggered interpolation."):mirrors?
        T("场图以首格为零点。建模时镜像轴上的单格切向 E 激励位于 iΔ，其他单格采样位于单元中心。Yee 交错分量未插值。",
          "Field plots start at the first cell. On mirror axes a single tangential E source node lies at iΔ. Other point samples use cell centers. Yee components are not interpolated."):
        T("原始场图以首格为零点。模型以外边界为零点，单格采样置于单元中心。Yee 交错分量未插值。","Raw field plots start at the first cell. Models start at the outer face, with point samples at cell centers. Staggered Yee components are not interpolated.")}</p>`;
    await loadRecipes(id,seq,same);
  }catch(e){if(seq===requestSeq)outputMessage(T("结果读取失败","Cannot load results"),e.message)}
}
const normal=plane=>({xy:2,xz:1,yz:0})[plane];
function probeSlice(plane){
  if(report.shape.includes(1))return null;
  const axis=normal(plane),n=report.shape[axis];
  const pad=report.config?.shape?axisPml(report.config,axis)||0:0;
  const probes=report.config?.detectors??report.detectors??[];
  const indices=new Set();
  for(const probe of probes){
    const i=probe.position?.[axis];
    if((probe.size?.[axis]??1)===1&&Number.isInteger(i)&&i>=pad&&i<n-pad)indices.add(i);
  }
  return indices.size===1?indices.values().next().value:null;
}
function defaultSlice(plane){
  return probeSlice(plane)??meshCenter(report,normal(plane));
}
function opticsSummary(data){
  if(!data)return "";
  if(data.x_unit)return meta(data.kind==="phase"?T("主频和相位","Peak frequency and phase"):T("峰值","Peak"),meshNumber(data.peak_x)+" "+data.x_unit+" · "+meshNumber(data.peak_y)+" "+data.y_unit)+
    (data.bin_thz?meta(T("频率间隔","Bin spacing"),meshNumber(data.bin_thz)+" THz"):"");
  if(["fwg","focus"].includes(data.kind)){
    return [[T("轴上峰值位置","Axial peak"),data.peak_nm],[T("测量平面","Measurement plane"),data.plane_nm],
      [T("焦斑半高全宽","Spot FWHM"),data.width_nm],[T("参考半高全宽","Reference FWHM"),data.reference_width_nm]]
      .filter(([,v])=>Number.isFinite(v)).map(([k,v])=>meta(k,meshNumber(v)+" nm")).join("");
  }
  const wl=data.wavelength_nm;
  if(!wl?.length)return "";
  const id=wl.reduce((best,n,i)=>Math.abs(n-data.center_nm)<Math.abs(wl[best]-data.center_nm)?i:best,0);
  const labels=data.kind==="ports"?{T:T("总输出 T","Output T"),R:T("反射 R","Reflection R")}:data.kind==="ring"?
    {T:T("直通 T","Through T"),D:T("下载 D","Drop D"),R:T("反射 R","Reflection R"),add:T("上路端","Add port")}:
    {R:T("反射率 R","Reflectance R"),T:T("透射率 T","Transmittance T")};
  const power=Object.entries(labels).filter(([key])=>Number.isFinite(data[key]?.[id]))
    .map(([key,label])=>meta(label,Number((data[key][id]*100).toPrecision(5))+"%")).join("");
  const ports=(data.ports||[]).map((values,i)=>Number.isFinite(values[id])?
    meta((data.labels?.[i]||T("输出","Output")+" "+(i+1))+(data.directions?.[i]<0?" −X":" +X"),
      Number((values[id]*100).toPrecision(5))+"%"):"").join("");
  const check=Number.isFinite(data.max_window_delta)?
    meta(T("时间窗最大差","Max. window Δ"),meshNumber(data.max_window_delta)):"";
  const balance=Number.isFinite(data.max_balance_error)?
    meta(T("最大能量闭合误差","Max. balance error"),meshNumber(data.max_balance_error)):"";
  const spectrum=["ring","ports"].includes(data.kind)&&wl.length>1?
    portSpectrum(data.center_nm,report.dt_s*report.steps*1e15,wl):"";
  const rerun=report.config?.optical==="ring"&&report.config.sources?.[0]?.waveform==="continuous"?
    `<button type="button" class="tint" id="ring-spectrum">${T("设为宽带测谱并载入","Load for broadband run")}</button>`:"";
  return meta(T("测量波长","Wavelength"),meshNumber(wl[id])+" nm")+power+ports+check+balance+spectrum+rerun;
}
function resultName(kind){
  if(kind==="optics"){
    if(report.optics.x_unit)return T("分析 · ","Saved · ")+recipeNames()[report.optics.kind];
    if(["fwg","focus"].includes(report.optics.kind))return T("聚焦曲线","Focal profile");
    if(["ring","ports"].includes(report.optics.kind))return report.optics.waveform==="continuous"?T("端口功率","Port powers"):T("端口光谱","Port spectra");
    return report.optics.waveform==="continuous"?T("反射率与透射率","R & T"):T("反射透射谱","R & T spectra");
  }
  return kind==="spectrum"?T("幅度谱","Amplitude"):kind==="trace"?t("时域信号"):t("场分布");
}
function volumeRing(c){
  return c?.shape?.every(n=>n>1)&&c.objects?.some(o=>o.type==="ring");
}
function initialChart(plane){
  chart={kind:report.optics?"optics":"field",component:sourceComponent(),plane,index:defaultSlice(plane),detector:0};
  // A broadband pulse may have left the device by the final timestep.
  if(!report.optics&&volumeRing(report.config)&&report.config.sources[0]?.waveform==="gaussian"&&report.detectors.length){
    chart.kind="trace";
    chart.detector=Math.max(0,report.detectors.findIndex(d=>d.type==="point"));
    initialChannel();
  }
}
function chartHelp(){
  if(volumeRing(report.config)&&chart.kind!=="optics")
    return T("三维微环可查看瞬态信号，场图只显示末帧。请用二维微环测量归一化四端口光谱。","Inspect transient signals in 3D. Field maps show the final frame only. Use the 2D ring for normalized four-port spectra.");
  if(chart.kind==="spectrum"){
    if(report.config?.optical==="ring")return T("这里显示探测器的场振幅谱。归一化端口光谱需要高斯脉冲，请查看「端口光谱」。","This is a detector field-amplitude spectrum. For normalized port spectra, use a Gaussian pulse and view Port spectra.");
    return T("探测器的单边振幅谱采用 Hann 窗。反射率和透射率需使用参考场归一化。","One-sided detector amplitudes use a Hann window. Reflectance and transmittance require a reference field.");
  }
  if(chart.kind!=="optics")return "";
  const data=report.optics;
  if(data.x_unit)return recipeHelp(data.kind);
  if(["fwg","focus"].includes(data.kind))return T("轴上 |Ey|² 以参考模型的轴上峰值归一化。","On-axis |Ey|² is normalized to the reference peak on axis.");
  const unit=data.waveform==="continuous"?T("连续波 · 单波长","Continuous wave · One wavelength"):T("高斯脉冲 · 宽带","Gaussian pulse · Broadband");
  const caution=data.max_window_delta>.01?T("端口功率未稳定，请延长仿真时长。","Port powers have not stabilized. Extend the simulation. "):"";
  if(data.kind==="ports")return caution+unit+T(" · 各端口的出射基模功率除以输入线前向基模功率。T 为所选输出之和，R 为输入端反射。"," · Port powers are normalized to the incident fundamental mode. T sums the selected outputs. R is input reflection.");
  if(data.kind==="ring"){
    const note=data.waveform==="gaussian"?T(" 分辨率受仿真时长限制。"," Spectral resolution is limited by duration."):"";
    return caution+unit+T(" · 直通 T、下载 D、反射 R 均以入射导模功率归一化。"," · Through T, drop D and reflection R are normalized to incident modal power.")+note;
  }
  const unstable=data.stable===false||data.max_window_delta>.01||data.max_balance_error>.01;
  const warning=unstable?T("反射透射测量尚未收敛，请延长仿真时间并检查能量闭合。","R/T has not converged. Extend the run and check energy balance. "):"";
  return warning+unit+T(" · 反射率 R 与透射率 T 按参考入射功率归一化。"," · R and T are normalized to reference incident power.");
}
function sourceComponent(){
  // Preserve the original opening view of saved one-channel runs.
  if(!report.detectors.some(d=>d.components?.length)){
    const legacy=report.detectors.find(d=>report.components.includes(d.component));
    if(legacy)return legacy.component;
  }
  const source=report.config?.sources?.[0]||report.sources?.[0];
  const preferred="E"+(source?.polarization||"z");
  return report.components.includes(preferred)?preferred:report.components[0];
}
function initialChannel(){
  const probe=chart.kind==="field"?null:report.detectors[chart.detector];
  const available=probe?(probe.components||[probe.component]):report.components;
  if(chosenComponent&&available.includes(chosenComponent)){
    chart.component=chosenComponent;return;
  }
  const primary=sourceComponent();
  chart.component=primary;
  if(!probe)return;
  if(!probe.components?.length){chart.component=probe.component;return}
  if(probe.type==="current"&&available.includes("I")){chart.component="I";return}
  // The in-ring taps are point probes, so their local transverse component
  // cannot be inferred from the normal of a detector aperture.
  if(volumeRing(report.config)&&
     (!probe.size||probe.size.every(n=>n===1))&&available.includes(probe.component)){
    chart.component=probe.component;return;
  }
  // A transverse receiver after a bend can have a different normal from
  // the source. Ignore stale defaults on straight guides after a change of E.
  const normals=[0,1,2].filter(i=>report.shape[i]>1&&probe.size?.[i]===1);
  if(normals.length===1&&primary==="E"+"xyz"[normals[0]]&&available.includes(probe.component)){
    chart.component=probe.component;
  }
}
function componentControl(){
  // Old archives have one recorded component per detector. Keep that
  // restriction local to traces. Full field snapshots always use their own list.
  const probe=chart.kind==="field"?null:report.detectors[chart.detector];
  const values=probe?(probe.components?.length?probe.components:[probe.component]):report.components;
  if(!values.includes(chart.component)){
    chart.component=[probe?.component,sourceComponent(),values[0]].find(v=>values.includes(v));
  }
  const options=Object.fromEntries(values.map(v=>[v,v==="E"||v==="H"?"|"+v+"|":v==="I"?"Iᶻ":v]));
  if(probe&&values.length===1)return meta(T("已记录分量","Recorded channel"),options[values[0]]);
  const title=T("分量 / 模长","Component / magnitude");
  return `<label>${title}${choices("component",chart.component,options)}</label>`;
}
function sliceInfo(){
  // Raw plots and CSV use the first sample as origin. Use the archived
  // mesh, never the editable project's cell size or cell-centre offset.
  const axis=normal(chart.plane),letter="XYZ"[axis],max=report.shape[axis]-1;
  const dx=report.spacing_nm??report.config.spacing_nm;
  const edges=report.config?._mesh_edges_nm?.[axis];
  const nm=edges?sampleNm(edges,chart.index,chart.component,axis):chart.index*dx;
  const position=letter.toLowerCase()+" = "+meshNumber(nm/1000)+" µm";
  const pad=report.config?.shape?axisPml(report.config,axis)||0:0;
  const inPml=chart.index<pad||chart.index>max-pad;
  const probe=probeSlice(chart.plane);
  const label=chart.index===probe?T("默认探测器层","Default probe slice"):
    probe===null&&chart.index===meshCenter(report,axis)?T("默认中心层","Default center slice"):"";
  const layer=T("模型单元","Model cell")+" "+cellInterval(chart.index,chart.index+1,dx,edges);
  const boundary=pad?letter+" "+T("非 PML 区间","non-PML")+" "+cellInterval(pad,max+1-pad,dx,edges):"";
  const context=[label,inPml?T("此层位于 PML 内","Slice inside PML"):"",layer,boundary].filter(Boolean).join(" · ");
  const description=T("格点","index")+" "+chart.index+" / "+max+" · "+context+" · "+position;
  return {letter,max,position,description,context,inPml};
}
function sliceControls(){
  const {letter,max,position,description,context,inPml}=sliceInfo();
  const label=letter+" "+T("格点","index");
  const bounds=`min="0" max="${max}" step="1" value="${chart.index}"`;
  return `<div class="slice-controls">
    <label>${t("截面")}${choices("plane",chart.plane,{xy:"XY",xz:"XZ",yz:"YZ"})}</label>
    <label>${label}<input id="index" data-field="index" type="number" ${bounds} required></label>
    <div class="slice-track"><span>0</span><input id="slice-range" type="range" data-field="index"
      aria-label="${label}" aria-valuetext="${description}" ${bounds}><span>${max}</span></div>
    <output id="slice-position" for="index slice-range" aria-live="off">${position}</output>
    <small id="slice-context" class="${inPml?"in-pml":""}">${context}</small>
  </div>`;
}
function updateSlice(input,commit){
  if(!report||chart.kind!=="field")return;
  const index=Number(input.value);
  if(input.value===""||!Number.isInteger(index)||index<0||index>=report.shape[normal(chart.plane)]){
    if(commit){
      input.value=chart.index;
      toast(T("切片超出网格范围","Slice index is out of range."),true);
    }
    return;
  }
  if(chart.index===index)return;
  chart.index=index;
  const {position,description,context,inPml}=sliceInfo();
  const range=$("slice-range");
  if(input===range)$("index").value=index;
  else range.value=index;
  range.setAttribute("aria-valuetext",description);
  $("slice-position").textContent=position;
  const note=$("slice-context");
  if(note){note.textContent=context;note.classList.toggle("in-pml",inPml)}
  plot(true);
}
function controls(){
  const field=chart.kind==="field";
  const optics=chart.kind==="optics";
  const menu=(report.optics?["optics","field","trace","spectrum"]:["field","trace","spectrum"]).map(key=>
    `<button data-kind="${key}" class="${key===chart.kind?"active":""}" aria-pressed="${key===chart.kind}" ${["trace","spectrum"].includes(key)&&!report.detectors.length?"disabled":""}>${resultName(key)}</button>`).join("");
  const detector=Object.fromEntries(report.detectors.map((d,i)=>[i,d.name]));
  const multi=!optics&&report.detectors.length>1&&report.detectors.length<=6;
  const toggle=field&&report.detectors.length>0?`<button id="show-ports" class="${showPorts?"tint":""}" aria-pressed="${showPorts}" title="${T("标记探测器位置","Mark probe positions")}">${icon("target")}${T("端口","Ports")}</button>`:"";
  const ports=multi?`<div class="segments ports" aria-label="${T("端口时域与频谱","Port traces and spectra")}">`+
    Object.entries(detector).map(([key,name])=>{
      const active=!field&&+key===chart.detector;
      const caption=(field?t("时域信号"):resultName(chart.kind))+" · "+name;
      return `<button data-port="${key}" class="${active?"active":""}" aria-pressed="${active}" title="${esc(caption)}">${esc(name)}</button>`;
    }).join("")+"</div>":"";
  const planeControls=field&&!report.shape.includes(1)?sliceControls():"";
  const scaleMenu=field?`<label title="${T("asinh 增强弱信号，色标刻度和数据导出均使用原值。","asinh enhances weak signals. Ticks and exported data retain the original values.")}">${T("色标","Color scale")}${choices("scale",colorScale,{linear:T("线性","Linear"),asinh:"asinh"})}</label>`:"";
  const fields=optics?"":componentControl()+scaleMenu+(field||multi?"":
    `<label>${t("探测器")}${choices("detector",chart.detector,detector)}</label>`);
  const formats=T({png:"PNG 图片",svg:"SVG 矢量图",pdf:"PDF 文档",csv:"CSV 当前数据",npz:"NPZ 全部数据"},
    {png:"PNG image",svg:"SVG graphic",pdf:"PDF document",csv:"CSV selection",npz:"NPZ full data"});
  $("output").innerHTML=`<div class="result-toolbar"><div class="segments">${menu}</div>
    <div class="popover"><button class="tint" id="export" aria-expanded="false">${icon("download")}${t("导出结果")}</button>
    <div class="menu" hidden>${Object.entries(formats).map(([k,n])=>`<button data-format="${k}">${n}</button>`).join("")}</div></div>
    ${optics?"":`<div class="plot-settings">${fields}${toggle}${ports}</div>`}${planeControls}
    </div>${chartHelp()?`<div class="chart-help ${optics&&(report.optics?.stable===false||report.optics?.max_window_delta>.01||report.optics?.max_balance_error>.01)?"unsteady":""}">${chartHelp()}</div>`:""}<div class="figure" id="figure"></div>`;
}
function resultPath(fmt,save=false){
  const selection=chart.kind==="optics"?{kind:"optics"}:chart;
  const params=new URLSearchParams({...selection,lang:locale,format:fmt,dpi:save?200:150,download:save?1:0});
  if(chart.kind==="optics"&&book?.selected&&book.job===shownId){
    params.set("analysis",book.selected);params.set("revision",book.revision);
  }
  if(chart.kind==="field"&&fmt!=="csv"&&fmt!=="npz"){
    params.set("ports",showPorts?1:0);params.set("scale",colorScale);
  }
  return jobPath(shownId)+(["csv","npz"].includes(fmt)?"/export?":"/plot?")+params;
}
// Rendering holds the server's shared plotting lock. Keep at most one
// active request and one pending selection, even during a long drag.
let plotBusy=false,waitingPlot=null,plotTimer=null;
function invalidatePlot(){
  plotRevision++;
  clearTimeout(plotTimer);plotTimer=null;waitingPlot=null;
}
function plot(defer=false){
  invalidatePlot();
  const figure=$("figure");
  const message=T("正在绘图…","Rendering…");
  figure.setAttribute("aria-busy","true");
  figure.dataset.wait=message;
  if(!figure.querySelector("img"))figure.textContent=message;
  waitingPlot={figure,n:plotRevision,url:resultPath("svg")};
  if(defer)plotTimer=setTimeout(()=>{plotTimer=null;drawLatestPlot()},110);
  else return drawLatestPlot();
}
async function drawLatestPlot(){
  if(plotBusy||plotTimer!==null||!waitingPlot)return;
  const {figure,n,url}=waitingPlot;
  waitingPlot=null;plotBusy=true;
  try{
    const blob=await api(url,undefined,true);
    if(n!==plotRevision)return;
    if(figureUrl)URL.revokeObjectURL(figureUrl);
    const img=new Image();
    img.alt=resultName(chart.kind);
    if(chart.kind==="field"&&!report.shape.includes(1))
      img.alt+=" · "+chart.component+" · "+chart.plane.toUpperCase()+" · "+sliceInfo().position;
    img.src=figureUrl=URL.createObjectURL(blob);
    enablePlotZoom(img,figure);
    figure.replaceChildren(img);
  }catch(e){
    if(n!==plotRevision)return;
    figure.classList.remove("zoom");
    figure.innerHTML=`<div class="empty"><p>${esc(e.message)}</p><button id="retry" class="tint">${T("重新绘制","Retry plot")}</button></div>`;
  }finally{
    if(n===plotRevision)figure.setAttribute("aria-busy","false");
    plotBusy=false;
    if(waitingPlot)drawLatestPlot();
  }
}
function enablePlotZoom(target,frame){
  target.tabIndex=0;target.setAttribute("role","button");
  const update=zoom=>{
    target.title=zoom?T("点击复位","Click to reset"):T("点击放大","Click to zoom in");
    target.setAttribute("aria-pressed",zoom);
  };
  update(!!frame.classList.contains?.("zoom"));
  target.onclick=()=>update(frame.classList.toggle("zoom"));
  target.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();target.click()}};
}
$("output").oninput=e=>{
  if(e.target.dataset.field==="index")updateSlice(e.target,false);
};
$("output").onchange=e=>{
  if(report?.kind==="smatrix")return smResultChange(e.target);
  const key=e.target.dataset.field;if(!key)return;
  const value=e.target.value;
  if(key==="scale"){colorScale=value;plot();return}
  if(key==="index")return updateSlice(e.target,true);
  chart[key]=key==="detector"?Number(value):value;
  if(key==="component")chosenComponent=value;
  if(key==="detector")initialChannel();
  if(key==="plane")chart.index=defaultSlice(value);
  if(key==="plane"||key==="detector")controls();
  if(key==="plane")$("plane")?.focus({preventScroll:true});
  plot();
};
$("output").onclick=async e=>{
  const button=e.target.closest("button");if(!button)return;
  if(report?.kind==="smatrix")return smResultButton(button);
  const {kind,format,port}=button.dataset;
  if(button.id==="show-ports"){showPorts=!showPorts;controls();plot();return}
  if(port!==undefined){
    chart.detector=Number(port);
    if(chart.kind==="field")chart.kind="trace";
    initialChannel();controls();plot();return;
  }
  if(kind){chart.kind=kind;if(kind!=="optics")initialChannel();controls();plot()}
  if(button.id==="retry")plot();
  if(format){
    if(format==="npz"){
      const a=document.createElement("a");a.href=jobPath(shownId)+"/download";a.download="";a.click();return;
    }
    const filename="photfdtd-"+chart.kind+"."+format;
    try{download(await api(resultPath(format,true),undefined,true),filename)}
    catch(err){toast(err.message,true)}
  }
};
async function boot(){
  try{
    const [initial,library]=await Promise.all([api("/api/config"),api("/api/materials")]);
    devices=initial.devices;materials=Array.isArray(library)?library:library.materials;
    mode3d=initial.mode3d||false;
    conformalSupport=initial.conformal===true;
    phaseFitSupport=initial.phase_fit===true;
    setupRefinement(initial.mesh_regions);
    mirrorSupport=initial.symmetry===true;
    qualified=new Set(initial.examples||[]);
    soiKinds=new Set(initial.soi||[]);
    exampleDimensions=initial.dimensions||{};
    controlKinds=new Set(initial.controls||[]);
    $("examples").disabled=!qualified.size&&!controlKinds.size&&!soiKinds.size;
    setupBlank();setupRecipes();setupModes();setupGds(initial.gds);setupMatrix(initial.smatrix);
    backends=initial.backends;loadModel(initial.config,false,"waveguide");
    const active=(await api("/api/jobs")).jobs.find(inProgress);
    if(active){shownId=active.id;updateJob(active)}
  }catch(e){status(t("无法连接本地服务"),"bad");toast(e.message,true)}
}
$("locale").onclick=()=>{
  locale=locale==="zh"?"en":"zh";
  try{localStorage.setItem("photfdtd.locale",locale)}catch{}
  translateStatic();$("message").hidden=true;
  if(!config)return;
  $("project").value=exampleName(config.name);updateProjectWidth();
  renderTree();renderFields();renderSolver();graph.set(config,selection);validate();
  if(inProgress(job))updateJob(job);
  if(!$("results").hidden)refreshHistory(shownId);
};
boot();
