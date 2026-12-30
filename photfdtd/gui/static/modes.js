"use strict";
// Modal windows are independent of the time-domain settings. Transverse
// extents follow XYZ with the normal removed, even for a one-cell axis.
const modeView={params:null,preview:null,busy:false,stopping:false,visible:false,
  ticket:0,plots:0,lookup:0,history:[],result:null,ordinal:0,compare:null,second:0,
  component:"|E|",part:"auto",screen:"model",error:"",previewKey:null};
const modeActive=()=>selection.list==="modes"&&!$("model").hidden;
const modeAxes=axis=>[0,1,2].filter(i=>"xyz"[i]!==axis);
const modeCopy=value=>JSON.parse(JSON.stringify(value));
const modeTreeText=()=>modeView.params?modePlaneLabel(config,modeView.params):
  config.shape.includes(1)?T("截线","Line"):T("截面","Plane");
function modePlaneLabel(c,p){
  return p.axis.toUpperCase()+" = "+(nm?format((p.position+.5)*c.spacing_nm)+" nm":p.position);
}
function defaultMode(c,axis){
  const src=c.sources.find(s=>s.profile==="mode")||c.sources[0];
  const normal=src?.size?c.shape.findIndex((n,i)=>n>1&&src.size[i]===1):-1;
  const i=axis?"xyz".indexOf(axis):normal>=0?normal:Math.max(0,c.shape.findIndex(n=>n>1));
  if(i===0&&soiKinds.has(demoKind)&&c===config){
    // Match soi.section(): the same 1.26 µm square at both resolutions.
    const dx=c.spacing_nm;
    return {axis:"x",position:src.position[0],start:[380/dx,1480/dx],size:[1260/dx,1260/dx],
      wavelength_nm:src.wavelength_nm,count:1,polarization:"y",boundary:"pec"};
  }
  const start=[],size=[];
  for(const j of modeAxes("xyz"[i])){
    const pad=axisPml(c,j);
    start.push(c.shape[j]-2*pad>=5?pad:0);
    size.push(c.shape[j]-2*start.at(-1));
  }
  if(size[0]*size[1]>16384&&i===normal&&src.profile==="mode"&&src.type==="plane"){
    modeAxes("xyz"[i]).forEach((j,k)=>{start[k]=src.position[j];size[k]=src.size[j]});
  }
  return {axis:"xyz"[i],position:i===normal?src.position[i]:Math.floor(c.shape[i]/2),start,size,
    wavelength_nm:src?.wavelength_nm||1550,count:2,polarization:"any",boundary:"pec"};
}
function modeVertices(c,p){
  const normal="xyz".indexOf(p.axis),axes=modeAxes(p.axis);
  const origin=c.shape.map(()=>.5);
  origin[normal]=p.position+.5;
  const active=[];
  axes.forEach((i,k)=>{
    if(c.shape[i]===1)return;
    origin[i]=p.start[k];active.push([i,p.size[k]]);
  });
  return (active.length===2?[[0,0],[1,0],[1,1],[0,1]]:[[0],[1]]).map(bits=>{
    const point=origin.slice();
    active.forEach(([i,n],k)=>{point[i]+=bits[k]*n});
    return point;
  });
}
function modeIssue(c,p){
  if(localGrid(c))return T("独立模式求解需要均匀网格，请先清除局部加密区段。","Standalone modes require a uniform mesh. Clear local refinement first.");
  if(c.conformal&&p.boundary!=="pec")return T("共形截面仅支持 PEC 横向边界。","Conformal sections require PEC transverse boundaries.");
  const i="xyz".indexOf(p.axis);
  if(c.shape.filter(n=>n>1).length<2||c.shape[i]===1)return T("至少需要两个有效坐标轴。","Two or more active axes are required.");
  if(!Number.isInteger(p.position)||p.position<0||p.position>=c.shape[i])
    return T("截面位置越界。","Section position outside the grid.");
  for(const [k,j] of modeAxes(p.axis).entries()){
    const a=p.start[k],n=p.size[k],max=c.shape[j];
    if(!Number.isInteger(a)||!Number.isInteger(n)||a<0||n<(max===1?1:5)||a+n>max)
      return "XYZ"[j]+T(" 范围须在网格内，有效轴至少 5 格。"," range must fit the grid, with ≥5 cells on active axes.");
  }
  if(p.size[0]*p.size[1]>16384)return T("截面超过 16,384 格。请缩小横向范围。","Section exceeds 16,384 cells. Reduce the transverse spans.");
  if(!Number.isInteger(p.count)||p.count<1||p.count>6||!(p.wavelength_nm>=100&&p.wavelength_nm<=100000))
    return T("模式数为 1–6 的整数，波长范围 100–100000 nm。","Use 1–6 modes and a wavelength of 100–100000 nm.");
  return "";
}
function modeSelect(key,v,items){
  return `<select data-ms="${key}">`+Object.entries(items).map(([k,name])=>
    `<option value="${esc(k)}" ${String(v)===k?"selected":""}>${esc(name)}</option>`).join("")+"</select>";
}
function modeNumber(key,v,lo,hi,unit="",step="any",label=""){
  const field=`<input data-ms="${key}" aria-label="${esc(label||key)}" type="number" min="${lo}" max="${hi}" value="${format(v)}" step="${step}">`;
  return unit?`<span class="suffix">${field}<span>${unit}</span></span>`:field;
}
function modeSettings(){
  const p=modeView.params,c=config,dx=scale(),unit=nm?"nm":t("格点");
  const axis="xyz".indexOf(p.axis),shape=c.shape;
  const choices=Object.fromEntries(shape.flatMap((n,i)=>n===1?[]:[["xyz"[i],"XYZ"[i]+"  →  "+"XYZ".split("").filter((_,j)=>j!==i&&shape[j]>1).join("")]]));
  const pOptions={any:T("不限","Any")};
  for(const i of modeAxes(p.axis))pOptions["xyz"[i]]="E"+"xyz"[i];
  const pos=nm ? .5 : 0;
  let html=`<fieldset class="mode-fields" ${modeView.busy?"disabled":""}>`;
  html+=row(T("法向 → 截面","Normal → cut"),modeSelect("axis",p.axis,choices));
  html+=row("XYZ"[axis]+T(" 位置"," position"),modeNumber("position",(p.position+pos)*dx,pos*dx,(shape[axis]-1+pos)*dx,unit,dx));
  html+=`<div class="mode-range"><span>${unit}</span><span>${T("起点","Start")}</span><span>${T("终点（不含）","End (excl.)")}</span>`;
  modeAxes(p.axis).forEach((i,k)=>{
    const axis="XYZ"[i];
    const interval=shape[i]===1?`<small>${T("二维退化轴","Single cell")}</small>`:
      modeNumber("start"+k,p.start[k]*dx,0,shape[i]*dx,"",dx,axis+" "+T("起点","start"))+
      modeNumber("end"+k,(p.start[k]+p.size[k])*dx,0,shape[i]*dx,"",dx,axis+" "+T("终点","end"));
    html+=`<b>${axis}</b>${interval}`;
  });
  html+=`</div><div class="mode-links"><button type="button" class="tint" data-span="all">${T("全部范围","Full span")}</button>
    <button type="button" class="tint" data-span="inner">${T("去除 PML 边距","Trim PML margins")}</button></div>`;
  html+=`<p class="help">${T("位置取单元中心，横向范围取单元边界。仅使用所选材料，忽略时域 PML。","Position uses a cell center, transverse ranges use cell edges. Only material values are used, without FDTD PML.")}</p>`;
  html+=row("波长 λ",modeNumber("wavelength_nm",p.wavelength_nm,100,100000,"nm"));
  html+=row(T("模式数","Modes"),modeNumber("count",p.count,1,6,"",1));
  html+=row(T("主偏振","Primary E"),modeSelect("polarization",p.polarization,pOptions));
  const boundaries={pec:T("理想导体 PEC","PEC")};
  if(!c.conformal||p.boundary==="periodic")boundaries.periodic=T("周期 · 零相移","Periodic · 0 phase");
  html+=row(T("横向边界","Boundary"),modeSelect("boundary",p.boundary,boundaries));
  if(c.phase_fit)html+=`<p class="help">${T("独立截面求模使用物理材料参数。轴向色散拟合用于 FDTD 时间推进。","The standalone mode solver uses physical material indices. Axial dispersion fitting applies to FDTD time stepping.")}</p>`;
  if(c.conformal)html+=`<p class="help">${interfaceLabel(c)} · ${T("仅支持 PEC 窗。截面图显示传播方向的等效系数平方根，求解时分别使用各电场分量的系数。","PEC windows only. The preview shows the square root of the effective permittivity along propagation. The solver uses separate coefficients for each E component.")}</p>`;
  html+=`<p class="help">${T("无损截面沿法向均匀延伸。请覆盖芯层及四周包层，并检查边缘场和窗口收敛。","Uniform extension of a lossless section. Include the core and surrounding cladding. Check edge fields and convergence.")}</p>`;
  html+=`<button type="button" class="tint" data-span="reset">${icon("reload")}${T("重置截面","Reset section")}</button></fieldset>`;
  return html;
}
function modeHeader(){
  const on=modeActive();
  $("mode-run").hidden=!on;
  $("run").hidden=on;
  $("save").title=on?T("保存模式项目 JSON","Save mode project JSON"):t("导出 JSON 项目");
  if(on)updateModeStatus();
}
function resetSectionModes(){
  modeView.ticket++;modeView.lookup++;modeView.plots++;
  Object.assign(modeView,{params:null,preview:null,previewKey:null,screen:"model",error:"",
    result:null,ordinal:0,compare:null,second:0,component:"|E|",part:"auto"});
}
function remeshModes(before,after){
  const p=modeView.params;if(!p)return;
  const ratio=before.spacing_nm/after.spacing_nm;
  if(ratio===1)return;
  const i="xyz".indexOf(p.axis);
  p.position=Math.min(after.shape[i]-1,Math.floor((p.position+.5)*ratio));
  modeAxes(p.axis).forEach((j,k)=>{
    if(before.shape[j]===1)return;
    const stop=Math.min(after.shape[j],Math.round((p.start[k]+p.size[k])*ratio));
    p.start[k]=Math.min(Math.max(0,after.shape[j]-5),Math.round(p.start[k]*ratio));
    p.size[k]=Math.min(after.shape[j]-p.start[k],Math.max(5,stop-p.start[k]));
  });
}
function hideModeSettings(){
  modeView.visible=false;
  $("mode-strip").hidden=$("mode-workspace").hidden=$("mode-note").hidden=true;
  $("solver").hidden=$("viewport").hidden=false;
  modeHeader();
  if(!inProgress(job))status(invalid||t("就绪"),invalid?"bad":"");
}
function showModeSettings(){
  const entering=!modeView.visible;
  modeView.visible=true;
  if(!modeView.params||config.shape["xyz".indexOf(modeView.params.axis)]===1)modeView.params=defaultMode(config);
  if(entering)renderTree();
  $("fields").innerHTML=modeSettings();
  $("mode-strip").hidden=$("mode-note").hidden=false;
  $("solver").hidden=true;
  modeHeader();
  if(entering)refreshModeHistory();
  const key=JSON.stringify([config,modeView.params]);
  if(modeView.previewKey!==key&&!modeView.busy)previewMode();
  else renderModeWorkspace();
}
function changeModeSetting(node){
  if(modeView.busy)return;
  const key=node.dataset.ms,p=modeCopy(modeView.params),k=Number(key.slice(-1));
  if(key==="axis"){
    const next=defaultMode(config,node.value);
    Object.assign(p,{axis:next.axis,position:next.position,start:next.start,size:next.size});
    if(p.polarization===p.axis)p.polarization="any";
  }else if(["polarization","boundary"].includes(key))p[key]=node.value;
  else{
    let v=node.valueAsNumber;
    if(key==="position"||key.startsWith("start")||key.startsWith("end")){
      const sample=v/scale()-(nm&&key==="position" ? .5 : 0);
      if(!Number.isFinite(sample)||Math.abs(sample-Math.round(sample))>1e-6){
        toast(T("请对齐格点，间距为 ","Use grid-aligned coordinates. Step ")+config.spacing_nm+" nm",true);
        $("fields").innerHTML=modeSettings();return;
      }
      v=Math.round(sample);
      if(key==="position")p.position=v;
      else if(key.startsWith("start")){p.size[k]+=p.start[k]-v;p.start[k]=v}
      else p.size[k]=v-p.start[k];
    }else p[key]=v;
  }
  if(!Number.isFinite(p.count)||!Number.isFinite(p.wavelength_nm)){
    $("fields").innerHTML=modeSettings();return;
  }
  applyModeParams(p);
}
function modeFieldClick(event){
  const action=event.target.closest("[data-span]")?.dataset?.span;
  if(!action||modeView.busy)return;
  const p=modeCopy(modeView.params);
  if(action==="reset"){applyModeParams(defaultMode(config));return}
  modeAxes(p.axis).forEach((j,k)=>{
    const pad=action==="inner"?axisPml(config,j):0;
    p.start[k]=pad;p.size[k]=config.shape[j]-2*pad;
  });
  applyModeParams(p);
}
function applyModeParams(p){
  modeView.params=p;dirty=true;
  renderTree();$("fields").innerHTML=modeSettings();graph.draw();
  previewMode();
}
function updateModeStatus(){
  const m=modeView,b=$("mode-run");
  b.disabled=m.busy?m.stopping:!!(inProgress(job)||pending||meshing||m.error||!m.preview||m.preview.cells_per_wavelength<4);
  b.classList.toggle("stop",m.busy);
  b.innerHTML=icon(m.busy?"stop":"play")+(m.busy?T("取消计算","Cancel solve"):t("求解本征模"));
  if(!modeActive())return;
  const d=m.preview;
  const reason=m.error||(m.busy?T("模式求解中，低内存时自动暂停。","Solving modes. Low memory pauses the solver."):
    inProgress(job)?T("请等待当前求解结束。","Wait for the active solver."):
    !d?T("正在检查模式截面…","Checking the section…"):d.cells_per_wavelength<4?
    T("介质波长不足 4 格，请减小网格步长。","Fewer than 4 cells per material wavelength. Refine the grid."):!d.uniform?
    T("相邻截面存在变化或位于边缘。结果仅代表当前截面沿法向均匀延伸的局部模式。","Adjacent slices vary or reach the boundary. Modes describe a locally uniform extension of this slice."):"");
  const summary=d?d.axes.slice(0,d.dimension).join("").toUpperCase()+" · "+d.shape.slice(0,d.dimension).join(" × ")+
    " · Δ "+d.spacing_nm+" nm · "+T("预计内存 ","Memory ")+d.estimated_mib+" MiB":"";
  $("mode-note").innerHTML=`<span>${esc(summary)}</span><span>${esc(reason)}</span>`+
    (m.error?`<button type="button" class="tint">${T("重新检查","Retry")}</button>`:"");
  $("mode-note").classList.toggle("bad",!!m.error);
  if(!inProgress(job))status(m.error||reason||T("当前截面可独立求解","Section ready for independent solve"),m.error?"bad":m.busy?"busy":"");
}
async function previewMode(){
  const m=modeView,ticket=++m.ticket,p=m.params;
  m.previewKey=JSON.stringify([config,p]);m.preview=null;m.error=modeIssue(config,p);
  if(m.screen==="result")m.screen="model";
  renderModeWorkspace();
  if(m.error)return;
  try{
    const data=await api("/api/modes/preview",{config,params:p});
    if(ticket!==m.ticket)return;
    m.preview=data;
  }catch(error){
    if(ticket!==m.ticket)return;
    m.error=error.message;
  }
  if(m.visible)renderModeWorkspace();
}
async function solveSection(){
  const m=modeView;
  if(m.busy){
    if(m.stopping)return;
    m.stopping=true;updateModeStatus();
    try{await api("/api/modes/cancel",{})}
    catch(e){m.stopping=false;updateModeStatus();toast(e.message,true)}
    return;
  }
  if(!modeActive()||!m.preview||m.error||inProgress(job)||pending||meshing)return;
  const ticket=++m.ticket;
  m.busy=true;m.stopping=false;
  $("model").querySelector("aside").inert=true;
  for(const id of ["new-project","open","save","results-tab"])$(id).disabled=true;
  renderModeWorkspace();
  try{
    const d=await submitSolver("/api/modes",{config,params:m.params},
      T("截面模式","Section modes")+" · "+exampleName(config.name),
      ()=>ticket===m.ticket&&!m.stopping);
    if(!d||ticket!==m.ticket)return;
    setModeResult(d);
    await refreshModeHistory();
  }catch(e){toast(e.message,true)}
  finally{
    m.busy=false;m.stopping=false;
    $("model").querySelector("aside").inert=false;
    for(const id of ["new-project","open","save","results-tab"])$(id).disabled=false;
    $("fields").innerHTML=modeSettings();renderModeWorkspace();
  }
}

// Rendering the sampled index locally avoids starting a plot process before
// the independent solve. One path per color, with physical axis aspect.
function indexSection(d,gradientId="index-scale"){
  const [nu,nv]=d.shape,[u0,u1,v0,v1]=d.extent_um,line=d.dimension===1;
  const [u,v]=d.axes,values=d.index.flat();
  const low=Math.min(...values),high=Math.max(...values);
  const fmt=v=>+v.toPrecision(5);
  const scale=Math.min(540/nu,324/nv);
  const width=line?550:nu*scale,height=line?275:nv*scale;
  const x=85+(550-width)/2,y=64+(324-height)/2;
  const colors=["#103454","#14689a","#138c9c","#65bbb2","#cee2c2","#fcea91"];
  const gradients=colors.map((q,i)=>`<stop offset="${i/(colors.length-1)}" stop-color="${q}"/>`).join("");
  const ticks=[];
  let inside="";
  if(line){
    const pad=.08*(high-low||1),max=high+pad,min=low-pad;
    const points=values.map((n,i)=>`${i?"V":"M0 "}${(max-n)*height/(max-min)}H${(i+1)*width/nu}`).join("");
    inside=`<path d="${points}" fill="none" stroke="#087784" stroke-width="2.4"/>`;
    for(let k=0;k<=4;k++)ticks.push(`<text x="-12" y="${height*(1-k/4)+5}" text-anchor="end">${fmt(min+(max-min)*k/4)}</text>`);
  }else{
    const bins=Array(129).fill("");
    const bin=n=>high===low?64:Math.round(128*(n-low)/(high-low));
    d.index.forEach((r,j)=>{
      for(let i=0;i<nu;){
        const start=i,id=bin(r[i++]);
        while(i<nu&&bin(r[i])===id)i++;
        bins[id]+=`M${start} ${nv-1-j}h${i-start}v1H${start}Z`;
      }
    });
    const fill=k=>{
      const n=k*(colors.length-1)/128,q=Math.min(colors.length-2,Math.floor(n));
      const value=(c,i)=>parseInt(c.slice(i,i+2),16);
      return "rgb("+[1,3,5].map(i=>Math.round(value(colors[q],i)*(q+1-n)+value(colors[q+1],i)*(n-q))).join(",")+")";
    };
    inside=`<g transform="scale(${scale})" shape-rendering="crispEdges">`+
      bins.map((s,k)=>s?`<path fill="${fill(k)}" d="${s}"/>`:"").join("")+"</g>";
    inside+=`<defs><linearGradient id="${gradientId}" x1="0" y1="1" x2="0" y2="0">${gradients}</linearGradient></defs>
      <rect x="${width+25}" y="0" width="13" height="${height}" fill="${high===low?fill(64):"url(#"+gradientId+")"}"/>`;
    for(let k=0;k<=4;k++){
      if(height<112&&k%2||height<50&&k!==2)continue;
      const pos=height*(1-k/4)+5;
      ticks.push(`<text x="-10" y="${pos}" text-anchor="end">${fmt(v0+k*(v1-v0)/4)}</text>
        <text x="${width+43}" y="${pos}">${fmt(low+k*(high-low)/4)}</text>`);
    }
  }
  for(let k=0;k<=4;k++){
    if(width<200&&k%2||width<90&&k!==2)continue;
    ticks.push(`<text x="${width*k/4}" y="${height+23}" text-anchor="middle">${fmt(u0+k*(u1-u0)/4)}</text>`);
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 750 466" font-size="14" fill="#41596f">
    <text x="22" y="30" font-weight="600">${modeIndexLabel(d)} · ${d.params.axis.toUpperCase()} = ${fmt(d.position_um)} µm</text>
    <text x="726" y="30" text-anchor="end">λ = ${d.params.wavelength_nm} nm · Δ = ${d.spacing_nm} nm</text>
    <g transform="translate(${x},${y})">
      <rect width="${width}" height="${height}" fill="#f6f9fb" stroke="#8fa8b5"/>${inside}${ticks.join("")}
      <text x="${width/2}" y="${height+52}" text-anchor="middle">${u} (µm)</text>
      <text transform="translate(-63,${height/2}) rotate(-90)" text-anchor="middle">${line?(d.config?.conformal?modeIndexLabel(d):"n"):v+" (µm)"}</text>
    </g></svg>`;
}
function modeHistoryName(d){
  const date=new Date(d.created*1000).toLocaleString(T("zh-CN","en-GB"),{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"});
  return date+" · "+d.name+" · "+d.params.axis.toUpperCase()+" "+d.params.position+" · "+d.params.wavelength_nm+" nm";
}
function modePath(id,action){
  return "/api/modes/"+encodeURIComponent(id)+"/"+action;
}
function modeGraphic(d,order,format="svg",save=false){
  const action=["csv","npz"].includes(format)?"export":"plot";
  const q=new URLSearchParams({format,mode:order,component:modeView.component,part:modeView.part,
    dpi:save?200:150,lang:locale,download:save?1:0});
  return modePath(d.id,action)+"?"+q;
}
function modeInfo(d,i,compare=false){
  const mode=d.modes[i],p=d.params,percent=n=>Number((n*100).toPrecision(4))+"%";
  const warning=d.modes.length<p.count?T("可用模式 ","Available modes ")+d.modes.length+" / "+p.count:"";
  const axes=d.axes.slice(0,d.dimension).join("").toUpperCase();
  const values=[
    ["nₑff",mode.neff.toFixed(8)],
    [T("横向偏振","Transverse E"),"E"+mode.polarization+" · "+percent(mode.polarization_fraction)],
    [T("边缘 |E|²","Edge |E|²"),percent(mode.edge_fraction)],
    [T("残差","Residual"),mode.residual.toExponential(2)]];
  if(Number.isFinite(d.cutoff_index)&&p.boundary==="pec")values.push([T("截止折射率","Cutoff index"),d.cutoff_index.toFixed(6)]);
  if(d.config?.conformal)values.push([T("Yee 介质界面","Yee interfaces"),interfaceLabel(d.config)]);
  if(compare)values.push(["Δnₑff (B − A)",meshNumber(mode.neff-modeView.result.modes[modeView.ordinal].neff)]);
  const header=esc(exampleName(d.name))+" · "+axes+" · "+p.axis.toUpperCase()+" = "+meshNumber(d.position_um)+" µm · "+p.wavelength_nm+" nm · "+p.boundary.toUpperCase();
  return `<div><strong>${header}</strong><div class="mode-values">${values.map(([k,v])=>meta(k,v)).join("")}</div>`+
    (warning?`<p class="help">${warning}</p>`:"")+"</div>";
}
function modeNumberChoice(key,d,v){
  return modeSelect(key,v,Object.fromEntries(d.modes.map((q,i)=>[i,
    T("模式 ","Mode ")+(i+1)+" · E"+q.polarization+" · "+q.neff.toFixed(6)])));
}
function modeIndexLabel(d){
  return d.config?.conformal?"√(1/B"+d.params.axis.repeat(2)+")":T("折射率 n","Refractive index n");
}
function modeToolbar(){
  const m=modeView,d=m.result;
  const fields={index:modeIndexLabel(d),"|E|":"|E|","|H|":"|Z₀H|",Ex:"Ex",Ey:"Ey",Ez:"Ez",Hx:"Z₀Hx",Hy:"Z₀Hy",Hz:"Z₀Hz"};
  const basis=d.components[m.component];
  let html=`<label>${T("模式 A","Mode A")}${modeNumberChoice("ordinal",d,m.ordinal)}</label>
    <label>${t("场分量")}${modeSelect("component",m.component,fields)}</label>`;
  if(basis)html+=`<label>${T("显示","Part")}${modeSelect("part",m.part,{
    auto:T("自动","Auto")+" · "+(basis==="imag"?"Im":"Re"),real:T("实部","Real"),imag:T("虚部","Imaginary"),abs:T("模长","Magnitude"),phase:T("相位 °","Phase °")})}</label>`;
  const jobs=Object.fromEntries(m.history.map(r=>[r.id,modeHistoryName(r)]));
  html+=`<label>${T("对比记录 B","Compare B")}${modeSelect("compare",m.compare?.id||"",{"":T("不对比","None"),...jobs})}</label>`;
  if(m.compare)html+=`<label>${T("模式 B","Mode B")}${modeNumberChoice("second",m.compare,m.second)}</label>`;
  const formats={png:"PNG",svg:"SVG",pdf:"PDF",csv:T("CSV 当前分量","CSV component"),npz:T("NPZ 全部模式","NPZ all modes")};
  const target=m.compare?modeSelect("target","A",{A:"A",B:"B"}):"";
  return html+`<div class="mode-export">${target}<div class="popover">
    <button class="tint" aria-expanded="false">${icon("download")}${t("导出结果")}</button>
    <div class="menu" hidden>${Object.entries(formats).map(([v,name])=>`<button data-mode-download="${v}">${name}</button>`).join("")}</div></div></div>`;
}
async function modeImage(d,order,frame,ticket){
  if(!frame)return;
  try{
    const blob=await api(modeGraphic(d,order),undefined,true);
    if(ticket!==modeView.plots)return;
    const image=new Image(),src=URL.createObjectURL(blob);
    image.alt=modeHistoryName(d)+" · "+modeView.component;
    image.onload=image.onerror=()=>URL.revokeObjectURL(src);
    image.src=src;
    enablePlotZoom(image,frame);
    frame.replaceChildren(image);
  }catch(error){if(ticket===modeView.plots)frame.textContent=error.message}
}
function modeBar(){
  const m=modeView,screen=m.screen;
  $("mode-tabs").innerHTML=Object.entries({model:T("模型位置","Location"),index:config.conformal?T("共形截面","Conformal cut"):T("折射率","Index"),result:T("模式结果","Modes")})
    .map(([key,title])=>`<button type="button" data-section="${key}" class="${key===screen?"active":""}" aria-pressed="${key===screen}" ${key==="result"&&!m.result?"disabled":""}>${title}</button>`).join("");
  const options=Object.fromEntries(m.history.map(d=>[d.id,modeHistoryName(d)]));
  $("mode-history").innerHTML=`<label>${T("模式记录","Mode history")}${modeSelect("history",screen==="result"?m.result?.id:"",{"":T("选择记录","Select run"),...options})}</label>
    <button data-reload="history" title="${t("刷新记录")}">${icon("reload")}</button>`+
    (screen==="result"?`<button class="tint" data-reload="restore">${t("载入此模型")}</button>`:"");
}
function renderModeWorkspace(){
  const m=modeView;
  if(!m.visible)return;
  const ticket=++m.plots,model=m.screen==="model";
  $("mode-strip").inert=m.busy;
  $("mode-workspace").inert=m.busy;
  $("viewport").hidden=!model;$("mode-workspace").hidden=model;
  modeBar();updateModeStatus();
  if(model){graph.draw();return}
  const figures=$("mode-figures"),toolbar=$("mode-toolbar"),metrics=$("mode-metrics");
  const d=m.result,comparison=m.compare;
  if(m.screen==="index"){
    toolbar.innerHTML="";
    metrics.innerHTML=m.preview?`<span>${T("介质最短波长","Shortest material wavelength")} · ${meshNumber(m.preview.cells_per_wavelength)} ${t("格点")}</span>`:"";
    figures.innerHTML=`<div class="figure">${m.preview?indexSection(m.preview):esc(m.error||T("正在检查…","Checking…"))}</div>`;
    return;
  }
  toolbar.innerHTML=modeToolbar();
  const waiting=T("正在绘图…","Rendering…");
  figures.innerHTML=`<div class="figure" id="mode-A">${waiting}</div>`+(comparison?`<div class="figure" id="mode-B">${waiting}</div>`:"");
  metrics.innerHTML=modeInfo(d,m.ordinal)+(comparison?modeInfo(comparison,m.second,true):"");
  modeImage(d,m.ordinal,$("mode-A"),ticket);
  if(comparison)modeImage(comparison,m.second,$("mode-B"),ticket);
}

function setModeResult(d){
  const m=modeView;
  m.result=d;m.ordinal=0;m.compare=null;m.second=0;m.screen="result";
  m.component="|E|";m.part="auto";
}
async function refreshModeHistory(){
  const m=modeView;
  try{
    m.history=(await api("/api/modes")).jobs;
    if(m.visible)modeBar();
  }catch(error){if(m.visible)toast(error.message,true)}
}
async function lookupMode(key,id){
  const m=modeView,ticket=++m.lookup;
  if(!id){
    if(key==="compare")m.compare=null;
    else m.screen="model";
    renderModeWorkspace();return;
  }
  try{
    const result=id===m.result?.id?m.result:await api(modePath(id,"result"));
    if(ticket!==m.lookup||m.busy)return;
    if(key==="compare"){
      m.compare=result;m.second=m.result.id===result.id&&result.modes.length>1?(m.ordinal+1)%result.modes.length:0;
    }else setModeResult(result);
    renderModeWorkspace();
  }catch(e){if(ticket===m.lookup){modeBar();toast(e.message,true)}}
}
function modeProject(){return {mode_project:1,config,params:modeView.params}}
async function saveModeProject(){
  const serialized=JSON.stringify(modeProject());
  if(new Blob([serialized]).size>262144)throw Error(T("模式项目超过 256 KiB","Mode project exceeds 256 KiB."));
  await api("/api/modes/preview",{config,params:modeView.params});
  download(new Blob([serialized],{type:"application/json"}),config.name+"-modes.json");
  dirty=JSON.stringify(modeProject())!==serialized;
}
async function importModeProject(doc){
  const data=await api("/api/modes/preview",{config:doc.config,params:doc.params});
  // Preserve FDTD settings only after the full schema has accepted them.
  // Geometry-only mode projects do not require a source, PML or probes.
  let model=data.config,only=false;
  if(doc.config.sources?.length){
    try{model=(await api("/api/validate",doc.config)).config}
    catch(e){if(e.status!==400)throw e;only=true}
    if(!only&&!await confirmPmlMigration(doc.config))return;
  }
  if(dirty&&!await confirmAction(T("载入模式项目","Load mode project"),
    T("当前未保存的修改将被替换。","Unsaved changes will be replaced."),t("载入此模型")))return;
  loadModel(model);modeView.params=data.params;modeView.preview=data;
  modeView.previewKey=JSON.stringify([config,data.params]);
  page("model");select("modes",0);
  if(only)toast(T("原 FDTD 配置未通过验证，仅载入已校验的截面模型。","The FDTD settings failed validation. Only verified section geometry was loaded."),true,true);
}
function setupModes(){
  $("mode-run").onclick=solveSection;
  $("mode-note").onclick=e=>{if(e.target.closest("button"))previewMode()};
  $("mode-tabs").onclick=e=>{
    const screen=e.target.closest("[data-section]")?.dataset.section;
    if(!screen||modeView.busy)return;
    ++modeView.lookup;
    modeView.screen=screen;renderModeWorkspace();
  };
  $("mode-history").onchange=e=>lookupMode("history",e.target.value);
  $("mode-history").onclick=async e=>{
    const action=e.target.closest("[data-reload]")?.dataset.reload;
    if(action==="history")return refreshModeHistory();
    if(action==="restore"){
      try{await importModeProject(await api(modePath(modeView.result.id,"config")))}
      catch(error){toast(error.message,true)}
    }
  };
  $("mode-toolbar").onchange=e=>{
    const key=e.target.dataset.ms,v=e.target.value;
    if(key==="compare")return lookupMode(key,v);
    if(key==="target")return;
    if(key==="ordinal"||key==="second")modeView[key]=+v;
    else if(key==="component"){modeView.component=v;modeView.part="auto"}
    else if(key==="part")modeView.part=v;
    renderModeWorkspace();
  };
  $("mode-toolbar").onclick=async e=>{
    const format=e.target.closest("[data-mode-download]")?.dataset.modeDownload;
    if(!format)return;
    const m=modeView,other=$("mode-toolbar").querySelector('[data-ms="target"]')?.value==="B";
    const d=other?m.compare:m.result,i=other?m.second:m.ordinal;
    try{
      const blob=await api(modeGraphic(d,i,format,true),undefined,true);
      download(blob,"mode-"+d.id.slice(0,8)+"-"+(i+1)+"-"+m.component.replaceAll("|","")+"."+format);
    }catch(error){toast(error.message,true)}
  };
}
