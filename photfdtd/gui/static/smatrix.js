"use strict";
// A sweep owns its excitation plan. Ordinary FDTD capture and saved recipes
// remain unchanged and cannot be interpreted as independent matrix columns.
let smAvailable=false,smDraft=null,smBusy=false,smWave="",smRevision=0,smDurationFs=null,smGrid="";
let smMapZoom=false;
let smSectionPort=-1,smSectionRequest=0,smSectionCache=null;
function smProgress(job){
  const i=Math.min(job.ports,1+Math.floor(job.step*job.ports/job.steps));
  return T("激励端口 ","Input port ")+i+" / "+job.ports;
}
function smStatus(message,bad=false){
  $("sm-status").textContent=message;
  $("sm-status").classList.toggle("sm-bad",bad);
}
function smEnabled(on){
  smBusy=!on;
  $("sm-check").disabled=smBusy||!smDraft||inProgress(job)||pending||modeView.busy;
  $("sm-start").disabled=smBusy||!smDraft||inProgress(job)||pending||modeView.busy;
  $("sm-close").disabled=smBusy;
  $("sm-editor").inert=smBusy;
}
function smPreview(c,ports){
  const [nx,ny]=c.shape,p=c.pml;
  const a=Math.max(nx,ny)*.045;
  const rect=(x,y,w,h,fill)=>`<rect x="${x}" y="${ny-y-h}" width="${w}" height="${h}" fill="${fill}"/>`;
  let drawing=rect(0,0,nx,ny,"#e2ebf1")+rect(p,p,nx-2*p,ny-2*p,"#f9fbfc");
  let missing=false;
  for(const obj of c.objects){
    const [x,y]=obj.start,[w,h]=obj.size;
    if(["box","waveguide"].includes(obj.type)){
      drawing+=rect(x,y,w,h,"#8cc3d4");continue;
    }
    const mesh=graph.meshes?.get(obj);
    if(!mesh?.faces){missing=true;continue}
    const faces=mesh.faces.filter(f=>f.side===5);
    if(faces.length>20000){missing=true;continue}
    const path=faces.map(f=>"M"+f.vertices.map(v=>[x+w*v[0],ny-y-h*v[1]].join(",")).join("L")+"Z").join("");
    drawing+=`<path d="${path}" fill="#8cc3d4"/>`;
  }
  let bottom=ny;
  for(const side of ["left","right"]){
    const d=side==="left"?1:-1,edge=d>0?0:nx;
    const labels=ports.map((port,i)=>({...port,i,y:ny-(port.y0+port.y1)/2}))
      .filter(p=>p.side===side&&[p.x,p.y0,p.y1].every(Number.isFinite))
      .sort((p,q)=>p.y-q.y);
    let previous=-a;
    for(const {x,y0,y1,y,i,name} of labels){
      const baseline=Math.max(Math.min(ny,Math.max(0,y)),previous+1.65*a);
      previous=baseline;
      bottom=Math.max(bottom,baseline+a*.8);
      drawing+=`<g><title>P${i+1} · ${esc(name)}</title>
        <path d="M${edge-d*.2*a} ${baseline}L${x} ${y}" fill="none" stroke="#98634d" stroke-width="${a*.065}"/>
        <path d="M${x} ${ny-y0}V${ny-y1} M${x} ${y}h${d*a}l${-.38*a*d} ${-.35*a}m${.38*a*d} ${.35*a}l${-.38*a*d} ${.35*a}" fill="none" stroke="#aa4216" stroke-width="${a*.16}"/>
        <text x="${edge-d*.32*a}" y="${baseline+.32*a}" text-anchor="${d>0?"end":"start"}" font-size="${a}" font-weight="650" fill="#803511">P${i+1}</text></g>`;
    }
  }
  return `<div class="sm-map-viewport" tabindex="0" role="region" aria-label="${T("端口图","Port map")}"><svg role="img" viewBox="${-2*a} ${-a*.6} ${nx+4*a} ${bottom+1.2*a}" aria-label="${T("XY 端口参考面","XY port reference planes")}">
    ${drawing}</svg></div><div>${c.shape[2]>1?T("XY 俯视投影","XY top projection"):"XY"} · ${nx} × ${ny} · Δ ${c.spacing_nm} nm · ${T("箭头为入射方向","Arrows indicate incident direction")}</div>`+
    (c.conformal?'<div>'+interfaceLabel(c)+" · "+T("背景仅示材料占用","Background shows material occupancy only")+'</div>':"")+
    (missing?'<div class="sm-bad">'+T("部分轮廓未加载，点击检查刷新。","Some geometry is unavailable. Check to refresh.")+'</div>':"");
}
async function smPaintMap(){
  const ticket=++smSectionRequest,area=$("sm-map"),c=config;
  if(smSectionPort<0){area.innerHTML=smPreview(c,smDraft.ports);return}
  const port=smDraft.ports[smSectionPort],src=c.sources[0];
  const params={axis:"x",position:port.x,start:[port.y0,port.z0],size:[port.y1-port.y0,port.z1-port.z0],
    wavelength_nm:src.wavelength_nm,count:1,polarization:"y",boundary:"pec"};
  const issue=modeIssue(c,params);
  if(issue){area.textContent=issue;return}
  const key=JSON.stringify([revision,params]);
  area.textContent=T("正在读取 YZ 材料截面…","Loading the YZ material cross-section…");
  try{
    let data=smSectionCache?.config===c&&smSectionCache.key===key?smSectionCache.data:null;
    if(!data)data=await api("/api/modes/preview",{config:c,params});
    if(ticket!==smSectionRequest||!area.isConnected)return;
    smSectionCache={config:c,key,data};
    const [y0,y1,z0,z1]=data.extent_um.map(smFmt);
    const indices=data.index.flat(),range=[Math.min(...indices),Math.max(...indices)].map(smFmt);
    area.innerHTML=`<div class="sm-map-viewport sm-section-index" tabindex="0" role="region" aria-label="${T("YZ 材料截面","YZ material cross-section")}">${indexSection(data,"sm-index-scale")}</div>
      <div>P${smSectionPort+1} · ${esc(port.name)} · ${T("参考面","Reference plane")} X = ${smFmt(port.x*c.spacing_nm*.001)} µm</div>
      <div>Y [${y0}, ${y1}) µm · Z [${z0}, ${z1}) µm · n ${range.join("–")}</div>
      <div>${T("图示所选 YZ 窗口内的材料，X 坐标取单元中心。","Material within the selected YZ window, sampled at the X cell center.")}</div>
      <button class="tint sm-section-export" data-sm-act="section-export">${icon("download")}${T("导出截面 SVG","Export section SVG")}</button>`;
  }catch(e){
    if(ticket===smSectionRequest&&area.isConnected)area.innerHTML=`<p class="sm-bad">${esc(e.message)}</p>
      <button class="tint sm-section-export" data-sm-act="section-retry">${T("重试截面预览","Retry section preview")}</button>`;
  }
}
const smDtFs=c=>.99*c.spacing_nm/(Math.sqrt(c.shape.filter(n=>n>1).length)*299.792458);
// Match remesh._round for an exact half-step. Keep the requested fs value across renders.
function smStepCount(duration,dt){
  if(!Number.isFinite(duration))return null;
  const steps=Math.floor(duration/dt+.5+1e-10);
  return steps>=2&&steps<=100000?steps:null;
}
function smInitialDuration(c){
  const dt=smDtFs(c),target=c._physical?.fields?.duration?.[0];
  return smStepCount(target,dt)===c.steps?target:c.steps*dt;
}
function smTimeWindow(){
  const dt=smDtFs(config),steps=smStepCount(smDurationFs,dt);
  if(steps===null)return T(`输入的时长取整后须为 2–100000 步，每步 ${smFmt(dt)} fs。`,
                            `Enter a duration that rounds to 2–100000 steps of ${smFmt(dt)} fs each.`);
  return T(`每个输入端口独立运行 ${steps} 步，实际时长 ${smFmt(steps*dt)} fs（每步 ${smFmt(dt)} fs）。`,
           `Each input port runs independently for ${steps} steps, or ${smFmt(steps*dt)} fs (${smFmt(dt)} fs per step).`);
}
function smSummary(){
  const n=smDraft.ports.length,steps=smStepCount(smDurationFs,smDtFs(config)),total=steps===null?"—":n*steps;
  return T(`${n} 次独立激励 · 共 ${total} 步 · 每频点 ${n} × ${n} 复矩阵`,
           `${n} independent launches · ${total} total steps · ${n} × ${n} complex matrix per frequency`);
}
function smFrequency(spec){
  const {min_nm:lo,max_nm:hi,samples:n}=spec;
  if(!(lo>0&&hi>=lo&&Number.isInteger(n)&&n>0))return "—";
  const a=299792.458/hi,b=299792.458/lo;
  if(n===1)return format(a)+" THz";
  return format(a)+" – "+format(b)+" THz · Δf "+smFmt((b-a)*1000/(n-1))+" GHz";
}
function smRender(){
  const c=config,dx=c.spacing_nm,src=c.sources[0],cw=smWave==="continuous",volume=c.shape[2]>1;
  if(!volume||smSectionPort>=smDraft.ports.length)smSectionPort=-1;
  const fields=volume?["x","y0","y1","z0","z1"]:["x","y0","y1"];
  const input=(key,value,type="number",label="")=>{
    const attr=type==="text"?'maxlength="80"':key.endsWith("_nm")?'step="any"':'step="1"';
    return `<input type="${type}" ${attr} ${label?'aria-label="'+esc(label)+'"':""} data-sm-field="${key}" value="${esc(value??"")}">`;
  };
  const naming=T("名称","Name"),side=T("外侧","Side");
  $("sm-editor").innerHTML=`<div class="sm-intro">
    <section class="sm-map-card"><div class="sm-map-heading"><h3>${T("端口参考面","Port reference planes")}</h3>
      <button data-sm-act="zoom" aria-controls="sm-map" aria-pressed="${smMapZoom}" aria-label="${T("放大两倍","Magnify twofold")}">2×</button></div>
      ${volume?`<label class="sm-section-choice">${T("视图","View")} <select id="sm-section-choice">
        <option value="-1">${T("XY 俯视投影","XY top projection")}</option>
        ${smDraft.ports.map((p,i)=>`<option value="${i}" ${smSectionPort===i?"selected":""}>YZ · P${i+1} · ${esc(p.name)}</option>`).join("")}</select></label>`:""}
      <div id="sm-map">${smSectionPort<0?smPreview(c,smDraft.ports):""}</div></section><section>
      <h3>${esc(exampleName(c.name))} · ${src.wavelength_nm} nm</h3>
      <p>${volume?T("三维无损模型。首个源决定中心波长。依次从各端口向内激励类 TE 基模，在所有 YZ 参考截面采样。","Lossless 3D model. The first source sets λ₀. Each port launches the inward quasi-TE fundamental while all YZ reference sections are sampled."):
        T("二维 XY 无损模型。首个源决定中心波长。每次从一个端口向内激励 Ey 基模，同时采样所有端口，替代普通源与探测器。","Lossless XY model. The first source sets λ₀. Each launch excites the inward Ey fundamental at one port and samples all ports, replacing ordinary sources and probes.")}</p>
      <div class="segments sm-waveforms" role="group" aria-label="${T("端口激励波形","Port excitation waveform")}">${["continuous","gaussian"].map((w,i)=>`<button id="sm-wave-${w}" data-sm-wave="${w}" aria-pressed="${w===smWave}"><span aria-hidden="true">✓</span>${i?T("高斯脉冲","Gaussian pulse"):T("连续波","Continuous wave (CW)")}</button>`).join("")}</div>
      ${cw?`<p>${T("仅测量中心波长。群时延需要宽带扫描。","Single frequency only. Group delay requires a spectral sweep.")}</p>`:
        `<div class="sm-band">${["min_nm","max_nm","samples"].map((k,i)=>`<label>${[T("起始 nm","Min nm"),T("终止 nm","Max nm"),T("频率采样点数","Frequency sample count")][i]}${input(k,smDraft[k])}</label>`).join("")}</div>
         <p>${T("中心波长 ±5% 内，按频率等间隔采样 3–401 点。实际分辨率取决于仿真时长。","3–401 uniform frequency samples within ±5% of λ₀. Run time limits physical resolution.")}</p>`}
      ${c.phase_fit?`<p>${T(`轴向色散仅在中心波长 ${src.wavelength_nm} nm 拟合。`,`Axial dispersion is fitted at the center wavelength of ${src.wavelength_nm} nm only.`)}</p>`:""}
      <div id="sm-frequency">${smFrequency(smDraft)}</div>
      <div class="sm-controls"><label>${T("每个输入端口的模拟时长 (fs)","Simulation duration per input port (fs)")}
        <input type="number" min="0" step="any" data-sm-field="duration_fs" aria-describedby="sm-time-window" value="${esc(smDurationFs??"")}"></label>
        <button class="tint" data-sm-act="extend" title="${T("仅延长本次任务的时窗","Extend this sweep only")}">× 1.5</button></div>
      <p id="sm-time-window">${smTimeWindow()}</p>
    </section></div>
    <div class="sm-tools"><b id="sm-summary">${smSummary()}</b>
      <button data-sm-act="suggest">${icon("reload")}${T("重新建议","Suggest")}</button>
      <button class="tint" data-sm-act="add" ${smDraft.ports.length>=8?"disabled":""}>${icon("plus")}${T("加端口","Add port")}</button>
    </div>
    <div class="sm-table"><table><thead><tr><th>#</th><th>${naming}</th><th>${side}</th><th>X</th><th>Y₀</th><th>Y₁</th>
    ${volume?"<th>Z₀</th><th>Z₁</th>":""}<th>${volume?T("参考面 X · Y/Z 窗口 (µm)","X plane · Y/Z spans (µm)"):T("参考面 X · Y 窗口 (µm)","X plane · Y span (µm)")}</th><th></th></tr></thead>
    <tbody>${smDraft.ports.map((r,i)=>`<tr data-sm-port="${i}">
      <th scope="row">${i+1}</th><td>${input("name",r.name,"text",naming+" "+(i+1))}</td>
      <td><select data-sm-field="side" aria-label="${side} ${i+1}"><option value="left" ${r.side==="left"?"selected":""}>${T("左","Left")} →</option>
      <option value="right" ${r.side==="right"?"selected":""}>${T("右","Right")} ←</option></select></td>
      ${fields.map(k=>"<td>"+input(k,r[k],"number",T("端口 ","Port ")+(i+1)+" · "+k.toUpperCase())+"</td>").join("")}
      <td data-sm-coordinates>${smCoords(r,dx)}</td><td><button data-sm-remove="${i}" aria-label="${T("移除","Remove")}" ${smDraft.ports.length<=2?"disabled":""}>${icon("trash")}</button></td></tr>`).join("")}</tbody></table></div>
    <p>${volume?T("格点从 0 开始。参考面位于 X·Δ，激励面在其外侧两格。YZ 窗口采用 [Y₀, Y₁) × [Z₀, Z₁)，上界不含。","Zero-based cells. The reference plane is at X·Δ; excitation is two cells outward. The YZ aperture spans [Y₀, Y₁) × [Z₀, Z₁), excluding both upper bounds."):
      T("格点从 0 开始。X 为 Ey 参考面，改变它会改变相位和时延。激励面在参考面外侧两格。Y 窗口 [Y₀, Y₁) 不含上界。","Zero-based cells. X sets the Ey reference plane and affects phase and delay. Excitation is two cells outward. Y spans [Y₀, Y₁), excluding Y₁.")}</p>
    <details><summary>${T("端口位置与命名要求","Port placement and naming")}</summary>
      <p>${T(`共 2–8 个端口，左右各至少一个，名称唯一。参考面 X ∈ [${c.pml+3}, ${c.shape[0]-c.pml-4}]，${c.pml} ≤ Y₀ < Y₁ ≤ ${c.shape[1]-c.pml}。窗口覆盖一条延伸至边界的均匀直波导，上下各留至少两格包层，同侧窗口不可重叠。`,
        `Use 2–8 uniquely named ports with at least one per side. X ∈ [${c.pml+3}, ${c.shape[0]-c.pml-4}], ${c.pml} ≤ Y₀ < Y₁ ≤ ${c.shape[1]-c.pml}. Span one straight guide extending to the boundary with at least two cladding cells on either side. Windows on the same side must not overlap.`)}</p>
        ${volume?`<p>${T(`${c.pml} ≤ Z₀ < Z₁ ≤ ${c.shape[2]-c.pml}。Y、Z 跨度各至少五格，单个截面最多 16384 格。单个导芯与四边各相距至少两格；脊波导的平板层可延伸到侧边。`,
          `${c.pml} ≤ Z₀ < Z₁ ≤ ${c.shape[2]-c.pml}. Each span must cover at least five cells, with at most 16,384 cells per aperture. Leave two cells between the guided core and every edge. A rib waveguide slab may reach the lateral edges.`)}</p>`:""}</details>`;
  if(smSectionPort>=0)smPaintMap();
}
function smCoords(r,dx){
  const fmt=k=>format(r[k]*dx*.001),span=(a,b)=>"["+fmt(a)+", "+fmt(b)+")";
  const xyz="z0" in r||"z1" in r,keys=xyz?["x","y0","y1","z0","z1"]:["x","y0","y1"];
  return keys.every(k=>Number.isFinite(r[k]))?fmt("x")+" · "+span("y0","y1")+(xyz?" · "+span("z0","z1"):""):"—";
}
function smSetWave(w){
  smWave=w;
  const wl=config.sources[0].wavelength_nm,span=Math.min(50,wl*.045);
  Object.assign(smDraft,w==="continuous"?{min_nm:wl,max_nm:wl,samples:1}:
    {min_nm:format(wl-span),max_nm:format(wl+span),samples:101});
}
async function smRequest(){
  const c=structuredClone(config);
  c.sources[0].waveform=smWave;
  const steps=smStepCount(smDurationFs,smDtFs(c));
  if(steps===null)throw Error(smTimeWindow());
  if(c._physical&&smDurationFs!==smInitialDuration(c)){
    const mapped=await api("/api/remesh",{config:c,spacing_nm:c.spacing_nm,duration_fs:smDurationFs});
    return {config:mapped.config,spec:structuredClone(smDraft)};
  }
  c.steps=steps;
  return {config:c,spec:structuredClone(smDraft)};
}
const smGridKey=c=>JSON.stringify([c.shape,c.spacing_nm,c.pml,c.sources[0]?.wavelength_nm,c.sources[0]?.waveform,c.steps,smInitialDuration(c)]);
async function openMatrix(reset=false){
  if(!smAvailable||smBusy||pending||meshing||modeView.busy)return;
  if(localGrid(config))return toast(T("S 参数扫描需先恢复均匀网格。","Reset to a uniform mesh before an S-parameter sweep."),true);
  const dlg=$("sm-dialog"),src=config.sources[0];
  $("sm-title").textContent=T("单模 S 参数","Single-mode S-parameters");
  $("sm-start").textContent=T("运行端口扫描","Run port sweep");
  $("sm-check").textContent=T("检查设置","Check settings");
  $("sm-close").setAttribute("aria-label",T("关闭","Close"));
  if(!dlg.open){smMapZoom=false;smSectionPort=-1;smSectionCache=null;dlg.showModal()}
  smRevision=revision;smStatus("");smEnabled(false);
  try{
    if(config.shape[0]<3||config.shape[1]<3||!src||!config.pml||mirrorAxes(config).length){
      $("sm-editor").textContent=T("请选择无损二维 XY 或三维 XYZ 模型，启用 PML、关闭镜像并添加光源以设置波长。","Use a lossless XY or XYZ model with PML and no mirrors. Add a source to set the wavelength before configuring ports.");
      smDraft=null;return;
    }
    const changed=smDraft&&smGrid!==smGridKey(config);
    if(!smDraft||reset||changed){
      smGrid=smGridKey(config);
      smDurationFs=smInitialDuration(config);
      smStatus(T("正在检查端口…","Inspecting ports…"));
      smDraft=await api("/api/smatrix/suggest",config);
      if(!smDraft.ports.length){
        const [nx,ny,nz]=config.shape,p=config.pml;
        smDraft.ports=["left","right"].map((side,i)=>({side,name:"port "+(i+1),
          x:i?nx-1-p-4:p+4,y0:p,y1:ny-p,...(nz>1?{z0:p,z1:nz-p}:{})}));
        smWave=smDraft.samples===1?"continuous":"gaussian";
        smRender();
        smStatus(T("未识别外侧引线。请修改参考面和窗口，确认端口延伸到边界。","No leads detected. Edit the aperture and check that each guide reaches the boundary."),true);
        return;
      }
      smWave=smDraft.samples===1?"continuous":"gaussian";
    }
    smRender();
    if(inProgress(job))smStatus(T("请等待当前任务完成。","Wait for the active job to finish."));
    else smStatus(changed?T("模型设置已变，端口已重新建议。","Updated suggestions after a model settings change."):"");
  }catch(e){smDraft=null;$("sm-editor").textContent="";smStatus(e.message,true)}
  finally{smEnabled(true)}
}
async function smSubmit(start){
  if(smBusy||!smDraft||inProgress(job)||pending||modeView.busy)return;
  if(smRevision!==revision)return smStatus(T("模型已更新，请重新打开。","Model changed. Reopen the sweep."),true);
  smEnabled(false);smStatus(T("正在校验…","Validating…"));
  try{
    const body=await smRequest();
    const info=await api("/api/smatrix/validate",body);
    smPaintMap();
    smStatus(T("预计内存 ","Est. RAM ")+info.estimated_mib+" MiB · "+T("结果 ","Results ")+info.output_mib+" MiB · "+T("临时 ","Temp ")+(info.temporary_mib||0)+" MiB");
    if(!start)return;
    pending=true;runButton();
    const next=await submitSolver("/api/smatrix/run",body,"S · "+config.name,
      ()=>smRevision===revision&&!inProgress(job));
    if(!next)return;
    $("sm-dialog").close();shownId=next.id;report=null;updateJob(next);page("results");
  }catch(e){smStatus(e.message,true)}
  finally{pending=false;runButton();smEnabled(true)}
}
function setupMatrix(enabled){
  smAvailable=enabled===true;
  if(!smAvailable)return;
  $("sm-dialog").oncancel=e=>{if(smBusy)e.preventDefault()};
  $("sm-close").onclick=()=>$("sm-dialog").close();
  $("sm-check").onclick=()=>smSubmit(false);
  $("sm-start").onclick=()=>smSubmit(true);
  $("sm-editor").oninput=e=>{
    const v=e.target;
    if(v.dataset.smField!=="duration_fs"||!smDraft||smBusy)return;
    smDurationFs=Number.isFinite(v.valueAsNumber)?v.valueAsNumber:null;
    $("sm-time-window").textContent=smTimeWindow();
    $("sm-summary").textContent=smSummary();smStatus("");
  };
  $("sm-editor").onchange=e=>{
    const v=e.target,k=v.dataset.smField,index=v.closest("tr")?.dataset.smPort;
    if(v.id==="sm-section-choice"&&smDraft&&!smBusy){
      smSectionPort=Number(v.value);smPaintMap();return;
    }
    if(!k||k==="duration_fs"||!smDraft||smBusy)return;
    const item=index==null?smDraft:smDraft.ports[+index];
    item[k]=v.type==="number"?(Number.isFinite(v.valueAsNumber)?v.valueAsNumber:null):v.value;
    if(index!=null){
      if(k==="name"&&$("sm-section-choice"))$("sm-section-choice").options[Number(index)+1].textContent="YZ · P"+(Number(index)+1)+" · "+item.name;
      smPaintMap();
      v.closest("tr").querySelector("[data-sm-coordinates]").textContent=smCoords(item,config.spacing_nm);
    }else $("sm-frequency").textContent=smFrequency(smDraft);
    smStatus("");
  };
  $("sm-editor").onclick=e=>{
    const b=e.target.closest("button");
    if(!b||!smDraft||smBusy)return;
    const {smAct,smRemove,smWave:w}=b.dataset;
    if(smAct==="zoom"){
      smMapZoom=!smMapZoom;
      b.setAttribute("aria-pressed",String(smMapZoom));
      return;
    }
    if(smAct==="section-export"){
      const svg=$("sm-map").querySelector("svg");
      if(svg)download(new Blob([new XMLSerializer().serializeToString(svg)],{type:"image/svg+xml"}),"port-"+(smSectionPort+1)+"-YZ.svg");
      return;
    }
    if(smAct==="section-retry")return smPaintMap();
    if(smAct==="suggest")return openMatrix(true);
    if(smAct==="extend"){
      const dt=smDtFs(config);
      if(smStepCount(smDurationFs,dt)===null)return smStatus(smTimeWindow(),true);
      smDurationFs=+Math.min(100000*dt,smDurationFs*1.5).toPrecision(15);
    }
    else if(smAct==="add"&&smDraft.ports.length<8){
      const last=smDraft.ports.at(-1);
      smDraft.ports.push({...last,name:"P"+(smDraft.ports.length+1)});
    }else if(smRemove!=null&&smDraft.ports.length>2)smDraft.ports.splice(+smRemove,1);
    else if(w){if(smWave===w)return;smSetWave(w)}
    smRender();smStatus("");
    if(w)$("sm-wave-"+w)?.focus({preventScroll:true});
  };
}

let smView=null;
const smFmt=n=>Number.isFinite(n)?String(+n.toPrecision(5)):"—";
function smMetric(){
  return {power:"|S|²",db:"dB",phase:T("相位 · rad","Phase · rad"),
    delay:T("群时延 · fs","Delay · fs"),real:"Re S",imag:"Im S"};
}
function smValue(d,k,i,j,key){
  const a=d.real[k][i][j],b=d.imag[k][i][j],v=a*a+b*b;
  switch(key){
    case "power":return v;
    case "db":return v>0?10*Math.log10(v):null;
    case "phase":return v>0?Math.atan2(b,a):null;
    case "delay":{const t=d.group_delay_s?.[k]?.[i]?.[j];return Number.isFinite(t)?t*1e15:null}
    case "real":return a;
    case "imag":return b;
  }
}
function smCurve(d,view){
  const {i,j,k,metric}=view;
  const values=d.frequency_hz.map((_,f)=>smValue(d,f,i,j,metric));
  const valid=values.filter(Number.isFinite);
  if(!valid.length)return '<p>'+T("无有效数据。请检查模拟时窗和频率采样。","No valid points. Check run duration and frequency sampling.")+'</p>';
  if(values.length===1)return "";
  const lo=Math.min(...valid),hi=Math.max(...valid),pad=Math.max((hi-lo)*.08,Math.abs(hi)*1e-5,1e-12);
  const left=Math.min(...d.wavelength_nm),right=Math.max(...d.wavelength_nm);
  if(!(right>left))return "";
  const x=f=>115+630*(d.wavelength_nm[f]-left)/(right-left);
  const y=v=>18+177*(hi+pad-v)/(hi-lo+2*pad);
  let path="",ticks="",last=false;
  for(let n=0;n<5;n++){
    const tick=hi+pad-n*(hi-lo+2*pad)/4,b=18+n*177/4;
    ticks+=`<path d="M115 ${b}h630" stroke="#dfebf1"/><text x="107" y="${b+4}" text-anchor="end">${+tick.toPrecision(7)}</text>
      <text x="${115+157.5*n}" y="217" text-anchor="middle">${+(left+(right-left)*n/4).toPrecision(9)}</text>`;
  }
  values.forEach((v,f)=>{
    const ok=Number.isFinite(v);
    const branchCut=metric==="phase"&&last&&Math.abs(v-values[f-1])>Math.PI;
    if(ok)path+=(last&&!branchCut?"L":"M")+x(f)+" "+y(v);
    last=ok;
  });
  return `<svg class="sm-curve" role="img" viewBox="0 0 810 248" aria-label="S${i+1}${j+1} · ${smMetric()[metric]} · λ (nm)">
    <g fill="#536b7e" font-size="13">${ticks}<text x="430" y="239" text-anchor="middle">λ (nm)</text>
      <text transform="translate(14 107) rotate(-90)" text-anchor="middle">${smMetric()[metric]}</text></g>
    <path d="${path}" fill="none" stroke="#007caa" stroke-width="2"/>
    <path d="M${x(k)} 18v177" stroke="#ca671f" stroke-dasharray="3 3"/>
    ${Number.isFinite(values[k])?`<circle cx="${x(k)}" cy="${y(values[k])}" r="4" fill="#b65d1b"/>`:""}</svg>`;
}
function smMatrixHtml(d,v){
  const {i,j,k,metric}=v,ports=d.spec.ports;
  const rows=ports.map((out,r)=>`<tr><th title="${esc(out.name)}">${r+1} · ${esc(out.name)}</th>`+
    ports.map((inc,c)=>{
      const value=smValue(d,k,r,c,metric),power=smValue(d,k,r,c,"power");
      const tint=(.025+.17*Math.min(1,Math.sqrt(power))).toFixed(3);
      return `<td><button aria-label="S${r+1}${c+1} · ${smMetric()[metric]} ${smFmt(value)}" aria-pressed="${r===i&&c===j}" data-sm-pair="${r},${c}"
        style="background:rgba(0,125,162,${tint})" title="${esc(inc.name)} → ${esc(out.name)}">${smFmt(value)}</button></td>`;
    }).join("")+"</tr>").join("");
  return `<div class="sm-table"><table><thead><tr><th>${T("出 ↓ / 入 →","Out ↓ / In →")}</th>${ports.map((inc,p)=>
    `<th title="${esc(inc.name)}">${p+1} · ${esc(inc.name)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>`;
}
function showMatrix(d,id,info){
  const ports=d.spec.ports;
  const output=$("output");
  const saved=smView?.id===id&&output.querySelector(".sm-data");
  const scroll=saved?output.querySelector(".sm-table")?.scrollLeft:0;
  const expanded=saved?[...output.querySelectorAll("details[open]")].map(node=>node.dataset.smNote):[];
  if(smView?.id!==id){
    const wl=d.config.sources[0].wavelength_nm;
    const k=d.wavelength_nm.reduce((a,v,f)=>Math.abs(v-wl)<Math.abs(d.wavelength_nm[a]-wl)?f:a,0);
    smView={id,i:Math.max(0,ports.findIndex(p=>p.side!==ports[0].side)),j:0,k,metric:"power",info};
  }
  const {i,j,k,metric}=smView;
  const f=d.frequency_hz[k],cw=d.frequency_hz.length===1;
  const names=smMetric();
  const value=m=>smFmt(smValue(d,k,i,j,m));
  const warnings=(d.warnings||[]).map(w=>{
    const [zh,en]=w.split(" / ");return `<p class="sm-bad">${esc(T(zh,en||zh))}</p>`;
  }).join("");
  smView.info=info;
  const downloads=[["dat","INTERCONNECT .dat",T("频率 (Hz)、线性幅度与展开相位 (rad)","Frequency (Hz), magnitude and unwrapped phase (rad)")],
    ["csv","CSV",T("每频点、每通道一行，含诊断与群时延 (s)","One row per frequency and channel with diagnostics and delay (s)")],
    ["npz","NPZ",T("复矩阵 S[频率, 输出, 输入]、模型及端口设置","Complex S[frequency, output, input], model and port definitions")]];
  const diag=[["sigma_max",T("最大奇异值 σₘₐₓ","Largest σ")],["reciprocity_error",T("互易偏差","Reciprocity error")],
    ["window_error",T("时窗偏差","Window error")],["incident_leakage",T("入射串扰","Incident leakage")],
    ["condition_number",T("条件数","Condition number")]];
  $("details").innerHTML=info+meta(T("独立激励","Independent launches"),ports.length)+
    phaseFitResult(d.config)+
    meta(T("Yee 介质界面","Yee interfaces"),interfaceLabel(d.config))+
    meta(T("每端口步数","Steps per port"),d.config.steps)+
    meta(T("每端口时长","Time per port"),smFmt(d.config.steps*smDtFs(d.config))+" fs")+
    meta(T("频率点","Frequencies"),d.frequency_hz.length)+
    '<h3 class="sm-diagnostic">'+T("诊断 · ","Diagnostics · ")+format(f/1e12)+" THz</h3>"+
    diag.map(([key,label])=>meta(label,Number.isFinite(d[key]?.[k])?+d[key][k].toPrecision(8):"—")).join("");
  $("analysis-bar").hidden=$("analysis-notice").hidden=true;
  $("output").innerHTML=`<section class="sm-data">
    <div class="sm-tools"><h2>${ports.length} × ${ports.length} · ${T("单模散射矩阵","Single-mode S-matrix")}</h2>
      ${downloads.map(([fmt,text,hint])=>`<button data-sm-export="${fmt}" class="tint" title="${hint}">${icon("download")}${text}</button>`).join("")}</div>
    <div class="sm-scope">${d.config.shape[2]>1?T("三维 · 类 TE 基模","3D · quasi-TE fundamental"):T("二维 · Ey 基模","2D · Ey fundamental")} · ${cw?T("连续波 · 单频","CW · single frequency"):T("高斯脉冲","Gaussian pulse")+" · "+d.frequency_hz.length+T(" 个频点"," frequencies")} ·
      ${T("下载包含所有频点和端口对","Downloads include every frequency and port pair")}</div>
    ${warnings?'<div class="sm-warnings"><b>'+T("全频段诊断提示","Sweep warnings")+'</b>'+warnings+'</div>':""}
    <div class="sm-controls"><label>λ (nm) <select data-sm-param="k" ${cw?"disabled":""}>${d.wavelength_nm.map((wl,n)=>
      `<option value="${n}" ${n===k?"selected":""}>${+wl.toPrecision(9)}</option>`).join("")}</select></label>
      <small>${+(f*1e-12).toPrecision(9)} THz</small>
      ${cw?"":`<input type="range" aria-label="λ (nm)" aria-valuetext="${format(d.wavelength_nm[k])} nm" data-sm-param="sample"
        min="0" max="${d.wavelength_nm.length-1}" value="${d.wavelength_nm.length-1-k}">`}
      <select aria-label="${T("显示量","Metric")}" data-sm-param="metric">${Object.entries(names).filter(([key])=>!cw||key!=="delay").map(([key,label])=>
      `<option value="${key}" ${key===metric?"selected":""}>${label}</option>`).join("")}</select></div>
    ${smMatrixHtml(d,smView)}
    <p class="help">${T("行是输出，列是输入。点击单元切换通道，底色表示幅值。","Rows are outputs and columns are inputs. Select a cell to inspect its channel. Tint encodes magnitude.")}</p>
    <section class="sm-trace"><h3>S${i+1}${j+1} · ${esc(ports[j].name)} → ${esc(ports[i].name)} · ${names[metric]}</h3>
      <div class="sm-values"><span>Re ${value("real")}</span><span>Im ${value("imag")}</span><span>|S|² ${value("power")}</span>
      <span>${value("db")} dB</span><span>φ ${value("phase")} rad</span>${cw?"":`<span>τ ${value("delay")} fs</span>`}</div>
      ${smCurve(d,smView)}</section>
    <p class="help">${T("功率归一至各参考面的基模，采用 exp(−iωt)。界面相位为主值，DAT 含完整展开相位。破折号代表未定义或未收敛。","Fundamental-mode power normalization at each plane, exp(−iωt). Phase is wrapped here and unwrapped in DAT. Dashes indicate undefined or unresolved data.")}</p>
    <details data-sm-note="ports"><summary>${T("参考面与端口顺序","Reference planes and port order")}</summary>
      <p>${d.config.shape[2]>1?T("入射方向 · X 参考面 · Y 窗口 [Y₀, Y₁) · Z 窗口 [Z₀, Z₁)。","Incident direction · X reference plane · Y span [Y₀, Y₁) · Z span [Z₀, Z₁)."):T("入射方向 · X 参考面 · Y 窗口 [Y₀, Y₁)。","Incident direction · X reference plane · Y span [Y₀, Y₁).")}</p>
      ${ports.map((p,n)=>meta((n+1)+" · "+p.name,(p.side==="left"?"+X · ":"−X · ")+smCoords(p,d.spacing_nm)+" µm")).join("")}</details>
    <details data-sm-note="quality"><summary>${T("诊断与导出说明","Diagnostics and export formats")}</summary>
      <p>${T("侧栏诊断对应所选频点。σₘₐₓ 大于 1 提示可能违反无源性。互易偏差为 max |S − Sᵀ|。时窗偏差比较两次时窗得到的 S。入射串扰与条件数用于检查激励隔离及数值稳定性。",
        "Side-panel diagnostics apply to the selected frequency. σₘₐₓ above 1 suggests a possible passivity violation. Reciprocity error is max |S − Sᵀ|. Window error compares S in two time windows. Leakage and condition number assess input isolation and numerical stability.")}</p>
      ${downloads.map(([,name,hint])=>meta(name,hint)).join("")}</details>
  </section>`;
  const table=output.querySelector(".sm-table");
  if(table&&scroll)table.scrollLeft=scroll;
  for(const node of output.querySelectorAll("details[data-sm-note]"))node.open=expanded.includes(node.dataset.smNote);
}
function smResultChange(node){
  const key=node.dataset.smParam;
  if(!key||!report||shownId!==smView?.id)return;
  if(key==="metric")smView.metric=node.value;
  if(key==="k")smView.k=+node.value;
  if(key==="sample")smView.k=report.wavelength_nm.length-1-Number(node.value);
  showMatrix(report,shownId,smView.info);
  $("output").querySelector(`[data-sm-param="${key}"]`)?.focus?.({preventScroll:true});
}
async function smResultButton(button){
  const {smPair,smExport}=button.dataset;
  if(!report||shownId!==smView?.id)return;
  if(smPair){
    [smView.i,smView.j]=smPair.split(",").map(Number);
    showMatrix(report,shownId,smView.info);
    $("output").querySelector(`[data-sm-pair="${smPair}"]`)?.focus?.({preventScroll:true});return;
  }
  if(smExport){
    const key=shownId;
    const url=jobPath(key)+(smExport==="npz"?"/download":"/export?format="+smExport);
    try{download(await api(url,undefined,true),"photfdtd-S-"+key.slice(0,10)+"."+smExport)}
    catch(e){toast(e.message,true)}
  }
}
