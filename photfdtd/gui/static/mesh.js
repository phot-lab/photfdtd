// Physical refinement intervals are project settings. Only the server produces
// the graded grid, snapped samples and stable time step used by the worker.
let refinementAvailable=false,localDraft=null;
const localGrid=c=>!!c?.mesh_regions?.length;
function meshIndex(e,nm){
  let l=0,h=e.length-1;
  while(h-l>1){
    const mid=(l+h)>>1;
    if(nm+1e-10>=e[mid])l=mid;else h=mid;
  }
  return l;
}
function meshCenter(data,i){
  const edges=data.config?._mesh_edges_nm?.[i];
  return edges?meshIndex(edges,edges.at(-1)/2):Math.floor(data.shape[i]/2);
}
function sampleAtCenter(component,i){
  return !component||component.startsWith("|")||component.length===1||
    (component[0]==="E")===(component.at(-1)==="xyz"[i]);
}
function sampleNm(e,index,component,axis){
  return e.length===2?0:sampleAtCenter(component,axis)?(e[index]+e[index+1])/2:e[index];
}
function requireMesh(c,m){
  if(!localGrid(c))return;
  if(!m||!c.shape.every((n,i)=>{
    const e=m.edges_nm?.[i];
    return e?.length===m.shape[i]+1&&e[0]===0&&Math.abs(e.at(-1)-n*c.spacing_nm)<1e-5&&
      e.every((v,j)=>Number.isFinite(v)&&(!j||v>e[j-1]));
  }))throw Error(T("未收到有效的非均匀网格，请更新服务后重试。","Missing or invalid nonuniform mesh. Update the server and try again."));
}
function showRefinement(c,data){
  requireMesh(c,data.mesh);
  if(!data.mesh&&!graph.refinement)return;
  graph.refinement=data.mesh||null;
  showStats();graph.draw();
}
function refinementButton(){
  if(!refinementAvailable&&!localGrid(config))return "";
  return `<button id="refine-open" class="tint" aria-haspopup="dialog">${T("局部加密","Refinement")}${localGrid(config)?" · "+config.mesh_regions.length:""}</button>`;
}
function localAxes(c){
  return [0,1,2].filter(i=>c.shape[i]>1);
}
function localFields(){
  const {c,rules}=localDraft;
  $("local-add").disabled=rules.length>=64;
  $("local-clear").disabled=!rules.length;
  $("local-rules").innerHTML=rules.map((r,index)=>{
    const axis=localAxes(c).map(i=>`<option value="${"xyz"[i]}" ${"xyz"[i]===r.axis?"selected":""}>${"XYZ"[i]}</option>`).join("");
    const field=(key,label,n,min,max)=>`<label>${label}<input type="number" step="any" required
      data-rule="${key}" min="${min}" max="${max}" value="${Number.isFinite(n)?meshNumber(n):""}"></label>`;
    const span=c.shape["xyz".indexOf(r.axis)]*c.spacing_nm;
    const remove=T("移除此区段","Remove interval")+" "+(index+1);
    return `<div class="local-row" data-row="${index}">
      <label>${T("坐标轴","Axis")}<select data-rule="axis">${axis}</select></label>
      ${field("start_nm",T("起点","Start")+" (nm)",r.start_nm,0,span)}
      ${field("end_nm",T("终点","End")+" (nm)",r.end_nm,0,span)}
      ${field("spacing_nm",T("最大步长","Max step")+" (nm)",r.spacing_nm,.01,c.spacing_nm)}
      ${field("factor",T("加密倍率","Refinement")+" ×",c.spacing_nm/r.spacing_nm,1,c.spacing_nm/.01)}
      ${field("growth",T("相邻步长比上限","Max ratio"),r.growth??1.25,1,2)}
      <button aria-label="${remove}" title="${remove}" data-remove="${index}">×</button>
    </div>`;
  }).join("")||`<p>${T("无加密区段 · 均匀网格","No intervals · uniform grid")}</p>`;
}
function localChanged(){
  localDraft.trial=null;localDraft.seq++;
  $("local-apply").disabled=true;
  $("local-preview").disabled=false;
  $("local-plan").innerHTML="";$("local-status").textContent="";
}
function changeLocalField(el){
  const key=el.dataset.rule;if(!key||!localDraft)return;
  const row=el.closest("[data-row]"),r=localDraft.rules[+row.dataset.row],c=localDraft.c;
  localChanged();
  if(key==="axis"){
    r.axis=el.value;
    const end=c.shape["xyz".indexOf(r.axis)]*c.spacing_nm;
    for(const name of ["start_nm","end_nm"])row.querySelector('[data-rule="'+name+'"]').max=end;
    return;
  }
  const n=el.value===""?NaN:Number(el.value);
  if(key==="factor"||key==="spacing_nm"){
    const other=n>0?c.spacing_nm/n:NaN;
    r.spacing_nm=key==="spacing_nm"?n:other;
    row.querySelector(key==="spacing_nm"?'[data-rule="factor"]':'[data-rule="spacing_nm"]').value=Number.isFinite(other)?meshNumber(other):"";
  }else r[key]=n;
}
function appendLocal(){
  const {c,rules}=localDraft;
  if(rules.length>=64)return;
  const axes=localAxes(c),i=axes[(rules.length+1)%axes.length],n=c.shape[i],dx=c.spacing_nm;
  rules.push({axis:"xyz"[i],start_nm:Math.floor(n*.4)*dx,end_nm:Math.ceil(n*.6)*dx,
    spacing_nm:Math.max(.01,dx/2),growth:1.3});
  localChanged();localFields();
  $("local-rules").lastElementChild?.scrollIntoView({block:"nearest"});
}
function localPlan(data){
  const c=data.config,m=data.mesh,shape=m?.shape||c.shape,r=data.report;
  const count=(n,steps)=>n.reduce((a,b)=>a*b,steps);
  const ratio=count(shape,c.steps)/count(graph.refinement?.shape||config.shape,config.steps);
  const stats=[
    [T("设计网格","Design grid"),c.shape.join(" × ")],
    [T("求解网格","Solver grid"),shape.join(" × ")],
    [T("总格数","Cells"),cells(shape)],
    [T("相对当前更新次数","Cell updates vs current"),meshNumber(ratio)+" ×"],
    ["Δt",meshNumber(r.dt_fs)+" fs"],
    [T("步数 / 时长","Steps / duration"),c.steps+" / "+meshNumber(r.actual_duration_fs)+" fs"],
    [T("预计内存","Estimated RAM"),data.estimated_mib+" MiB"],
    [T("结果磁盘","Results on disk"),data.output_mib+" MiB"],
    [T("源与探测器最大偏移","Max source / probe shift"),meshNumber(m?.max_error_nm||0)+" nm"]
  ];
  const scratch=data.temporary_mib??data.recording?.temporary_mib;
  if(scratch>0)stats.push([T("临时空间","Scratch space"),scratch+" MiB"]);
  const strips=localAxes(c).map(i=>{
    const end=c.shape[i]*c.spacing_nm;
    const e=m?.edges_nm[i],n=shape[i],width=720;
    // Keep at most one actual boundary per horizontal display pixel.
    let path="",last=-1;
    const marks=Math.min(n,width);
    for(let k=0;k<=marks;k++){
      let j=Math.floor(k*n/marks);
      if(e&&n>marks&&k<marks)j=meshIndex(e,k*end/marks);
      if(j===last)continue;
      last=j;
      path+="M"+((e?e[j]:j*c.spacing_nm)/end*width).toFixed(3)+" 0v20";
    }
    const title="XYZ"[i]+" · "+shape[i]+T(" 格"," cells")+" · Δ "+
      meshNumber(m?.min_nm[i]??c.spacing_nm)+"–"+meshNumber(m?.max_nm[i]??c.spacing_nm)+" nm";
    return `<div class="local-strip"><span>${title}</span><span>0 – ${meshNumber(end)} nm</span>
      <svg aria-hidden="true" viewBox="0 0 720 20" preserveAspectRatio="none"><path d="${path}" stroke="currentColor" stroke-width=".65"/></svg></div>`;
  }).join("");
  return `<div class="local-stats">${stats.map(([l,v])=>meta(l,v)).join("")}</div>${strips}`;
}
async function previewLocal(){
  const draft=localDraft,{c,rules}=draft,seq=++draft.seq;
  $("local-preview").disabled=$("local-apply").disabled=true;
  $("local-status").textContent=T("正在计算网格…","Computing mesh…");
  draft.trial=null;
  try{
    for(const r of rules){
      const length=c.shape["xyz".indexOf(r.axis)]*c.spacing_nm;
      if(!(r.start_nm>=0&&r.end_nm>r.start_nm&&r.end_nm<=length&&r.spacing_nm>=.01&&r.spacing_nm<=c.spacing_nm&&
        (r.growth??1.25)>1&&(r.growth??1.25)<=2))throw Error(T("请检查区段范围、步长和相邻步长比。","Check interval bounds, step and growth ratio."));
    }
    const data=await api("/api/remesh",{config:c,spacing_nm:c.spacing_nm,mesh_regions:rules});
    if(draft!==localDraft||draft.seq!==seq)return;
    if((data.config.mesh_regions?.length||0)!==rules.length)throw Error(T("服务未采用请求的区段。","Server did not apply the requested intervals."));
    requireMesh(data.config,data.mesh);checkMirrorResponse(c,data);
    $("local-plan").innerHTML=localPlan(data);
    $("local-status").textContent=T("预览完成 · 应用后更新模型","Preview ready · apply to update the model");
    draft.trial=data;$("local-apply").disabled=false;
    $("local-plan").scrollIntoView?.({block:"nearest"});
  }catch(e){
    if(draft===localDraft&&draft.seq===seq)$("local-status").textContent=localizedError(e.message);
  }finally{
    if(draft===localDraft&&draft.seq===seq)$("local-preview").disabled=false;
  }
}
function closeLocal(){
  localDraft=null;$("local-mesh").close();
}
async function applyLocal(){
  const draft=localDraft;
  if(!draft?.trial)return;
  if(draft.c!==config||draft.version!==revision){
    localChanged();$("local-status").textContent=T("模型已变更，请重新打开加密设置。","Model changed. Reopen refinement settings.");return;
  }
  closeLocal();
  await commitMesh(draft.trial);
}
function openLocal(){
  if(!refinementAvailable||meshing)return;
  const c=config;
  localDraft={c,version:revision,seq:0,rules:structuredClone(c.mesh_regions||[])};
  $("local-title").textContent=T("局部网格加密","Local mesh refinement");
  $("local-close").setAttribute("aria-label",T("关闭","Close"));
  $("local-clear").textContent=T("恢复均匀网格","Reset to uniform");
  $("local-add").textContent=T("添加区段","Add interval");
  $("local-preview").textContent=T("预览网格","Preview mesh");
  $("local-apply").textContent=T("应用","Apply");
  const domains=localAxes(c).map(i=>"XYZ"[i]+" 0–"+meshNumber(c.shape[i]*c.spacing_nm)+" nm").join(" · ");
  $("local-notes").innerHTML=`<strong>${T("基础步长","Base step")} ${c.spacing_nm} nm · ${domains}</strong>
    <p>${T("各区段沿其他轴贯穿全域。区间向外对齐基础网格，重叠或相接区间取更细步长。加密倍率为基础步长除以目标步长，实际值以预览为准。",
    "Each interval spans the other axes. Bounds snap outward to base edges. Touching intervals share the finer step. Refinement is the base step divided by the target step. Preview the actual spacing.")}</p>
    <p>${T("使用全域无损对角共形。保留 PML 和相邻一格基础网格，并为过渡留出空间。导模源和端口法向须连续三格保持基础步长。",
    "Full, lossless domain with diagonal conformal interfaces. Leave the PML and one adjacent base cell plus room for transitions. Keep three base cells normal to modal sources and ports.")}</p>
    <details><summary>${T("支持范围与限制","Compatibility and limits")}</summary>
    <p>${T("支持普通场、探测器与导模端口。暂不支持镜像、XY 耦合、专用光学示例、反透射和焦点采集、电压源、电流探测、独立模式或 S 参数。空间高斯源要求均匀孔径。",
      "Supports ordinary fields, probes and modal ports. Excludes mirrors, XY coupling, dedicated optical projects, R/T and focus recording, voltage sources, current probes, standalone modes and S-parameters. Gaussian beams need a uniform aperture.")}</p>
    <p>${T("最多 64 个区段，网格总计不超过 3200 万格。目标步长至少 0.01 nm，相邻步长比上限需大于 1 且不超过 2。更新次数仅用于比较计算量。",
      "Up to 64 intervals and 32 million cells in total. Minimum target step 0.01 nm. Set the adjacent step ratio above 1 and at most 2. Cell updates estimate computational work.")}</p></details>`;
  if(c.phase_fit)$("local-notes").insertAdjacentHTML("afterbegin",`<p>${T("添加加密区段前，请在仿真区域关闭轴向色散拟合。","Turn off axial dispersion fitting in Simulation region before adding refinement intervals.")}</p>`);
  localChanged();localFields();$("local-mesh").showModal();
  if(localGrid(c))previewLocal();
}
function setupRefinement(available){
  refinementAvailable=available===true;
  $("solver").onclick=e=>{if(e.target.closest("#refine-open"))openLocal()};
  $("local-close").onclick=closeLocal;
  $("local-mesh").oncancel=()=>{localDraft=null};
  $("local-clear").onclick=()=>{localDraft.rules=[];localChanged();localFields()};
  $("local-add").onclick=appendLocal;
  $("local-preview").onclick=previewLocal;
  $("local-apply").onclick=applyLocal;
  $("local-rules").oninput=e=>changeLocalField(e.target);
  $("local-rules").onclick=e=>{
    const i=e.target.dataset.remove;
    if(i==null)return;
    localDraft.rules.splice(+i,1);localChanged();localFields();
  };
}
