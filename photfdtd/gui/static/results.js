"use strict";
// A recipe only names archived samples. The model in the other tab may be
// unrelated and must never be used to choose a component, plane or detector.
let book, draft, previewTimer, previewTicket=0, replayTicket=0;
const probeKinds=["trace","spectrum","phase","profile"];
const cloneRecipe=a=>JSON.parse(JSON.stringify(a));
const selectedRecipe=()=>book?.analyses.find(item=>item.id===book.selected);
const recipeBase=()=>jobPath(book.job);
function recipeNames(){
  const {rt,focus,ports}=analysisNames();
  return {trace:t("时域信号"),spectrum:T("幅度谱","Amplitude spectrum"),phase:T("相位谱","Phase spectrum"),
    profile:T("末帧场剖面","Final field profile"),rt,focus,ports};
}
function recipeHelp(kind){
  return {
    trace:T("时间窗按采样时刻截取，留空使用全时窗。线和块探测器显示空间均值。","Select sample times, or leave blank for the full trace. Extended probes use a spatial mean."),
    spectrum:T("单边幅度谱采用 Hann 窗，少于 4 点用矩形窗。留空保留全部采样。","One-sided amplitudes use a Hann window, rectangular below 4 samples. Blank bounds use all samples."),
    phase:T("相位以 t = 0 为参考。直流、奈奎斯特频点及低于交流峰值百万分之一处留空。","Phase is relative to t = 0. DC, Nyquist and bins below one millionth of the AC peak are omitted."),
    profile:T("沿所选方向提取末帧整条场线，坐标为零基格点。","Extract the entire line from the final field. Coordinates are zero-based grid indices."),
    rt:T("选择源和样品之间的反射面，以及样品之后的透射面。按参考入射功率归一化。","Choose R between source and sample, T beyond the sample. Normalized to reference incident power."),
    focus:T("从单频 Ey 复场提取剖面。观察面须在出射面后，坐标为零基格点。","Extract a monochromatic Ey profile. The observation plane must follow the exit. Use zero-based indices."),
    ports:T("各输出以输入线前向基模功率归一化。每条 Y 线应横跨一个直波导及两侧包层。","Each output is normalized to the forward input mode. Span one straight core and both claddings on each Y line.")
  }[kind];
}
function recipeTitle(item){
  return item.original&&item.name==="Original"?T("原始分析","Original analysis"):item.name;
}
function recipeBar(){
  const bar=$("analysis-bar"),items=book.analyses,active=selectedRecipe();
  const options=items.map(item=>`<option value="${esc(item.id)}" ${item===active?"selected":""}>${esc(recipeTitle(item))} · ${recipeNames()[item.analysis.kind]}</option>`);
  bar.hidden=false;
  bar.innerHTML=`<label>${T("分析","Analyses")} · ${items.length}
    <select data-recipe-list ${items.length?"":"disabled"}>${options.join("")||" <option>"+T("尚未添加","None saved")+"</option>"}</select></label>
    <button class="tint" data-recipe="create">${icon("plus")}${T("新增分析","Add analysis")}</button>`+
    (active?`<button data-recipe="update">${icon("edit")}${T("编辑","Edit")}</button>
      <button data-recipe="duplicate">${icon("layers")}${T("复制","Duplicate")}</button>
      <button data-recipe="delete">${icon("trash")}${T("删除","Delete")}</button>`:"")+
    `<small>${T("已采集","Recorded")} · ${analysisNames()[report.capture?.kind||"off"]}</small>`;
}
function recipeSummary(data){
  const target=$("result-summary");
  if(!target)return;
  const kept=report.capture?.reference_keep||report.config.analysis?.reference_keep||[];
  target.innerHTML=opticsSummary(data)+(["rt","focus","fwg","grating","tff"].includes(data?.kind)?
    meta(T("参考器件","Reference objects"),kept.map(i=>report.config.objects[i]?.name).join(", ")||T("空背景","Blank")):"");
}
function recipeNotice(message,rerun=false){
  const node=$("analysis-notice");
  node.hidden=!message;
  node.innerHTML=esc(message)+(rerun?` <button class="tint" type="button">${T("设置补采","Set up rerun")}</button>`:"");
}
async function loadRecipes(id,seq,same){
  const previous=book?.job===id?book.selected:null;
  const original=report.optics;
  let list;
  try{list=await api(jobPath(id)+"/analyses")}
  catch(error){
    if(seq!==requestSeq)return;
    book=null;
    recipeNotice(error.message);
    if(!original&&chart.kind==="optics")chart.kind="field";
    recipeSummary(original);controls();plot();return;
  }
  if(seq!==requestSeq)return;
  book={...list,job:id,original,selected:previous};
  const selected=selectedRecipe()||book.analyses[0];
  return selectRecipe(selected?.id,!same||chart.kind==="optics");
}
async function selectRecipe(id,show=true){
  const ticket=++replayTicket,seq=requestSeq;
  book.selected=id;
  const item=selectedRecipe(),active=book;
  recipeBar();recipeNotice("");
  invalidatePlot();
  report.optics=null;
  recipeSummary(null);
  if(item){
    $("output").innerHTML=`<div class="empty">${T("正在分析已保存的采样…","Analyzing recorded samples…")}</div>`;
    try{
      const data=item.original&&book.original?book.original:
        (await api(recipeBase()+"/analyze",{id,revision:book.revision})).optics;
      if(ticket!==replayTicket||seq!==requestSeq||active!==book)return;
      report.optics=data;
      recipeSummary(data);
      if(show)chart.kind="optics";
    }catch(error){
      if(ticket!==replayTicket||seq!==requestSeq||active!==book)return;
      recipeNotice(error.message,error.missing);
    }
  }
  if(!report.optics&&chart.kind==="optics")chart.kind="field";
  controls();plot();
}
async function changeRecipe(action,extra={}){
  const active=book,seq=requestSeq;
  const data=await api(recipeBase()+"/analyses",{action,revision:book.revision,
    ...(action==="create"?{}:{id:book.selected}),...extra});
  if(active!==book||seq!==requestSeq)return;
  Object.assign(book,data);
  await selectRecipe(data.selected);
}
function recipeChannels(i){
  const d=report.detectors[i];
  if(!d)return report.components;
  return d.components?.length?d.components:[d.component];
}
function recipeDefault(kind){
  const c=report.config,cap=report.capture,ds=c.detectors;
  const detector=report.detectors[chart.detector]?chart.detector:0;
  const component=recipeChannels(kind==="profile"?-1:detector).includes(chart.component)?
    chart.component:recipeChannels(kind==="profile"?-1:detector)[0];
  if(kind==="profile")return {kind,component,axis:"xyz"[report.shape.findIndex(n=>n>1)],
    position:report.shape.map((n,i)=>meshCenter(report,i))};
  if(probeKinds.includes(kind))return {kind,component,detector};
  if(c.analysis?.kind===kind)return cloneRecipe(c.analysis);
  const probes=cap?.kind===kind?cap.detectors:ds.map((_,i)=>i);
  const ref={reference_keep:[...(cap?.kind===kind?cap.reference_keep||[]:[])]};
  if(kind==="rt")return {kind,reflection:probes[0]??0,transmission:probes[1]??1,...ref};
  if(kind==="focus"){
    const exit_x=c.objects.length?Math.max(...c.objects.map(o=>o.start[0]+o.size[0])):Math.floor(c.shape[0]/2);
    const x=probes.map(i=>ds[i].position[0]).find(x=>x>exit_x)??Math.min(c.shape[0]-c.pml-1,exit_x+Math.round(1500/c.spacing_nm));
    return {kind,exit_x,axis_y:Math.floor(c.shape[1]/2),plane_x:x,focus_nm:Math.max(1,x-exit_x)*c.spacing_nm,...ref};
  }
  const lines=probes.filter(i=>ds[i]?.type==="line"&&ds[i].size?.[1]>=3);
  const inlet=cap?.kind==="ports"?cap.input_probe:null;
  const same=lines.find(i=>inlet&&ds[i].position.join()===inlet.position.join()&&ds[i].size.join()===inlet.size.join());
  const input=same??(inlet?-1:lines[0]??0);
  const x=(ds[input]||inlet)?.position[0]??c.shape[0]/2;
  const outputs=lines.filter(i=>i!==input).slice(0,8);
  if(!outputs.length)outputs.push(input===0?1:0);
  return {kind,input,outputs,directions:outputs.map(i=>ds[i]?.position[0]<x?-1:1)};
}
function recipeNeeds(a){
  const c=report.config,cap=report.capture;
  if(probeKinds.includes(a.kind))return !report.detectors.length&&a.kind!=="profile"?
    T("缺少探测器时序。请先添加探测器并重新仿真。","No probe history. Add a probe and rerun."):"";
  if(!supportsRecording(c,a.kind))return T("该分析与当前网格维度不兼容。","This analysis is unavailable in the current grid.");
  if(a.kind==="rt"&&(cap?.kind==="rt"?cap.detectors.length:c.detectors.length)<2)
    return T("需要至少两个独立通量面。","At least two separate flux planes are required.");
  if(a.kind==="ports"&&(cap?.kind==="ports"?cap.detectors.length+Number(!!cap.input_probe):c.detectors.filter(d=>d.type==="line").length)<2)
    return T("需要沿 Y 的独立输入线和输出线。","Separate Y-directed input and output lines are required.");
  return "";
}
function recipeSelect(key,label,v,opts,index=""){
  return row(label,measurementOption(key,v,opts,index));
}
function recipeNumber(key,label,v,unit="",min=0,max=1e12,step="any"){
  const value=v==null?"":v;
  return row(label,`<span class="suffix"><input data-analysis="${key}" type="number" min="${min}" max="${max}" step="${step}" value="${esc(value)}" ${key.match(/^[tf]_/)?"":'required'}><span>${unit}</span></span>`);
}
function recipePair(a,key,unit,label){
  const [lo,hi]=["min","max"].map(x=>key+"_"+x+"_"+unit.toLowerCase());
  return `<div class="recipe-pair">${recipeNumber(lo,label+" "+T("起","min"),a[lo],unit)}${recipeNumber(hi,label+" "+T("止","max"),a[hi],unit)}</div>`;
}
function recipeProbes(a){
  const cap=report.capture,all=report.config.detectors;
  const ids=!probeKinds.includes(a.kind)&&cap?.kind===a.kind?cap.detectors:all.map((_,i)=>i);
  return Object.fromEntries(ids.filter(i=>a.kind!=="ports"||all[i].type==="line"&&all[i].size?.[1]>=3)
    .map(i=>[i,all[i].name+" · X "+all[i].position[0]+" / Y "+all[i].position[1]]));
}
function profileCoordinates(a){
  const edges=report.config._mesh_edges_nm;
  if(!edges)return "";
  return localAxes(report.config).filter(i=>"xyz"[i]!==a.axis).map(i=>{
    const k=a.position[i],e=edges[i];
    return "XYZ"[i]+" = "+(Number.isInteger(k)&&k>=0&&k<e.length-1?
      meshNumber(sampleNm(e,k,a.component,i))+" nm":"—");
  }).join(" · ");
}
function renderRecipe(){
  const a=draft.analysis,c=report.config,src=c.sources[0],kind=a.kind;
  const probes=recipeProbes(a);
  const allowed=Object.fromEntries(Object.entries(recipeNames()).filter(([key])=>
    probeKinds.includes(key)||supportsRecording(c,key)&&(modelDimension(c)<3||periodicY(c)||report.capture?.kind===key)));
  let html=recipeSelect("kind",T("分析类型","Analysis"),kind,allowed)+`<p class="help">${recipeHelp(kind)}</p>`;
  if(kind==="rt"&&modelDimension(c)===3)html+=`<p class="help">${T("仅适用于横向均匀、YZ 周期且法向入射的无损膜层。","Requires transversely uniform, lossless layers with periodic YZ and normal incidence.")}</p>`;
  const issue=recipeNeeds(a);
  if(!issue&&probeKinds.includes(kind)){
    const profile=kind==="profile";
    if(!profile)html+=recipeSelect("detector",t("探测器"),a.detector,probes);
    const comps=recipeChannels(profile?-1:a.detector);
    html+=recipeSelect("component",t("场分量"),a.component,Object.fromEntries(comps.map(v=>[v,v])));
    if(profile){
      const axes=Object.fromEntries(["x","y","z"].flatMap((v,i)=>report.shape[i]>1?[[v,v.toUpperCase()]]:[]));
      html+=recipeSelect("axis",T("剖面方向","Along"),a.axis,axes);
      for(let i=0;i<3;i++)if(a.axis!=="xyz"[i]&&c.shape[i]>1)
        html+=recipeNumber("position"+i,"XYZ"[i],a.position[i],t("格点"),0,c.shape[i]-1,1);
      if(c._mesh_edges_nm)html+='<p id="profile-nm" class="help">'+profileCoordinates(a)+'</p>';
    }else{
      html+=recipePair(a,"t","fs",T("时间","Time"));
      if(kind!=="trace")html+=recipePair(a,"f","THz",T("频率","Freq."));
    }
  }else if(!issue){
    if(kind==="rt"){
      html+=recipeSelect("reflection",T("反射 R","Reflection R"),a.reflection,probes)+
        recipeSelect("transmission",T("透射 T","Transmission T"),a.transmission,probes);
    }else if(kind==="focus"){
      const [nx,ny]=report.shape,p=c.pml;
      html+=recipeNumber("axis_y",T("光轴 Y","Axis Y"),a.axis_y,t("格点"),p,ny-p-1,1)
        +recipeNumber("exit_x",T("出射面 X","Exit X"),a.exit_x,t("格点"),0,nx-p-2,1)
        +recipeSelect("plane",T("观察面","Plane"),a.plane??-1,{"-1":T("自定义 X","Custom X"),...probes});
      if(a.plane_x!==undefined)html+=recipeNumber("plane_x",T("观察面 X","Plane X"),a.plane_x,t("格点"),p,nx-p-1,1);
      html+=recipeNumber("focus_nm",T("目标焦距","Focal length"),a.focus_nm,"nm",0,nx*c.spacing_nm);
    }else{
      const options={...probes},input=report.capture?.input_probe;
      if(input||a.input===-1)options[-1]=T("自动输入线","Recorded input")+(input?" · X "+input.position[0]:"");
      html+=recipeSelect("input",T("输入线","Input"),a.input,options);
      a.outputs.forEach((id,i)=>{
        html+=`<div class="measurement-port">`+
          recipeSelect("outputs",T("输出 ","Output ")+(i+1),id,probes,i)+
          recipeSelect("directions",T("方向","Direction"),a.directions[i],{1:"+X","-1":"−X"},i)+
          (a.outputs.length>1?analysisButton("remove",T("移除","Remove"),i):"")+"</div>";
      });
      if(a.outputs.length<8&&Object.keys(probes).some(v=>+v!==a.input&&!a.outputs.includes(+v)))html+=analysisButton("append",T("添加输出","Add output"));
    }
    if(kind!=="ports"){
      const keep=a.reference_keep||report.capture?.reference_keep||[];
      html+=`<details class="analysis-ref"><summary>${T("参考器件","Reference objects")} · ${keep.length||T("空背景","Blank")}</summary>
        <p class="help">${T("更换参考结构需重新采集。","Changing the reference requires a new run.")}</p>`+
        c.objects.map((o,i)=>`<label><input data-analysis="reference" data-index="${i}" type="checkbox" ${keep.includes(i)?"checked":""}>${esc(o.name)}</label>`).join("")+"</details>";
    }
    if(kind!=="focus"&&src.waveform==="gaussian"){
      const wl=src.wavelength_nm;
      html+=recipeSelect("range",T("波段","Band"),Number(a.min_nm!==undefined),{0:T("自动","Automatic"),1:t("自定义")});
      if(a.min_nm!==undefined)html+=recipeNumber("min_nm",T("起始波长","From"),a.min_nm,"nm",.8*wl,1.3*wl)
        +recipeNumber("max_nm",T("终止波长","To"),a.max_nm,"nm",.8*wl,1.3*wl)
        +recipeNumber("samples",T("采样点数","Samples"),a.samples,"",2,401,1)
        +`<p class="help">${format(.8*wl)}–${format(1.3*wl)} nm · ${T("分辨率由仿真时窗决定。","Resolution is limited by run duration.")}</p>`;
    }else html+=meta(T("中心波长","Carrier"),src.wavelength_nm+" nm");
  }
  $("recipe-fields").innerHTML=html;
  schedulePreview();
}
function recipeWarning(message,allowRerun=false){
  $("recipe-preview").innerHTML=`<p class="bad">${esc(message)}</p>`;
  $("recipe-rerun").hidden=!allowRerun;
  $("recipe-save").disabled=true;
}
function recipeSparkline(data){
  // A fixed-size preview only. Numerical exports and the full plot use all
  // original samples and preserve gaps in unresolved phase bins.
  const y=data.y||data.T||data.intensity;
  if(!y?.length||y.length<2)return "";
  let lo=Infinity,hi=-Infinity;
  for(const v of y)if(Number.isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}
  if(!Number.isFinite(lo))return "";
  let path="",move=true;
  const stride=Math.ceil(y.length/420);
  for(let start=0;start<y.length;start+=stride){
    let ymin=Infinity,ymax=-Infinity,minIndex,maxIndex;
    for(let i=start;i<Math.min(start+stride,y.length);i++){
      if(!Number.isFinite(y[i])){move=true;continue}
      if(y[i]<ymin){ymin=y[i];minIndex=i}
      if(y[i]>ymax){ymax=y[i];maxIndex=i}
    }
    if(!Number.isFinite(ymin))continue;
    for(const i of new Set([minIndex,maxIndex].sort((a,b)=>a-b))){
      path+=(move?"M":"L")+(400*i/(y.length-1)).toFixed(2)+" "+(hi===lo?30:56-52*(y[i]-lo)/(hi-lo)).toFixed(2);
      move=false;
    }
  }
  const label=data.component||(data.T?"T":"|Ey|²");
  return `<div class="spark"><small>${esc(label)}</small><svg viewBox="0 0 400 60" aria-hidden="true"><path d="${path}"/></svg></div>`;
}
async function previewRecipe(ticket){
  const current=draft;
  if(!current||ticket!==previewTicket||current.job!==shownId)return;
  const item=selectedRecipe();
  const original=current.id&&item?.original&&book.original&&JSON.stringify(current.analysis)===JSON.stringify(item.analysis);
  try{
    const data=original?book.original:(await api(recipeBase()+"/analyze",{analysis:current.analysis})).optics;
    if(current!==draft||ticket!==previewTicket||current.job!==shownId)return;
    $("recipe-preview").innerHTML=recipeSparkline(data)+opticsSummary(data);
    $("recipe-save").disabled=false;
  }catch(error){
    if(current!==draft||ticket!==previewTicket)return;
    recipeWarning(error.message,error.missing);
  }
}
function schedulePreview(){
  clearTimeout(previewTimer);
  const ticket=++previewTicket,issue=recipeNeeds(draft.analysis);
  $("recipe-save").disabled=true;
  $("recipe-rerun").hidden=true;
  if(issue){
    recipeWarning(issue,supportsRecording(report.config,draft.analysis.kind)||probeKinds.includes(draft.analysis.kind));
    return;
  }
  if($("recipe-fields").querySelectorAll(":invalid").length){
    recipeWarning(T("请检查数值范围。","Check the numeric ranges."));return;
  }
  $("recipe-preview").textContent=T("正在读取采样…","Reading samples…");
  previewTimer=setTimeout(()=>previewRecipe(ticket),220);
}
function openRecipe(edit=false){
  const item=edit?selectedRecipe():null;
  const fallback=report.detectors.length?"trace":"profile";
  const kind=item?.analysis.kind||(probeKinds.includes(chart.kind)?chart.kind:report.capture?.kind||fallback);
  draft={job:shownId,revision:book.revision,id:item?.id,analysis:item?cloneRecipe(item.analysis):recipeDefault(kind)};
  $("recipe-title").textContent=edit?T("编辑分析","Edit analysis"):T("新增分析","Add analysis");
  $("recipe-name").value=item?item.name:recipeNames()[kind]+" "+(book.analyses.length+1);
  $("recipe-save").textContent=T("保存并查看","Save and view");
  $("recipe-rerun").textContent=T("设置补采","Set up rerun");
  renderRecipe();$("recipe").showModal();
}
function closeRecipe(){
  clearTimeout(previewTimer);previewTicket++;draft=null;$("recipe").close();
}
function updateRecipeField(el){
  if(!draft)return;
  const key=el.dataset.analysis,i=Number(el.dataset.index),a=draft.analysis;
  if(!key)return;
  if(key==="kind"){
    const name=$("recipe-name"),suffix=" "+(book.analyses.length+1);
    if(name.value===recipeNames()[a.kind]+suffix)name.value=recipeNames()[el.value]+suffix;
    draft.analysis=recipeDefault(el.value);
  }else if(key==="reference"){
    const kept=new Set(a.reference_keep||report.capture?.reference_keep||[]);
    if(el.checked)kept.add(i);else kept.delete(i);
    a.reference_keep=[...kept].sort((x,y)=>x-y);
    schedulePreview();return;
  }else if(key==="range"){
    if(+el.value){
      const wl=report.config.sources[0].wavelength_nm,delta=Math.min(.05*wl,50);
      Object.assign(a,a.kind==="rt"?{min_nm:.8*wl,max_nm:1.3*wl,samples:51}:{min_nm:wl-delta,max_nm:wl+delta,samples:201});
    }else{
      delete a.min_nm;delete a.max_nm;delete a.samples;
    }
  }else if(key==="detector"){
    a.detector=+el.value;
    if(!recipeChannels(a.detector).includes(a.component))a.component=recipeChannels(a.detector)[0];
  }else if(key==="plane"){
    if(+el.value<0){
      a.plane_x=report.config.detectors[a.plane]?.position[0]??a.exit_x+1;delete a.plane;
    }else{a.plane=+el.value;delete a.plane_x}
  }else if(key==="outputs"||key==="directions")a[key][i]=+el.value;
  else if(el.type==="number"){
    if(key.startsWith("position")){
      a.position[Number(key.slice(-1))]=el.valueAsNumber;
      if($("profile-nm"))$("profile-nm").textContent=profileCoordinates(a);
    }
    else if(el.value==="")delete a[key];
    else a[key]=el.valueAsNumber;
    schedulePreview();return;
  }else a[key]=["axis","component"].includes(key)?el.value:+el.value;
  renderRecipe();
}
function recipePort(button){
  const a=draft.analysis;
  if(button.dataset.analysisAction==="append"){
    const free=Object.keys(recipeProbes(a)).map(Number).find(i=>i!==a.input&&!a.outputs.includes(i));
    if(free===undefined||a.outputs.length>=8)return;
    const inlet=report.config.detectors[a.input]||report.capture?.input_probe;
    a.outputs.push(free);
    a.directions.push(report.config.detectors[free].position[0]<inlet.position[0]?-1:1);
  }else{
    const i=+button.dataset.index;
    a.outputs.splice(i,1);a.directions.splice(i,1);
  }
  renderRecipe();
}
async function prepareRerun(spec){
  const saved=cloneRecipe(report.design_config||report.config),reference=report.capture?.reference_keep||[];
  if(!await confirmPmlMigration(saved))return;
  if(dirty&&!await confirmAction(T("设置补采","Set up rerun"),
      T("将载入此任务的模型，替换未保存的修改。原始数据会保留。","Load this model and replace unsaved edits. Original results will be retained."),t("载入此模型")))return;
  if(draft)closeRecipe();
  // Reuse the same PML restoration path as the model editor.
  loadModel(saved,true);page("model");select("analysis",0);
  if(!probeKinds.includes(spec.kind)){
    await switchAnalysis(spec.kind);
    if(config.capture?.kind!==spec.kind)return;
    if(spec.kind!=="ports")config.capture.reference_keep=spec.reference_keep||[...reference];
    refreshMeasurement();
  }
  toast(T("请核对光源与采集位置，再点击「运行仿真」。补跑将生成独立记录。","Check the source and monitors, then run a new simulation. The original run is preserved."));
}
function setupRecipes(){
  $("analysis-bar").onchange=event=>selectRecipe(event.target.value);
  $("analysis-bar").onclick=async event=>{
    const action=event.target.closest("[data-recipe]")?.dataset.recipe;
    if(!action||book?.job!==shownId)return;
    if(action==="create"||action==="update"){openRecipe(action==="update");return}
    const item=selectedRecipe();
    if(action==="delete"&&!await confirmAction(T("删除分析","Delete analysis"),
        T("仅删除此项设置，保留原始采样。","Delete only these settings and retain the recording.")+" "+recipeTitle(item),T("删除","Delete")))return;
    if(item!==selectedRecipe())return;
    try{
      await changeRecipe(action,action==="duplicate"?{name:[...recipeTitle(item)].slice(0,68).join("")+T(" 副本"," copy")}:{});
    }catch(error){recipeNotice(error.message)}
  };
  $("analysis-notice").onclick=event=>{
    if(event.target.closest("button"))prepareRerun(selectedRecipe().analysis);
  };
  $("recipe-fields").oninput=event=>{
    if(event.target.type==="number")updateRecipeField(event.target);
  };
  $("recipe-fields").onchange=event=>{
    if(event.target.type!=="number")updateRecipeField(event.target);
  };
  $("recipe-fields").onclick=event=>{
    const button=event.target.closest("[data-analysis-action]");
    if(button)recipePort(button);
  };
  $("recipe-cancel").onclick=closeRecipe;
  $("recipe").oncancel=()=>{clearTimeout(previewTimer);previewTicket++;draft=null};
  $("recipe-rerun").onclick=()=>prepareRerun(draft.analysis);
  $("recipe-form").onsubmit=async event=>{
    event.preventDefault();
    if($("recipe-save").disabled||!draft||draft.job!==shownId)return;
    if(draft.revision!==book.revision||draft.id&&draft.id!==book.selected){
      recipeWarning(T("分析列表已更改，请关闭后重新编辑。","The list has changed. Close the editor and try again."));return;
    }
    const name=$("recipe-name").value.trim();
    if(!name){$("recipe-name").focus();return}
    $("recipe-save").disabled=true;
    try{
      await changeRecipe(draft.id?"update":"create",{name,analysis:draft.analysis});
      closeRecipe();
    }catch(error){
      recipeWarning(error.message);$("recipe-save").disabled=false;
    }
  };
}
