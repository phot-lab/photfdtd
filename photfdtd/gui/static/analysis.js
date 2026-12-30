"use strict";
// Recording settings belong to a model. Analysis recipes belong to a completed run.
function analysisNames(){
  return {off:T("仅记录场和探测器","Fields and probes"),
    rt:T("反射率与透射率","Reflectance / transmittance"),
    focus:T("焦点与剖面","Focus and profile"),
    ports:T("导模端口功率","Guided port power")};
}
function analysisType(c=config){
  return c.capture?.kind||c.analysis?.kind||({ring:"ports",fwg:"focus",tff:"rt",grating:"rt"})[c.optical]||"off";
}
function supportsRecording(c,kind){
  if(kind==="off")return true;
  if(localGrid(c)&&kind!=="ports")return false;
  const [x,y,z]=c.shape;
  return x>=3&&y>=3&&(z===1||z>=3&&kind==="rt");
}
function recordingNames(c){
  return Object.fromEntries(Object.entries(analysisNames()).filter(([k])=>supportsRecording(c,k)));
}
// The wavelength grid controls DFT evaluation points. It does not set the
// frequency resolution, which is limited by the recorded time aperture.
function portSpectrum(center,durationFs,band){
  const span=Math.min(50,center*.05);
  const lo=band?.[0]??center-span,hi=band?.[band.length-1]??center+span;
  const count=band?.length??201;
  if(!(lo>0&&hi>lo&&count>1))return "";
  const step=(hi-lo)/(count-1);
  const freq=(a,b)=>299792458*(1/a-1/b); // GHz, wavelengths in nm
  const min=freq(hi-step,hi),max=freq(lo,lo+step);
  const rounded=v=>Number(v.toPrecision(4));
  let html=meta(T("波段","Band"),meshNumber(lo)+"–"+meshNumber(hi)+" nm")+
    meta(T("波长采样","Wavelength grid"),count+T(" 点"," points")+" · "+rounded(step)+" nm");
  if(durationFs>0){
    const df=1e6/durationFs;
    html+=meta(T("时窗尺度 1/T","Window 1/T"),rounded(df)+" GHz");
  }
  return html+`<details class="analysis-ref"><summary>${T("光谱分辨率","Spectral resolution")}</summary>`+
    meta(T("相邻频点间隔","Frequency steps"),rounded(min)+"–"+rounded(max)+" GHz")+
    (durationFs>0&&center>0?meta(T("中心波长处 λ²/cT","λ²/cT at center"),"≈ "+rounded(center*center/(299.792458*durationFs))+" nm"):"")+
    `<p class="help">${T("等波长间隔对应不等频率间隔。增加频点只细化曲线。请延长时窗，并检查谐振峰和端口功率是否收敛。","Uniform wavelength steps are uneven in frequency. More points only refine the plotted curve. Extend the run and check that resonances and port powers converge.")}</p></details>`;
}
function ringSelector(){
  const src=config.sources[0];
  if(!src)return "";
  const choices={gaussian:T("宽带光谱","Broadband"),continuous:T("单波长","Single λ")};
  return `<div class="segments ring-wave" role="group" aria-label="${T("微环测量","Ring measurement")}">`+
    Object.entries(choices).map(([v,label])=>`<button type="button" data-analysis-action="ring-wave" data-value="${v}" aria-pressed="${v===src.waveform}" class="${v===src.waveform?"active":""}">${label}</button>`).join("")+"</div>";
}
function ringPlan(){
  const src=config.sources[0];
  if(!src)return "";
  if(src.waveform==="continuous")return meta(T("连续波","CW"),src.wavelength_nm+" nm")+
    `<p class="help">${T("仅测这一波长的端口功率。宽带测谱需要用高斯脉冲重新运行。","Measures port powers only at this wavelength. For a spectrum, run again with a Gaussian pulse.")}</p>`;
  const duration=meshReport?.actual_duration_fs;
  return `<p class="help">${T("高斯脉冲采集完整时窗，计算四端口光谱。","A Gaussian pulse records the full run for four-port spectra.")}</p>`+
    portSpectrum(src.wavelength_nm,duration);
}
let recordingInfo=null;
function recordingBudget(){
  const info=recordingInfo,rec=info?.recording;
  if(!rec||rec.kind!=="ports"||!Number.isFinite(rec.stored_mib))return "";
  const rows=[[T("端口数","Port count"),rec.window_count],[T("记录步数","Recorded steps"),rec.sample_count],
    [T("标量数","Scalar samples"),rec.samples]];
  const bytes=[[T("端口数据","Port data"),rec.stored_mib],[T("端口工作内存","Port workspace"),rec.working_mib],[T("预计总内存","Estimated RAM"),info.estimated_mib],
    [T("结果文件","Result files"),info.output_mib],[T("临时磁盘峰值","Peak scratch"),info.temporary_mib??rec.temporary_mib]];
  return `<details class="analysis-ref"><summary>${T("采集资源","Recording budget")} · ${Number(rec.stored_mib.toFixed(2))} MiB</summary>`+
    rows.filter(([,v])=>Number.isFinite(v)).map(([label,value])=>meta(label,value.toLocaleString("en-US"))).join("")+
    bytes.filter(([,v])=>Number.isFinite(v)).map(([label,value])=>meta(label,Number(value.toFixed(2))+" MiB")).join("")+
    `<p class="help">${rec.streamed?T("分块记录到磁盘。","Streamed to disk. "):""}${T("端口数据计入结果文件。请为结果和临时文件同时预留空间。","Port data is included in results. Reserve disk space for results and scratch files together.")}</p></details>`;
}
function recordingDetails(){
  return `<div id="recording-details">${config.optical==="ring"?ringPlan():""}${recordingBudget()}</div>`;
}
function refreshRecording(data){
  recordingInfo=data;
  const panel=$("recording-details");
  if(panel)panel.innerHTML=(config.optical==="ring"?ringPlan():"")+recordingBudget();
}
function focusPlane(c,i){
  return i>=0&&(c.optical==="fwg"&&i===0||c.analysis?.kind==="focus"&&i===c.analysis.plane);
}
function analysisRole(c,i){
  const a=c.analysis;
  if(!a)return "";
  if(a.kind==="rt")return i===a.reflection?"R":i===a.transmission?"T":"";
  if(a.kind==="focus")return i===a.plane?T("观测面","Profile"):"";
  if(i===a.input)return T("输入 +X","In +X");
  const k=a.outputs.indexOf(i);
  return k<0?"":T("输出 ","Out ")+(k+1)+(a.directions[k]===1?" +X":" −X");
}
function measurementOption(key,value,items,index=""){
  return `<select data-analysis="${key}" data-index="${index}">`+
    Object.entries(items).map(([v,label])=>
      `<option value="${esc(v)}" ${v===String(value)?"selected":""}>${esc(label)}</option>`).join("")+"</select>";
}
function measurementNumber(key,value,unit,min,max,step="any"){
  return `<span class="suffix"><input data-analysis="${key}" type="number" min="${min}" max="${max}" step="${step}" value="${esc(format(value))}"><span>${unit}</span></span>`;
}
function analysisButton(action,label,index=""){
  return `<button data-analysis-action="${action}" data-index="${index}" class="tint" type="button">${label}</button>`;
}
function measurementReference(){
  const a=config.capture;
  if(a.kind==="ports")return `<p class="help">${T("以输入线的前向基模功率归一化。只统计指定端口的基模。","Normalized to forward fundamental-mode power at the input line. Only the selected fundamental modes are counted.")}</p>`;
  const selected=a.reference_keep||[];
  let html=`<details class="analysis-ref"><summary>${T("参考模型","Reference")} · ${selected.length?T("保留 ","Keep ")+selected.length:T("空背景","Blank")}</summary>
    <p class="help">${T("勾选参考计算中保留的器件，例如基底。不选时仅保留背景介质。","Check objects to retain in the reference run, such as a substrate. Leaving all unchecked uses the background only.")}</p>`;
  html+=config.objects.map((o,i)=>`<label><input type="checkbox" data-analysis="reference" data-index="${i}" ${selected.includes(i)?"checked":""}>${esc(exampleName(o.name))}</label>`).join("");
  return html+"</details>";
}
function measurementForm(){
  const a=config.capture,legacy=config.optical||config.analysis;
  const names=recordingNames(config),kind=analysisType(),volume=modelDimension(config)===3;
  const ring=config.optical==="ring";
  if(legacy)names.legacy=ring?T("微环四端口","Ring · 4 ports"):T("原项目 · ","Original · ")+analysisNames()[kind];
  let html=row(T("额外采集","Extra data"),measurementOption("kind",legacy?"legacy":kind,names));
  if(ring){
    const src=config.sources[0];
    if(src)html+=ringSelector()+row("波长 λ",measurementNumber("wavelength",src.wavelength_nm,"nm",2*config.spacing_nm,1e9))+
      recordingDetails()+analysisButton("source",T("编辑光源","Edit source"));
    return html+`<p class="help">${T("按前向入射基模功率归一化。更换采集类型会移除四端口预设。","Normalized to the incident fundamental mode. Changing recording type removes the four-port preset.")}</p>`+
      `<p id="analysis-state" class="help" role="status">${esc(invalid||t("就绪"))}</p>`;
  }
  html+=`<p class="help">${T("默认保存末帧场和探测器时序。运行后在「结果」添加任意多项分析，共用本次采样。","Final fields and probe histories are saved by default. Add multiple analyses in Results from the same recording.")}</p>`;
  if(legacy)html+=`<p class="help">${T("保留原项目预设。切换采集方式会移除原分析预设。","Original preset retained. Changing the recording mode will remove that preset.")}</p>`;
  if(volume)html+=`<p class="help">${T("三维 R/T 仅限无损、横向均匀的层状结构。导模端口功率和焦点归一化仅支持二维 XY。","3D R/T requires lossless, transversely uniform layers. Guided power and normalized focus require a 2D XY model.")}</p>`;
  if(!a)return html+(volume?"":`<p class="help">${T("额外采集支持无损 XY 平面，需在运行前选择。","Optional recordings require a lossless XY model. Select before running.")}</p>`);
  const description={
    rt:T("器件须沿 Y 均匀。全宽均匀 Ey 线源沿 X 法向入射，Y 周期。反射面置于源和样品之间，透射面置于样品之后。","Keep layers uniform along Y. Use a full-width uniform Ey line, X incidence and periodic Y. Put R between the source and sample, and T beyond the sample."),
    focus:T("超高斯 Ey 线源沿 X 入射。设置光轴、出射面和观测面，比较轴上强度与横向剖面。","Use a super-Gaussian Ey line incident along X. Specify the optical axis, exit and observation planes for axial and transverse profiles."),
    ports:T("使用 +X 单向 Ey 基模。监测线沿 Y 跨越直波导和两侧包层。自动在光源后的直段采集输入。也可新增参考线。","Use a +X Ey mode. Span each straight guide and its cladding with a Y line. The launch lead is sampled automatically when available. An input line can also be added.")
  };
  if(volume)description.rt=T("所有膜层须覆盖 YZ 截面。使用均匀 Ey 面源沿 +X 入射，按光源、反射面、样品、透射面排序。","Span YZ with every layer. Use a uniform Ey plane along +X. Order the source, reflection probe, sample and transmission probe along X.");
  const conditions=volume?periodicLabel(config)+" · ":T("无损 XY 模型，保留 PML，使用单个 Ey 线源。","Use one Ey line and a lossless XY model with PML.");
  html+=`<p class="help">${conditions} ${description[kind]}</p><div class="analysis-links">`+
    analysisButton("source",config.sources.length?T("编辑光源","Edit source"):T("添加光源","Add source"))+
    analysisButton("new-probe",T("添加探测器","Add probe"))+"</div>";
  if(kind==="rt"){
    if(config.sources[0]&&!isFullWidthSource(config.sources[0]))
      html+=analysisButton("plane",volume?T("设为全截面 Ey 面源","Use full-aperture Ey plane"):T("设为全宽 Ey 线源","Use full-width Ey line"));
    const slabs=config.objects.filter(o=>o.type==="box"&&[1,2].some(i=>o.size[i]!==config.shape[i]));
    if(slabs.length)html+=analysisButton("layers",volume?T("将长方体延展至 YZ 全截面","Span YZ with boxes"):T("将长方体延展到 Y 全宽","Span Y with boxes"));
  }else if(kind==="focus"){
    if(config.sources[0]&&(config.sources[0].type!=="line"||config.sources[0].profile!=="gaussian"||config.sources[0].polarization!=="y"))
      html+=analysisButton("beam",T("设为超高斯 Ey 线源","Use super-Gaussian Ey line"));
    html+=`<p class="help">${T("采集整个 XY 平面的单频复场。观测面和光轴可在结果页选择。","Records the monochromatic XY field. Choose an observation plane and optical axis in Results.")}</p>`;
  }else html+=analysisButton("input",T("新增入射参考线","Create input line"));
  if(kind!=="focus"){
    html+=`<div class="row-label">${T("监测位置","Sampling positions")}</div>`;
    html+=config.detectors.map((d,i)=>{
      const valid=d.position[0]>config.pml&&(kind==="ports"?
        d.type==="line"&&d.size[1]>=3&&d.position[0]<config.shape[0]-config.pml-1:
        d.type!=="current"&&(d.size?.[0]??1)===1);
      return `<div class="probe-link"><span>${esc(d.name)} · X = ${format((d.position[0]+(nm ? .5:0))*scale())}${nm?" nm":""} ${valid?"":T("仅时域","Trace only")}</span>${analysisButton("probe",T("编辑位置","Edit position"),i)}</div>`;
    }).join("");
  }
  const src=config.sources[0];
  if(src&&src.type!=="soft"){
    html+=row(T("时间波形","Time waveform"),measurementOption("waveform",src.waveform,{continuous:t("连续波"),gaussian:t("高斯脉冲")}));
    html+=row("波长 λ",measurementNumber("wavelength",src.wavelength_nm,"nm",2*config.spacing_nm,1e9));
    if(kind!=="focus")html+=`<p class="help">${T("连续波仅采中心波长。宽带分析请选择高斯脉冲，波段和采样点数在结果页设置。","CW records one wavelength. Use a Gaussian pulse for broadband analysis, then choose a band and samples in Results.")}</p>`;
  }
  return html+measurementReference()+(kind==="ports"?recordingDetails():"")+
    `<p id="analysis-state" class="help" role="status">${esc(invalid||t("就绪"))}</p>`;
}

function refreshMeasurement(){
  const expanded=$("fields").querySelector(".analysis-ref")?.open;
  modified();renderFields();
  const ref=$("fields").querySelector(".analysis-ref");
  if(expanded&&ref)ref.open=true;
}
function measurementState(){
  const node=$("analysis-state");
  if(node){
    node.textContent=invalid||T("采集配置有效","Valid recording settings");
    node.classList.toggle("bad",!!invalid);
  }
}
async function switchAnalysis(kind){
  if(kind==="legacy")return;
  if(!supportsRecording(config,kind)){
    toast(T("该采集方式与当前网格维度不兼容。","This recording is unavailable in the current grid."),true,true);
    renderFields();return;
  }
  const version=revision;
  try{
    const next=kind==="off"?null:{kind};
    if(version!==revision)return;
    if(periodicY()&&kind!=="rt"){
      const proposed={...config,analysis:undefined,capture:next,optical:undefined};
      if(gridIssue(proposed)){
        const pad=config.pml,axes=config.shape[2]>1?[1,2]:[1],label=axes.length>1?"YZ":"Y";
        const shape=config.shape.map((n,i)=>axes.includes(i)?n+2*pad:n);
        if(exceedsGridBudget(shape))
          throw Error(T("请减小网格或 PML 厚度，为横向边界留出空间。","Reduce the grid or PML thickness to leave space for transverse boundaries."));
        if(!await confirmAction(T(`恢复 ${label} 向 PML`,`Restore ${label} PML`),
          T(`${label} 向边界各补 ${pad} 格，网格增至 ${shape.join(" × ")}。整体平移器件和采样位置，保留相对距离。`,
            `Add ${pad} cells at each ${label} boundary, expanding the grid to ${shape.join(" × ")}. Shift devices and samples together.`),
          T("补齐边界","Add padding"))||version!==revision){
          renderFields();return;
        }
        config.shape=shape;
        for(const i of axes){
          for(const o of config.objects)o.start[i]+=pad;
          for(const d of [...config.sources,...config.detectors])d.position[i]+=pad;
        }
      }
    }
    delete config.optical;
    delete config.analysis;
    if(next)config.capture=next;else delete config.capture;
    refreshMeasurement();
  }catch(e){renderFields();toast(e.message,true)}
}
function changeMeasurement(el){
  const field=el.dataset.analysis,index=+el.dataset.index;
  if(field==="kind")return switchAnalysis(el.value);
  const a=config.capture,s=config.sources[0];
  const value=el.type==="number"?el.valueAsNumber:+el.value;
  if(el.type==="number"&&(!Number.isFinite(value)||el.validity?.valid===false)){
    renderFields();toast(T("请检查数值范围和采样间距。","Check the numeric range and sampling interval."),true,true);return;
  }
  if(field==="reference"){
    const selected=new Set(a.reference_keep||[]);
    if(el.checked)selected.add(index);else selected.delete(index);
    a.reference_keep=[...selected].sort((x,y)=>x-y);
  }else if(field==="waveform"){
    s.waveform=el.value;
  }else if(field==="wavelength"){
    s.wavelength_nm=value;
  }
  refreshMeasurement();
}
function removeMeasurementIndex(group,index){
  const a=config.capture||config.analysis;
  if(!a)return true;
  if(group==="objects"&&a.reference_keep){
    a.reference_keep=a.reference_keep.filter(k=>k!==index).map(k=>k>index?k-1:k);
  }
  if(group!=="detectors"||config.capture)return true;
  if(analysisRole(config,index)){
    toast(T("请先切换采集方式，解除原项目对监测面的绑定。","Change recording mode to remove the original monitor assignment first."),true,true);
    return false;
  }
  for(const field of ["plane","reflection","transmission","input"]){
    if(a[field]>index)a[field]--;
  }
  if(a.outputs)a.outputs=a.outputs.map(k=>k>index?k-1:k);
  return true;
}
function isFullWidthSource(src){
  return src.type===(config.shape[2]>1?"plane":"line")&&(src.profile||"plane")==="plane"&&src.polarization==="y"&&
    src.size[0]===1&&[1,2].every(i=>src.position[i]===0&&src.size[i]===config.shape[i]);
}
function setLineProfile(o,kind){
  const start=kind==="rt"?0:config.pml;
  const volume=kind==="rt"&&config.shape[2]>1;
  o.type=volume?"plane":"line";o.profile=kind==="rt"?"plane":"gaussian";
  o.position=[o.position[0],start,0];o.size=[1,config.shape[1]-2*start,volume?config.shape[2]:1];
  o.polarization="y";delete o.direction;delete o.samples;
}
async function measurementAction(button){
  const a=config.capture,action=button.dataset.analysisAction,index=+button.dataset.index;
  const volume=modelDimension(config)===3;
  if(action==="ring-wave"&&config.optical==="ring"){
    const waveform=button.dataset.value,source=config.sources[0];
    if(!source||source.waveform===waveform||!["continuous","gaussian"].includes(waveform))return;
    source.waveform=waveform;
    refreshMeasurement();
    return;
  }
  if(action==="probe"){select("detectors",index);return}
  if(action==="source"&&config.sources.length){select("sources",0);return}
  try{
    if(action==="plane"||action==="beam"){
      const src=config.sources[0];
      if(!await confirmAction(T("更新激励截面","Update launch section"),
        volume?T("将第一个光源改为覆盖 YZ 的均匀 Ey 面源。","Replace the first source with a uniform Ey plane spanning YZ."):
          T("将第一个光源改为 Ey 线源，沿 Y 展开并替换原空间分布。","Replace the first source profile with an Ey line spanning Y."),T("应用","Apply")))return;
      setLineProfile(src,a.kind);
    }else if(action==="layers"){
      if(!await confirmAction(T("调整层宽","Resize layers"),
        T("将所有长方体延展至整个横截面，保留 X 向位置和厚度。","Extend boxes across the full section, retaining X positions and thicknesses."),T("应用","Apply")))return;
      for(const obj of config.objects)if(obj.type==="box")for(const i of [1,2]){obj.start[i]=0;obj.size[i]=config.shape[i]}
    }else if(action==="input"){
      const version=revision;
      const {detector}=await api("/api/analysis/input",config);
      if(version!==revision)return;
      if(!detector)throw Error(T("请先设置沿 +X 入射的 Ey 基模，并在首个器件前预留直段。","Set an Ey mode along +X and leave a straight section before the device."));
      detector.name=unusedName(T("输入","Input "));
      config.detectors.push(detector);
    }else if(action==="source"||action==="new-probe"){
      const src=action==="source",list=src?"sources":"detectors";
      const obj=newSensor(list,src&&volume?"plane":src||a.kind==="ports"?"line":"point");
      const [nx,ny]=config.shape;
      const pad=config.pml;
      if(src&&a.kind!=="ports"){
        obj.position[0]=pad+2;setLineProfile(obj,a.kind);
      }
      if(!src&&a.kind==="rt"){
        const first=Math.min(nx,...config.objects.map(o=>o.start[0]));
        const x=config.sources[0]?.position[0]??pad+2;
        const left=!config.detectors.length;
        obj.name=unusedName(left?"R":"T");
        obj.position=[left?Math.min(Math.floor((x+first)/2),x+24):nx-pad-5,Math.floor(ny/2),Math.floor(config.shape[2]/2)];
      }
      if(!src&&a.kind==="focus"){
        obj.position=[nx-pad-3,Math.floor(ny/2),0];
      }
      const issue=sensorIssue(obj);
      if(issue)throw Error(issue);
      config[list].push(obj);
    }
    refreshMeasurement();
  }catch(e){toast(e.message,true)}
}
function setupBlank(){
  const dialog=$("blank");
  const dims=()=>["x","y","z"].map(k=>+$("blank-"+k).value);
  const summary=()=>{
    const shape=dims(),dx=+$("blank-dx").value;
    const over=exceedsGridBudget(shape);
    $("blank-summary").textContent=over?T("网格数超过 3200 万。","Grid exceeds 32 million cells."):
      cells(shape)+T(" 格 · "," cells · ")+physicalDimensions(shape.filter(n=>n>1),dx);
  };
  $("new-project").onclick=()=>{
    $("blank-name").value=T("未命名项目","Untitled");
    summary();dialog.showModal();
  };
  $("blank-rank").onchange=()=>{
    const planar=$("blank-rank").value==="2";
    $("blank-z").disabled=planar;
    $("blank-z").value=planar?1:40;
    $("blank-x").value=planar?256:128;
    $("blank-y").value=planar?128:72;
    summary();
  };
  $("blank-cancel").onclick=()=>dialog.close();
  $("blank-form").oninput=summary;
  $("blank-form").onsubmit=async e=>{
    e.preventDefault();
    const shape=dims(),planar=shape[2]===1;
    if(exceedsGridBudget(shape)){summary();return}
    const model={name:$("blank-name").value.trim()||T("未命名项目","Untitled"),shape,
      spacing_nm:+$("blank-dx").value,background_n:1,
      pml:Math.min(10,Math.floor(Math.min(...shape.filter(n=>n>1))/6)),
      schema_version:2,steps:planar?2400:900,backend:"numpy",
      objects:[],sources:[],detectors:[]};
    if(dirty&&!await confirmAction(T("新建空白项目","New blank project"),
      T("当前未保存的修改将被替换。","Unsaved edits will be replaced."),T("创建","Create")))return;
    dialog.close();loadModel(model,true);page("model");
    toast(T("通过「添加」创建器件和光源，在「采集设置」中配置采样。","Add a device and source, then select Recording to configure sampling."));
  };
}
