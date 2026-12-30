"use strict";
let devices=[],qualified=new Set(),controlKinds=new Set(),materials=[],category="objects",examplesMode=false,demoKind="";
let exampleDimensions={},soiKinds=new Set();
const sourceLabels={point:"点光源",line:"线光源",plane:"面光源",soft:"软源"};
const detectorLabels={point:"点探测器",line:"线探测器",block:"块探测器",current:"电流探测器"};
const categories={
  "波导与弯曲":["waveguide","soi_strip","soi_rib","sbend","taper","ysplitter","arc"],
  "耦合与干涉":["directional_coupler","ring","mmi","mzi"],
  "周期结构与薄膜":["tff","grating","fwg","phc_waveguide","hexagonal_pc"],
  "光纤与锥体":["fiber","ellipsoid","cone","lantern_3mode","lantern_6mode","hc_arf"],
  "阵列波导光栅":["awg_input","awg_output"],
  "基础几何":["box","circle"]
};
function spec(type){return devices.find(d=>d.type===type)}
function deviceName(d){return T(d.label,d.label_en)}
function symbol(list,type){
  if(list==="sources")return "source";
  if(list==="detectors")return "target";
  if(["arc","ring","circle","fiber","ellipsoid","hc_arf"].includes(type))return "ring";
  if(["sbend","taper","ysplitter","directional_coupler","mmi","mzi"].includes(type))return "bend";
  if(["grating","tff","fwg","phc_waveguide","hexagonal_pc","gds"].includes(type))return "layers";
  return type==="box"?"cube":"guide";
}
function optionsFor(key){
  if(key==="objects")return Object.fromEntries(devices.map(d=>[d.type,deviceName(d)]));
  const names=key==="sources"?sourceLabels:detectorLabels;
  return Object.fromEntries(Object.entries(names).map(([k,v])=>[k,t(v)]));
}
function controlName(k){
  return k==="phc_w1"?T("W1 · 线缺陷波导","W1 · Line defect"):
    k==="phc_w0"?T("W0 · 完整晶格","W0 · Filled lattice"):spec(k)?deviceName(spec(k)):k;
}
function exampleLabel(type){
  if(type==="soi_strip")return T("SOI 条形波导","SOI strip");
  if(type==="soi_rib")return T("SOI 脊形波导","SOI rib");
  if(type==="tff")return T("薄膜反射谱","Film reflectance");
  if(type==="grating")return T("布拉格反射谱","Bragg reflectance");
  if(type==="fwg")return T("菲涅耳聚焦","Fresnel focusing");
  if(type==="ring")return T("跑道环谐振器","Racetrack resonator");
  return deviceName(spec(type));
}
function exampleChoices(){
  const label=type=>exampleLabel(type)+(exampleDimensions[type]?.length===1?" · "+exampleDimensions[type][0]+"D":"");
  const entries=devices.filter(d=>qualified.has(d.type)).map(d=>[d.type,label(d.type)]);
  for(const id of soiKinds)entries.push([id,label(id)]);
  for(const id of [...controlKinds].sort().reverse())entries.push(["control:"+id,controlName(id)]);
  return Object.fromEntries(entries);
}
function modelDimension(c){return c.shape.filter(n=>n>1).length}
function modelLabel(c){
  if(modelDimension(c)===3)return periodicY(c)?T("三维 · YZ 周期","3D · YZ periodic"):T("三维全矢量","3D full vector");
  if(periodicY(c))return T("二维 · Y 周期","2D · Y periodic");
  if(c.name?.includes("2D EIM"))return T("二维有效折射率模型","2D effective-index model");
  return modelDimension(c)+"D · "+"XYZ".split("").filter((_,i)=>c.shape[i]>1).join("");
}
function modelUse(c){
  if(soiKinds.has(demoKind)&&c===config){
    const slab=demoKind==="soi_rib"?(c.spacing_nm===10?
      T("90 nm 平板由 9 层硅表示。","Nine silicon cells resolve the 90 nm slab."):
      T("平板两翼采用 80 nm 硅和 20 nm 半填充等效层。修改求解步长会保留等效层。选上方 10 nm 可重建 90 nm 硅平板。",
        "Slab wings use 80 nm of Si and a 20 nm half-filled layer. Changing cell size retains this layer. Select 10 nm above to rebuild the 90 nm Si slab.")):"";
    return T("硅芯 500 × 220 nm，上覆空气，下方 2 µm 埋氧层含底部 PML，未建模硅衬底。双向面源，D1 记录场均值。",
      "500 × 220 nm Si core, air cladding, 2 µm buried oxide including lower PML. No handle wafer. Bidirectional launch. D1 records the mean field.")+" "+slab;
  }
  if(periodicY(c))return T("全截面法向入射，测量反射率和透射率。","Full-aperture normal incidence for reflectance and transmittance.");
  if(modelDimension(c)===3){
    const type=c.objects[0]?.type;
    if(type==="ring")return T("观察三维瞬态耦合。探测器振幅谱不代表归一化端口功率。","Inspect transient coupling. Probe amplitudes do not measure normalized port power.");
    if(type==="fwg")return T("观察有限孔径的线聚焦与衍射。可在结果页查看场截面和剖面。","Inspect finite-aperture line focusing and diffraction in field slices and profiles.");
    if(type==="box")return T("观察有限介质片的透射和边缘衍射。","Inspect transmission and edge diffraction from a finite slab.");
    return T("观察横向模场和垂直方向的场分布。探测器仅输出场量，不输出导模功率。","Inspect transverse modes and the vertical field. Probes record fields, not guided power.");
  }
  if(c.optical==="ring")return T("计算归一化的四端口功率。","Measure normalized four-port power.");
  if(c.optical==="fwg")return T("比较轴上强度、聚焦位置和横向剖面。","Compare on-axis intensity, focal position and transverse profiles.");
  if(analysisType(c)==="ports")return T("比较平面内的导波与归一化基模功率。","Compare in-plane propagation and normalized fundamental-mode power.");
  return T("观察平面内场分布和探测器时序。","Inspect in-plane fields and probe traces.");
}
function exampleEntry(kind,control=false){
  const name=control?controlName(kind):exampleLabel(kind);
  const attr=`data-${control?"control":"example"}="${esc(kind)}"`;
  const symbolName=control?"layers":symbol("objects",kind);
  if(soiKinds.has(kind)){
    const title=esc(name)+" · 3D";
    return `<div class="example-entry" ${attr}><span>${icon(symbolName)}${title}</span>`+
      [20,10].map(dx=>`<button data-spacing="${dx}" aria-label="${title} · ${t("网格步长")} ${dx} nm">${dx} nm</button>`).join("")+"</div>";
  }
  const dims=exampleDimensions[kind];
  if(!dims?.length)return `<button ${attr}>${icon(symbolName)}${esc(name)}</button>`;
  return `<div class="example-entry" ${attr}><span>${icon(symbolName)}${esc(name)}</span>`+
    dims.map(n=>`<button data-dimension="${n}" aria-label="${esc(name)} ${n}D">${n}D</button>`).join("")+"</div>";
}
function pairedExample(){
  if(!demoKind||dirty)return "";
  const kind=demoKind.replace(/^control:/,""),dims=exampleDimensions[kind];
  if(!dims?.length)return "";
  const d=modelDimension(config),size=physicalDimensions(config.shape.filter(n=>n>1),config.spacing_nm);
  const options=dims.map(n=>`<button type="button" data-pair="${n}" aria-pressed="${n===d}" title="${T("独立示例","Independent example")} · ${n}D" ${n===d?"disabled":""}>${n}D</button>`).join("");
  const launch=config.sources[0],field=launch?[directionLabel(launch,config.shape,config.pml),"E"+launch.polarization,sourceSummary(launch)].filter(Boolean).join(" · "):"";
  const presets=soiKinds.has(kind)?[20,10].map(dx=>{
    const active=dx===config.spacing_nm;
    const title=T("按标称尺寸重建示例","Rebuild from nominal dimensions")+" · Δ "+dx+" nm";
    return `<button type="button" data-soi-grid="${dx}" aria-pressed="${active}" title="${title}" ${active?"disabled":""}>${dx} nm</button>`;
  }).join(""):"";
  return `<div class="pair-controls"><b>${modelLabel(config)}</b>${presets||(dims.length>1?options:"")}</div>`+
    meta(T("仿真区域","Domain"),size)+(field?meta(T("激励","Launch"),field):"")+
    `<p class="help">${modelUse(config)}</p>`;
}
function renderCatalog(){
  const query=$("catalog-search").value.trim().toLowerCase();
  $("catalog-tabs").innerHTML=Object.entries(groups).map(([list,label])=>
    `<button data-category="${list}" class="${category===list?"active":""}">${t(label)} <small>${Object.keys(optionsFor(list)).length}</small></button>`).join("");
  let html="";
  for(const [list,title] of Object.entries(groups)){
    if(examplesMode?list!=="objects":!query&&list!==category)continue;
    const choices=optionsFor(list);
    const sections=list==="objects"?categories:{[title]:Object.keys(choices)};
    for(const [heading,types] of Object.entries(sections)){
      const matches=types.filter(type=>{
        // SOI projects are complete stacks, not insertable geometry primitives.
        const soi=examplesMode&&soiKinds.has(type);
        if(!soi&&(!choices[type]||examplesMode&&!qualified.has(type)))return false;
        const d=list==="objects"?spec(type):null;
        const words=[type,choices[type],d?.label,d?.label_en,heading,t(heading)];
        if(examplesMode)words.push(exampleLabel(type),...(exampleDimensions[type]||[]).map(n=>n+"D"));
        if(soi)words.push("SOI 3D silicon on insulator 绝缘体上硅 硅波导 500 × 220 nm 10 nm 20 nm",
          type==="soi_rib"?"SOI rib waveguide SOI 脊形波导 90 nm":"SOI strip waveguide SOI 条形波导");
        return !query||words.join(" ").toLowerCase().includes(query);
      });
      if(!matches.length)continue;
      html+=`<section><h3>${t(heading)}</h3><div class="library${examplesMode?" paired":""}">`+matches.map(type=>
        examplesMode?exampleEntry(type):`<button data-new="${type}" data-family="${list}">${icon(symbol(list,type))}${esc(choices[type])}</button>`
      ).join("")+"</div>";
      if(examplesMode&&matches.some(k=>soiKinds.has(k))){
        const rib=matches.includes("soi_rib")?T("脊形波导的 90 nm 平板在 20 nm 网格使用等效层，10 nm 网格按实际厚度建模。",
          "The 90 nm rib slab uses an effective layer at 20 nm and its full thickness at 10 nm."):"";
        html+=`<p class="help">${T("SOI 硅芯尺寸为 500 × 220 nm，按钮标注网格步长。","SOI cores measure 500 × 220 nm. Buttons select cell size.")} ${rib}</p>`;
      }
      html+="</section>";
    }
  }
  if(examplesMode){
    const heading=T("光子晶体 · 导引对照","Photonic crystal · Controls");
    const matches=[...controlKinds].sort().reverse().filter(k=>
      !query||[k,controlName(k),heading,"PhC 光子晶体",...(exampleDimensions[k]||[]).map(n=>n+"D")].join(" ").toLowerCase().includes(query));
    if(matches.length){
      html+=`<section><h3>${heading}</h3><div class="library paired">`+matches.map(k=>exampleEntry(k,true)).join("")+
        `</div><p class="help">${T("W1 移除中心排形成导引通道。W0 保留完整晶格，用于比较阻挡与散射。","W1 guides light along a missing row. W0 retains that row for a comparison of blocking and scattering.")}</p></section>`;
    }
  }
  $("add-menu").innerHTML=html||`<p class="empty">${T("未找到匹配项","No matches")}</p>`;
}
function configureObject(o,type){
  o.type=type;
  const d=spec(type);
  if(type==="box"||type==="waveguide"){delete o.axis;delete o.params}
  else{
    o.axis=o.axis||"x";
    o.params=Object.fromEntries(Object.entries(d.params).map(([key,s])=>[key,s.default]));
  }
  if(d.secondary)o.n2??=1.46;else delete o.n2;
}
function spaceAvailable(size,at){
  return config.objects.every(b=>at.some((v,j)=>
    v+size[j]<=b.start[j]||v>=b.start[j]+b.size[j]));
}
function newObject(type){
  const shape=config.shape;
  const axis=shape.indexOf(Math.max(...shape)),cross=shape.map((n,i)=>i===axis?Infinity:n);
  const transverse=cross.indexOf(Math.max(...cross.filter(Number.isFinite)));
  const fiber=categories["光纤与锥体"].includes(type)||type==="circle"||type==="hexagonal_pc";
  const size=shape.map((n,i)=>{
    if(type==="box")return Math.max(1,Math.floor(n/4));
    if(type==="waveguide")return i===axis?n:Math.max(1,Math.floor(n/7));
    if(i===axis)return Math.max(1,Math.round(n*.68));
    if(fiber)return Math.max(1,Math.round(Math.min(...cross)*.75));
    return Math.max(1,Math.round(n*(i===transverse ? .7 : .16)));
  });
  if(type==="hc_arf"){
    const width=Math.min(...cross);
    if(width<48)throw Error(T("空芯光纤需要三维网格，横向各至少 48 格。","A hollow-core fiber needs a 3D grid with at least 48 cells along each transverse axis."));
    for(let i=0;i<3;i++)if(i!==axis)size[i]=Math.max(48,size[i]);
  }
  if(analysisType()==="rt"&&type==="box"){size[1]=shape[1];size[2]=shape[2]}
  const start=shape.map((n,i)=>Math.floor((n-size[i])/2));
  const o={name:unusedName(deviceName(spec(type))+T(""," ")),start,size,n:2.0,axis:"xyz"[axis]};
  configureObject(o,type);
  // Keep newly inserted parts separate. Users can still position overlapping
  // parts explicitly by editing their origins, with normal material priority.
  if(!spaceAvailable(size,start)){
    const candidates=[];
    for(const b of config.objects)for(let i=0;i<3;i++){
      for(const v of [b.start[i]-size[i],b.start[i]+b.size[i]]){
        if(v<0||v+size[i]>shape[i])continue;
        const at=[...start];at[i]=v;
        if(spaceAvailable(size,at))candidates.push(at);
      }
    }
    if(!candidates.length)return o;
    const distance=at=>at.reduce((sum,x,j)=>sum+Math.abs(x-start[j]),0);
    o.start=candidates.sort((a,b)=>distance(a)-distance(b))[0];
  }
  return o;
}
function unusedName(base){
  const names=new Set(Object.keys(groups).flatMap(g=>config[g].map(q=>q.name)));
  let j=1;while(names.has(base+j))j++;return base+j;
}
function sourceComponents(s){
  if(s.type==="plane"&&s.profile==="mode"){
    return ["x","y","z"].filter((_,i)=>s.size[i]>1);
  }
  return [s.polarization];
}
function intersectsHollowCore(item){
  return (item.type==="plane"||item.type==="line")&&config.objects.some(o=>o.type==="hc_arf"&&
    o.start.every((p,i)=>item.position[i]<p+o.size[i]&&item.position[i]+item.size[i]>p));
}
function placeEmitter(item,along){
  const components=sourceComponents(item);
  const others=config.sources.filter(b=>sourceComponents(b).some(c=>components.includes(c)));
  const size=item.size||[1,1,1],limits=sensorBounds(item);
  const free=()=>!(item.profile==="mode"&&intersectsHollowCore(item))&&others.every(b=>item.position.some((p,i)=>
    p+size[i]<=b.position[i]||p>=b.position[i]+(b.size?.[i]||1)));
  if(free())return item;
  // Move parallel excitations along the propagation axis first. A vector
  // port occupies both tangential components, irrespective of its main E.
  for(const i of [along,...[0,1,2].filter(j=>j!==along)]){
    if(item.profile==="mode"&&i!==along)continue;
    const original=item.position[i],[lo,hi]=limits[i];
    // A blocked interval becomes free at a source edge. Try those edges in
    // nearest-first order without allocating one candidate per grid cell.
    const candidates=item.profile==="mode"?[-3,3,-2,2,-1,1].map(d=>original+d):
      others.flatMap(b=>[b.position[i]-size[i],b.position[i]+(b.size?.[i]??1)])
        .sort((a,b)=>Math.abs(a-original)-Math.abs(b-original)||a-b);
    for(const start of candidates){
      if(start<lo||start+size[i]>hi)continue;
      item.position[i]=start;
      if(free())return item;
    }
    item.position[i]=original;
  }
  throw Error(T("可用截面与现有激励重叠，请先调整光源位置。","The available section overlaps an excitation. Move the existing source first."));
}
function configureLaunch(item,along){
  const axes=[0,1,2],active=axes.filter(i=>config.shape[i]>1);
  const plane=item.type==="plane"&&active.length===3&&mode3d;
  const line=item.type==="line"&&active.length===2;
  if((!plane&&!line)||config.background_k)return;
  // Prefer the verified port section supplied with the project. Only copy
  // its footprint. Adding a source must never alter the existing excitation.
  const existing=config.sources.find(s=>s.type===item.type&&s.profile==="mode"&&
    sourceGeometry(s).propagation===along);
  if(existing){
    item.position=[...existing.position];item.size=[...existing.size];
  }else{
    const transverse=active.filter(i=>i!==along);
    const volumes=["fiber","circle","ellipsoid","lantern_3mode","lantern_6mode"];
    const guide=config.objects.find(o=>{
      const volume=plane&&o.axis==="xyz"[along]&&
        (volumes.includes(o.type)||o.type==="cone"&&o.params?.lead_cells>=config.pml+4);
      return (o.type==="waveguide"||volume)&&!o.k&&o.n>config.background_n&&
        o.size[along]>=3&&transverse.every(i=>o.start[i]>config.pml&&o.start[i]+o.size[i]<config.shape[i]-config.pml);
    });
    if(!guide)return;
    const candidate={...item,position:[...item.position],size:[...item.size]};
    const spans=transverse.map(i=>Math.min(config.shape[i]-2*config.pml,Math.max(3*guide.size[i],guide.size[i]+12)));
    if(plane&&spans[0]*spans[1]>mode3d.max_cells){
      const [minU,minV]=transverse.map(i=>guide.size[i]+2);
      if(minU*minV>mode3d.max_cells)return;
      // Preserve the requested aperture aspect while retaining cladding on both axes.
      const targetU=Math.floor(Math.sqrt(mode3d.max_cells*spans[0]/spans[1]));
      spans[0]=Math.min(spans[0],Math.floor(mode3d.max_cells/minV),Math.max(minU,targetU));
      spans[1]=Math.min(spans[1],Math.floor(mode3d.max_cells/spans[0]));
    }
    for(const [k,i] of transverse.entries()){
      const n=config.shape[i]-2*config.pml,length=spans[k];
      if(length<guide.size[i]+2)return;
      candidate.size[i]=length;
      const start=guide.start[i]-Math.floor((length-guide.size[i])/2);
      candidate.position[i]=Math.min(config.pml+n-length,Math.max(config.pml,start));
    }
    candidate.size[along]=1;
    const low=Math.max(config.pml,guide.start[along])+1;
    const high=Math.min(config.shape[along]-config.pml,guide.start[along]+guide.size[along])-2;
    if(low>high)return;
    candidate.position[along]=Math.min(high,low+1);
    if(!sourceGeometry(candidate).mode)return;
    Object.assign(item,candidate);
  }
  item.profile="mode";
  if(line)item.direction=1;
}
function newSensor(list,type){
  const src=list==="sources",shape=config.shape;
  const limits=sensorBounds({type});
  const span=limits.map(([lo,hi])=>hi-lo);
  const narrow=span.findIndex(n=>n<1);
  if(narrow>=0){
    const axis="XYZ"[narrow],extra=type==="current"||type==="soft"?2:1;
    const min=2*config.pml+extra;
    throw Error(T(`${axis} 轴无可用位置，需至少 ${min} 格，或减小 PML。`,
      `No valid ${axis} position. Provide at least ${min} cells or reduce PML.`));
  }
  const dimensions=type==="plane"?2:type==="line"?1:type==="block"?3:0;
  const active=[0,1,2].filter(i=>shape[i]>1);
  if(type==="plane"&&active.length!==3)
    throw Error(T("二维模型请使用线源，面源需要三维网格。","Use a line source in 2D. Plane sources require a 3D grid."));
  const main=selection.list==="objects"?selectedItem():config.objects[0];
  const reference=config.sources.find(s=>s.profile==="mode");
  const preferred=reference?sourceGeometry(reference).propagation:main?.type==="waveguide"?main.size.indexOf(Math.max(...main.size)):"xyz".indexOf(main?.axis||"x");
  const along=active.includes(preferred)?preferred:active[0];
  const axes=[1,2,0].filter(i=>span[i]>=2).sort((a,b)=>Number(a===along)-Number(b===along)).slice(0,dimensions);
  if((type==="plane"||type==="line")&&axes.length<dimensions)
    throw Error(T("网格内部空间不足，请增大网格或减小 PML","Increase the grid size or reduce PML thickness."));
  const size=span.map((n,i)=>axes.includes(i)?Math.max(2,Math.floor(n*.42)):1);
  const position=limits.map(([lo],i)=>lo+Math.floor((span[i]-size[i]+1)/2));
  if(type!=="point"&&span[along]>5&&size[along]===1)
    position[along]=src?limits[along][0]+2:limits[along][1]-3;
  const fields={name:unusedName(src?"S":"D"),position,type};
  if(dimensions)fields.size=size;
  // Probes record all channels. Only older projects carry a preferred
  // component, which is preserved when those projects are edited.
  if(!src)return fields;
  const transverse=[1,0,2].find(i=>i!==along&&(type!=="plane"||size[i]>1));
  const polarization=type==="soft"?"z":"xyz"[transverse];
  const item={...fields,polarization,amplitude:1,wavelength_nm:config.sources[0]?.wavelength_nm||1550,waveform:"continuous"};
  if(type==="soft")item.samples=[1];
  if(type==="line"||type==="plane"){
    item.profile="plane";
    if((type==="line"&&analysisType()==="focus")||(type===(shape[2]===1?"line":"plane")&&analysisType()==="rt"))setLineProfile(item,analysisType());
    else configureLaunch(item,along);
  }
  return placeEmitter(item,along);
}
async function openExample(kind,comparison=false,dimension,spacing){
  const soi=!comparison&&soiKinds.has(kind);
  if(!soi&&!(comparison?controlKinds:qualified).has(kind)){
    toast(T("该器件可手动建模，暂无通过验收的独立示例。","This geometry is available for manual modeling. No verified example is listed."));return;
  }
  if(dimension!==undefined&&!exampleDimensions[kind]?.includes(dimension)){
    toast(T("该示例没有此维度的项目。","This example is unavailable in that dimension."),true);return;
  }
  if(dirty&&!await confirmAction(T("打开示例","Open example"),T("当前未导出的修改将被替换。","Unsaved changes will be replaced."),T("打开","Open")))return;
  const version=++revision;
  invalid=T("正在载入示例","Loading example");runButton();status(invalid);
  try{
    const query=new URLSearchParams();
    if(dimension)query.set("dimension",dimension);
    if(soi&&spacing)query.set("spacing_nm",spacing);
    const project=await api((comparison?"/api/controls/":"/api/examples/")+encodeURIComponent(kind)+(query.toString()?"?"+query:""));
    if(version!==revision)return;
    if(dimension&&modelDimension(project)!==dimension)throw Error(T("返回的示例网格维度与所选维度不一致。","The returned grid has a different dimension."));
    if(soi&&spacing&&project.spacing_nm!==spacing)throw Error(T("返回的示例网格间距不符。","Unexpected cell size in SOI example."));
    const previousMode=config.sources.some(s=>s.profile==="mode");
    loadModel(project,false,comparison?"control:"+kind:kind);page("model");
    if(comparison)toast(controlName(kind)+T(" · 导引对照"," · Guidance control"));
    if(["grating","tff"].includes(project.optical)){
      toast(T("测量反射谱使用宽带高斯脉冲。切换为连续波可测单一波长。","Reflectance spectra use a broadband Gaussian pulse. Select continuous wave for one wavelength."));
    }else if(project.optical==="ring"&&project.sources[0]?.waveform==="gaussian"){
      toast(T("高斯脉冲测四端口光谱。选择「单波长」可切换到连续波。","A Gaussian pulse measures all four ports. Choose Single λ for a CW run."));
    }else if(previousMode&&!project.sources.some(s=>s.profile==="mode")){
      const profile=sourceProfile(project.sources[0]);
      toast(T(`此示例使用${profile}照明，可在光源属性中查看。`,`This example uses ${profile} illumination. See the source properties.`));
    }
  }catch(error){
    if(version===revision){renderFields();validate();toast(error.message,true)}
  }
}
function setupCatalog(){
  const open=standalone=>{
    if(!config)return;
    examplesMode=standalone;category="objects";
    $("catalog-title").textContent=standalone?T("独立示例","Example projects"):t("添加模型元素");
    $("catalog-tabs").hidden=standalone;
    $("catalog-hint").hidden=!standalone;
    $("catalog-search").hidden=false;
    const count=Object.values(exampleDimensions).reduce((a,v)=>a+v.length,soiKinds.size)||qualified.size+controlKinds.size;
    $("catalog-hint").textContent=T(`${count} 个独立项目 · 选择维度或网格步长`,`${count} projects · Select dimension or cell size`);
    $("catalog-search").placeholder=standalone?T("查找器件示例","Search examples"):t("查找器件、光源或探测器");
    $("catalog-search").value="";
    renderCatalog();$("add-menu").scrollTop=0;
    $("catalog").showModal();$("catalog-search").focus();
  };
  $("add").onclick=()=>open(false);
  $("examples").onclick=()=>open(true);
  $("catalog-search").oninput=renderCatalog;
  $("catalog-close").onclick=()=>$("catalog").close();
  $("catalog-tabs").onclick=e=>{
    const btn=e.target.closest("button");if(!btn)return;
    category=btn.dataset.category;$("catalog-search").value="";renderCatalog();
  };
  $("add-menu").onclick=async e=>{
    const btn=e.target.closest("button");if(!btn)return;
    if(btn.dataset.spacing){
      const kind=btn.closest(".example-entry").dataset.example;
      $("catalog").close();return openExample(kind,false,3,+btn.dataset.spacing);
    }
    if(btn.dataset.dimension){
      const p=btn.closest(".example-entry").dataset;
      $("catalog").close();return openExample(p.control||p.example,!!p.control,+btn.dataset.dimension);
    }
    if(btn.dataset.control){$("catalog").close();openExample(btn.dataset.control,true);return}
    if(btn.dataset.example){$("catalog").close();openExample(btn.dataset.example);return}
    const {family,new:kind}=btn.dataset;
    try{
      if((config.optical||config.analysis||config.capture)&&family==="sources"&&config.sources.length)
        throw Error(T("此测量仅支持一个光源。请编辑现有光源。","This measurement uses one source. Edit the existing source."));
      const obj=family==="objects"?newObject(kind):newSensor(family,kind);
      if(family!=="objects"){
        const error=sensorIssue(obj);
        if(error)throw Error(error);
      }
      $("catalog").close();
      if(family==="objects"&&!spaceAvailable(obj.size,obj.start)){
        const ok=await confirmAction(T("器件区域重叠","Overlapping regions"),
          qualified.has(kind)?T("当前器件的边界框与现有器件重叠。可取消并从「示例」单独打开。","The bounding boxes overlap. Cancel and use Examples to open a separate model."):
          T("该几何体将覆盖重叠区域的介质。添加后请检查位置、材料和激励。","The new geometry will replace material in the overlap. Check placement, materials and excitation."),
          T("确认添加","Add anyway"));
        if(!ok)return;
      }
      config[family].push(obj);
      select(family,config[family].length-1);modified();
      if(family==="sources"&&obj.profile==="plane"){
        toast(T("未识别到兼容的导波端口，新增均匀激励。可在属性中设置截面和分布。","No compatible waveguide port found. Added a uniform excitation. Set its section and profile in Properties."));
      }
      $("tree").querySelector(".chosen")?.scrollIntoView({block:"nearest"});
    }catch(error){$("catalog").close();toast(error.message,true)}
  };
}

const materialCache=new Map(),manualIndex=new WeakMap(),resolvedIndex=new WeakMap();
const fixedMedia=new Map([["Si",3.476],["SiO₂",1.444],["Air",1]]);
function fixedMedium(o){
  const [material,n,k]=materialKeys(o);
  if(!o[material]&&!o[k])for(const [name,index] of fixedMedia)if(o[n]===index)return "fixed:"+name;
  return "";
}
const wavelength=()=>config.sources[0]?.wavelength_nm??config.objects.find(o=>o.gds)?.gds.wavelength_nm;
function materialKeys(o){
  return o===config?["background_material","background_n","background_k"]:["material","n","k"];
}
function changeMaterial(o,value){
  const [material,n,k]=materialKeys(o);
  if(!o[material])manualIndex.set(o,[o[n],o[k]||0]);
  if(value.startsWith("fixed:")&&fixedMedia.has(value.slice(6))){
    delete o[material];o[n]=fixedMedia.get(value.slice(6));o[k]=0;
  }else if(!value){
    [o[n],o[k]]=manualIndex.get(o)||[o[n],o[k]||0];delete o[material];
  }else o[material]=value;
  resolvedIndex.delete(o);
}
async function resolveMaterials(version){
  const lambda=wavelength();
  const active=[config,...config.objects].filter(o=>o[materialKeys(o)[0]]);
  if(!lambda||!active.length)return;
  await Promise.all(active.map(async o=>{
    const [material,n,k]=materialKeys(o),id=o[material],key=id+"@"+lambda;
    if(!materialCache.has(key)){
      const q=new URLSearchParams({id,wavelength_nm:lambda});
      materialCache.set(key,api("/api/materials?"+q).catch(e=>{materialCache.delete(key);throw e}));
      if(materialCache.size>128)materialCache.delete(materialCache.keys().next().value);
    }
    try{
      const data=await materialCache.get(key);
      if(version!==revision)return;
      o[n]=data.n;o[k]=data.k||0;resolvedIndex.set(o,data);
    }catch(error){
      if(version!==revision)return;
      resolvedIndex.set(o,{error:error.message});
    }
  }));
  if(version!==revision)return;
  graph.draw();
  const current=selectedItem();
  if($("material-values")&&active.includes(current))$("material-values").innerHTML=indexFields(current);
  for(const item of active){
    const ref=resolvedIndex.get(item);
    if(ref?.error)throw Error(ref.error);
    if(ref&&!ref.supported)throw Error(T(ref.reason_zh,ref.reason_en));
  }
}
function indexFields(o){
  const [material,n,k]=materialKeys(o),auto=!!o[material],ref=resolvedIndex.get(o);
  const data=materials.find(m=>m.id===o[material]);
  let info="";
  const formatted=v=>Number(v.toPrecision(7));
  if(auto&&data)info+=`<span class="range">${formatted(data.min_nm)} – ${formatted(data.max_nm)} nm</span>`;
  if(auto&&ref?.error)return info+`<small class="warning">${esc(ref.error)}</small>`;
  if(auto&&(!ref||ref.wavelength_nm!==wavelength()))return info+`<span class="range">${T("正在查询光学常数…","Loading optical constants…")}</span>`;
  const channel=(id,label,value)=>`<label>${label}${auto?`<output id="${id}" title="${value}">${formatted(value)}</output>`:input(id,value)}</label>`;
  let html=`<div class="indices">${channel(n,"n",o[n])}${channel(k,"k",o[k]||0)}</div>`;
  const lambda=wavelength();
  if(lambda>0){
    const epsilon=ref?.epsilon_r??(o[n]**2-(o[k]||0)**2);
    // Same vacuum constants as materials.py: epsilon0 = 1/(4π·10⁻⁷ c²).
    const sigma=ref?.conductivity_s_m??(1e16*o[n]*(o[k]||0)/(299792458*lambda));
    html+=`<small id="coefficients" title="${T("相对介电常数与等效电导率","Relative permittivity and equivalent conductivity")}">εᵣ = ${Number(epsilon.toPrecision(6))}　·　σ = ${Number(sigma.toPrecision(5))} S/m</small>`;
  }
  if(auto&&ref&&!ref.has_k)info+=`<small>${T("无 k 数据，按无损处理","No k data. Treated as lossless.")}</small>`;
  if(o[k]&&(!auto||ref.supported))info+=`<small>${T("仅在中心波长用等效电导率近似，未拟合宽带色散。","Equivalent conductivity at the centre wavelength only. No broadband dispersion fit.")}</small>`;
  if(auto&&ref&&!ref.supported)info+=`<small class="warning">${esc(T(ref.reason_zh,ref.reason_en))}</small>`;
  return html+info;
}
function materialEditor(o){
  const [material]=materialKeys(o);
  const byClass=[
    [T("半导体","Semiconductors"),["Si","Ge","GaAs","InAs","InP"]],
    [T("介质与晶体","Dielectrics & crystals"),["SiO2","Si3N4","Al2O3","LiNbO3","H2O"]],
    [T("金属及其他","Metals & others"),[]]
  ];
  const options=[`<option value="">${t("自定义")}</option>`];
  const fixed=fixedMedium(o);
  options.push(`<optgroup label="${T("固定折射率 · 无损","Fixed index · lossless")}">`+
    [...fixedMedia].map(([name,index])=>`<option value="fixed:${name}" ${fixed==="fixed:"+name?"selected":""}>${name==="Air"?T("空气","Air"):name} · n = ${index}</option>`).join("")+"</optgroup>");
  const remaining=new Set(materials.map(m=>m.id));
  for(const [label,ids] of byClass){
    const entries=(ids.length?ids:[...remaining]).filter(id=>remaining.delete(id));
    if(!entries.length)continue;
    options.push(`<optgroup label="${label}">`+entries.map(id=>
      `<option value="${esc(id)}" ${id===o[material]?"selected":""}>${esc(id)}</option>`
    ).join("")+"</optgroup>");
  }
  return `<section class="material">
    <div class="row-label">${t(o===config?"背景材料":"材料")}<small>λ = ${wavelength()??"—"} nm</small></div>
    <select id="${material}" aria-label="${t(o===config?"背景材料":"材料")}" data-field="${material}">${options.join("")}</select>
    <div id="material-values">${indexFields(o)}</div>
  </section>`;
}
