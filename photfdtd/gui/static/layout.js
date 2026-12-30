"use strict";
// GDS stores XY masks and numeric layer/datatype pairs. Process semantics
// live in a separate, explicit mapping. The editor changes only on Apply.
let gdsSupport,gdsSession;
const gdsKey=r=>r.layer+"/"+r.datatype;
const gdsLayerLabel=o=>"GDS "+gdsKey(o.gds);
const gdsColor=i=>["#006b98","#008078","#ab6216","#7250a3","#a04053","#547335"][i%6];
const gdsNumber=x=>Number.isFinite(x)?Number(x.toPrecision(8)):"—";
function gdsProperties(o){
  const g=o.gds;
  return meta(T("版图层 / 数据类型","Layer / datatype"),gdsLayerLabel(o))+
    meta(T("单元","Cell"),g.cell)+meta(T("图形极性","Mask polarity"),
      g.polarity==="negative"?T("负形","Negative"):T("正形","Positive"))+
    meta("DBU",g.dbu_nm+" nm")+materialEditor(o)+
    [0,1,2].filter(i=>config.shape[i]>1).map(i=>meta("XYZ"[i],
      cellInterval(o.start[i],o.start[i]+o.size[i],config.spacing_nm))).join("")+
    (g.dimension===3?meta(T("设计底面 / 厚度","Design Z / thickness"),g.z_nm+" / "+g.thickness_nm+" nm"):"")+
    '<p class="help">'+T("坐标为网格包围盒。轮廓和位置来自版图，修改几何请重新导入。","Coordinates show meshed bounds. Reimport the layout to change its outline or placement.")+'</p>';
}
// The running server advertises the templates for which it can export
// continuous outlines. Older servers only preserve imported masks.
function gdsGeometry(o,mode){
  if(mode==="slice")return "slice";
  if(o.type==="gds")return "mask";
  const catalog=gdsSupport?.catalog,p=o.params||{},xy=["x","y"].includes(o.axis??"x");
  const has=group=>catalog?.[group]?.includes(o.type);
  const port=p.port_cells??(o.type==="phc_waveguide"?7:0);
  const design=has("always")||xy&&(has("planar")||has("port")&&port>0||
    has("focal")&&p.focal_cells>0)||has("centered")&&p.centered===1||
    has("layered")&&p.exact_layers===1;
  return design?"design":"grid";
}
function gdsSourceLabel(source){
  return {mask:T("原掩模","Imported mask"),design:T("设计轮廓","Design outline"),
    grid:T("网格投影","Grid projection"),slice:T("网格截面","Grid slice")}[source];
}
function gdsExportNote(s){
  if(s.mode==="slice"&&localGrid(config))return '<p class="warning">'+T("截面仅使用设计网格，未包含局部加密或共形系数。","Slice uses design cells only. It omits local refinement and conformal coefficients.")+'</p>';
  if(s.mode==="slice"&&config.conformal)return '<p class="warning">'+T("Z 网格截面仅导出格心材料占用，不含共形填充比例或耦合系数。需要连续边界时请选择 XY 版图并核对几何来源。",
    "The Z grid slice exports cell-center material occupancy only. It omits conformal fill fractions and coupling coefficients. For continuous contours choose XY layout and check each geometry source.")+'</p>';
  if(s.mode==="slice")return '<p>'+T("按 Z 格点导出可见材料的正形截面。边缘保留求解网格的阶梯，原掩模极性不适用。",
    "The visible material at this Z index is exported as positive shapes with stair-stepped grid edges. Original mask polarity does not apply.")+'</p>';
  const fallback=new Set(s.rows.filter(r=>!r.skip&&gdsGeometry(config.objects[r.index],s.mode)==="grid").map(r=>r.index));
  return '<p>'+T("保留导入的掩模轮廓与极性。支持的器件按设计轮廓导出，曲线用多边形逼近。源、探测器和仿真参数不写入版图。",
      "Imported masks keep their outlines and polarity. Supported devices use design outlines with polygonal curves. Sources, probes and solver settings are omitted.")+'</p>'+
    (fallback.size?'<p class="warning">'+T(fallback.size+" 个器件只能导出网格投影，边缘可能有阶梯。请核对下表的几何来源。",
      "Grid projection only for "+fallback.size+" device(s). Check the geometry column for possible stair-stepped edges.")+'</p>':"");
}
function gdsExportRows(c){
  const rows=[],used=new Set(c.objects.filter(o=>o.gds).map(o=>gdsKey(o.gds)));
  const zOrigin=c.objects.find(o=>o.gds)?.gds.origin_nm?.[2]??0;
  let next=1;
  for(const [index,o] of c.objects.entries()){
    const g=o.gds;
    for(const tag of spec(o.type)?.secondary?[1,2]:[1]){
      while(used.has(next+"/0"))next++;
      rows.push({index,tag,name:exampleName(o.name)+(tag===2?" · n₂":""),
        layer:g?.layer??next++,datatype:g?.datatype??0,skip:false,
        material:tag===1?o.material:undefined,n:tag===1?o.n:o.n2,k:tag===1?o.k||0:0,
        z_nm:g?.z_nm??(zOrigin+o.start[2]*c.spacing_nm),thickness_nm:g?.thickness_nm??o.size[2]*c.spacing_nm,
        polarity:g?.polarity||"positive"});
    }
  }
  return rows;
}
function gdsInit(exporting){
  const dbu=config.objects.find(o=>o.gds)?.gds.dbu_nm??Math.min(1,config.spacing_nm);
  return {exporting,busy:false,rows:exporting?gdsExportRows(config):[],profile:"",custom:null,
    cell:"TOP",dimension:3,spacing_nm:20,padding_nm:400,background_n:1,wavelength_nm:1550,
    mode:"layout",precision_nm:Math.max(.001,Math.min(dbu,1000)),z_index:Math.floor(config.shape[2]/2),cut:false};
}
function gdsProfiles(s){
  return {...gdsSupport.presets,...(s.custom?{custom:s.custom}:{})};
}
function gdsSetProfile(s,id){
  const profile=gdsProfiles(s)[id];
  const lookup=new Map((profile?.layers||[]).map(r=>[gdsKey(r),r]));
  s.profile=id;
  if(s.exporting){
    s.rows=gdsExportRows(config);
    // Never assign a process layer on export based on equal numerical n.
    if(profile)for(const row of s.rows)Object.assign(row,{layer:"",datatype:""});
  }else{
    s.rows=(s.inspection?.layers||[]).map(raw=>{
      const p=lookup.get(gdsKey(raw));
      const choice=p?.material||((p&&!p.skip&&Number.isFinite(p.n))?"custom":"");
      return {layer:raw.layer,datatype:raw.datatype,skip:!raw.count||!!p?.skip,annotation:!raw.count,name:!raw.count?T("仅文字","Text only"):p?.name||"",
        choice,n:p?.n??"",k:p?.k??0,z_nm:p?.z_nm??0,thickness_nm:p?.thickness_nm??"",
        polarity:p?.polarity||"positive"};
    });
  }
  s.candidate=null;s.blob=null;
  if(s.exporting)s.inspection=null;
  if(!s.exporting&&profile?.clip_nm){
    [s.xmin,s.ymin,s.xmax,s.ymax]=profile.clip_nm;s.cut=true;
  }
  if(!s.exporting&&profile?.wavelength_nm)s.wavelength_nm=profile.wavelength_nm;
}
function gdsError(zh,en){throw Error(T(zh,en))}
function gdsValidPair(r){
  return [r.layer,r.datatype].every(v=>Number.isInteger(v)&&v>=0&&v<=65535);
}
function gdsReadMap(map){
  if(map?.schema!=="photfdtd.gds.layers"||map.version!==1||!Array.isArray(map.layers)||
    !map.layers.length||map.layers.length>512)gdsError("需要 photfdtd 工艺映射 JSON v1。","Choose a photfdtd process map JSON v1.");
  const seen=new Set();
  const layers=map.layers.map(r=>{
    if(!r||!gdsValidPair(r)||seen.has(gdsKey(r))||
        r.skip!==undefined&&typeof r.skip!=="boolean"||
        r.polarity!==undefined&&!["positive","negative"].includes(r.polarity)||
        r.material!==undefined&&!materials.some(m=>m.id===r.material)||
        !r.skip&&!r.material&&!(Number.isFinite(r.n)&&r.n>0)||
        r.k!==undefined&&!(Number.isFinite(r.k)&&r.k>=0)||
        r.z_nm!==undefined&&!Number.isFinite(r.z_nm)||
        r.thickness_nm!==undefined&&!(Number.isFinite(r.thickness_nm)&&r.thickness_nm>0))
      gdsError("映射含重复层、未知材料或无效数值。","Duplicate layer, unknown material or invalid map value.");
    seen.add(gdsKey(r));return {...r,name:String(r.name||"").slice(0,96)};
  });
  if(map.clip_nm&&(!Array.isArray(map.clip_nm)||map.clip_nm.length!==4||!map.clip_nm.every(Number.isFinite)||
    map.clip_nm[0]>=map.clip_nm[2]||map.clip_nm[1]>=map.clip_nm[3]))gdsError("裁剪区间无效。","Invalid clipping region.");
  if(map.wavelength_nm!==undefined&&!(Number.isFinite(map.wavelength_nm)&&map.wavelength_nm>0))
    gdsError("波长无效。","Invalid wavelength.");
  return {clip_nm:map.clip_nm,wavelength_nm:map.wavelength_nm,name:String(map.name||T("已载入映射","Loaded map")).slice(0,96),layers};
}
function gdsMapping(s){
  const rows=s.rows.map(r=>{
    if(s.exporting){
      if(!r.skip&&!gdsValidPair(r))gdsError("请为每个选中器件填写图层号和数据类型（0–65535）。","Enter a layer and datatype (0–65535) for each selected object.");
      return {index:r.index,tag:r.tag,layer:r.skip?0:r.layer,datatype:r.skip?0:r.datatype,skip:r.skip};
    }
    const entry={layer:r.layer,datatype:r.datatype,skip:r.skip};
    if(r.skip)return entry;
    if(!r.choice)gdsError(gdsKey(r)+" 未映射。请选择材料或取消勾选。",gdsKey(r)+" is unmapped. Select a material or clear the checkbox.");
    if(r.choice==="custom"||r.choice.startsWith("fixed:")){
      if(!(Number.isFinite(r.n)&&r.n>0&&Number.isFinite(r.k)&&r.k>=0))
        gdsError(gdsKey(r)+" 请检查 n 和 k。",gdsKey(r)+" requires valid n and k.");
      entry.n=r.n;entry.k=r.k;
    }else entry.material=r.choice;
    entry.polarity=r.polarity;
    if(s.dimension===3){
      if(!Number.isFinite(r.z_nm)||!(Number.isFinite(r.thickness_nm)&&r.thickness_nm>0))
        gdsError(gdsKey(r)+" 需要底面高度和正厚度。",gdsKey(r)+" requires Z and positive thickness.");
      entry.z_nm=r.z_nm;entry.thickness_nm=r.thickness_nm;
    }
    return entry;
  });
  if(!rows.some(r=>!r.skip))gdsError("请至少选择一层。","Select at least one layer.");
  return rows;
}
function gdsMapDocument(s){
  const records=new Map(),rows=gdsMapping(s);
  rows.forEach((r,i)=>{
    const v=s.rows[i];
    if(s.exporting&&r.skip)return;
    let record={...r};
    if(!s.exporting&&v.name)record.name=v.name;
    if(s.exporting){
      record={layer:r.layer,datatype:r.datatype,polarity:s.mode==="slice"?"positive":v.polarity};
      if(v.material)record.material=v.material;else Object.assign(record,{n:v.n,k:v.k});
      if(config.shape[2]>1&&s.mode==="layout")Object.assign(record,{z_nm:v.z_nm,thickness_nm:v.thickness_nm});
    }
    const key=gdsKey(r);
    if(records.has(key)&&JSON.stringify(records.get(key))!==JSON.stringify(record))
      gdsError(key+" 多个材料或高度共用同一层，请先分配独立层号。",key+" has conflicting materials or heights. Assign distinct layers first.");
    records.set(key,record);
  });
  const first=(s.exporting?config:s.candidate?.config)?.objects.find(o=>o.gds)?.gds;
  const negative=[...records.values()].some(r=>r.polarity==="negative");
  const clip_nm=!s.exporting&&s.cut?[s.xmin,s.ymin,s.xmax,s.ymax]:negative?first?.clip?.map(x=>x*first.dbu_nm):undefined;
  if(negative&&!clip_nm)gdsError("请先检查网格，确定负形边界。","Check the mesh first to establish negative-mask bounds.");
  return {clip_nm,wavelength_nm:s.exporting?wavelength()||first?.wavelength_nm:s.wavelength_nm,schema:"photfdtd.gds.layers",version:1,name:gdsProfiles(s)[s.profile]?.name||"photfdtd",
    layers:[...records.values()]};
}
function gdsPayload(s){
  const mapping=gdsMapping(s);
  if(s.exporting){
    if(!/^[A-Za-z0-9_$?]{1,32}$/.test(s.cell))gdsError("单元名限 1–32 个英文字符、数字或 _ $ ?。","Use 1–32 ASCII letters, digits or _ $ ? for the cell.");
    if(!(s.precision_nm>=.001&&s.precision_nm<=1000))gdsError("精度范围 0.001–1000 nm。","Precision must be 0.001–1000 nm.");
    if(s.precision_nm>config.spacing_nm&&s.rows.some(r=>!r.skip&&gdsGeometry(config.objects[r.index],s.mode)==="design"))
      gdsError("设计轮廓要求 DBU ≤ "+config.spacing_nm+" nm。","Design outlines require DBU ≤ "+config.spacing_nm+" nm.");
    if(s.mode==="slice"&&(!Number.isInteger(s.z_index)||s.z_index<0||s.z_index>=config.shape[2]))
      gdsError("Z 格点超出范围。","Z index is out of range.");
    return {config,cell:s.cell,precision_nm:s.precision_nm,mode:s.mode,mapping,...(s.mode==="slice"?{z_index:s.z_index}:{})};
  }
  const {data,dimension,spacing_nm,padding_nm,background_n,wavelength_nm}=s;
  const body={data,cell:s.inspection.cell,dimension,spacing_nm,padding_nm,background_n,wavelength_nm,mapping};
  if(!(spacing_nm>0&&padding_nm!==""&&padding_nm>=0&&background_n>0&&wavelength_nm>0))
    gdsError("检查网格、留白、背景和波长。","Check grid spacing, padding, background and wavelength.");
  if(s.cut){
    const clip=[s.xmin,s.ymin,s.xmax,s.ymax];
    if(!clip.every(Number.isFinite)||clip[0]>=clip[2]||clip[1]>=clip[3])gdsError("裁剪区间无效。","Invalid clipping region.");
    body.clip_nm=clip;
  }
  return body;
}
function gdsOptions(value,pairs){
  return pairs.map(([key,label])=>'<option value="'+esc(key)+'"'+(String(value)===String(key)?" selected":"")+'>'+esc(label)+'</option>').join("");
}
function gdsField(s,k,label,choices){
  const attr=' data-setting="'+k+'"';
  const field=choices?'<select'+attr+'>'+gdsOptions(s[k],choices)+'</select>':
    '<input'+attr+(k==="cell"?' type="text" maxlength="32"':' type="number" step="any"')+' value="'+esc(s[k])+'">';
  return '<label>'+label+field+'</label>';
}
function gdsZoomBox(bounds,zoom,cx,cy){
  const [x,y,w,h]=bounds,width=w/zoom,height=h/zoom;
  return [Math.max(x,Math.min(cx-width/2,x+w-width)),
    Math.max(y,Math.min(cy-height/2,y+h-height)),width,height];
}
function gdsZoom(panel,action,event){
  const svg=panel.querySelector("svg"),box=svg.viewBox.baseVal;
  const bounds=svg.dataset.bounds.split(" ").map(Number);
  const current=Number(svg.dataset.zoom||1);
  const zoom=action==="fit"?1:Math.min(64,Math.max(1,current*(action==="out"?0.5:2)));
  let cx=box.x+box.width/2,cy=box.y+box.height/2;
  if(action==="center"){
    const p=svg.createSVGPoint();
    p.x=event.clientX;p.y=event.clientY;
    const point=p.matrixTransform(svg.getScreenCTM().inverse());
    cx=point.x;cy=point.y;
  }
  svg.setAttribute("viewBox",gdsZoomBox(bounds,zoom,cx,cy).join(" "));
  svg.dataset.zoom=zoom;
  panel.querySelector("output").textContent=zoom+"×";
  panel.querySelector('[data-zoom="out"]').disabled=zoom===1;
  panel.querySelector('[data-zoom="in"]').disabled=zoom===64;
}
function gdsPreview(info,s,mapped=false){
  if(!info?.bbox_nm)return "";
  const [x0,y0,x1,y1]=info.bbox_nm,w=x1-x0,h=y1-y0;
  if(!(w>0&&h>0))return "";
  let fallback=false;
  const legend=[];
  const paths=info.layers.map((layer,i)=>{
    const index=s.rows.findIndex(r=>!r.skip&&gdsKey(r)===gdsKey(layer));
    if(!s.exporting&&index<0||layer.count===0)return "";
    const color=gdsColor(index<0?i:index),points=layer.preview_complete===false?[]:layer.preview||[];
    if(s.exporting){
      const sources=new Set(s.rows.filter(r=>!r.skip&&gdsKey(r)===gdsKey(layer))
        .map(r=>gdsSourceLabel(gdsGeometry(config.objects[r.index],s.mode))));
      legend.push('<span style="border-color:'+color+'">'+esc(gdsKey(layer))+' · '+[...sources].join(" + ")+'</span>');
    }
    let d=points.filter(poly=>Array.isArray(poly)&&poly.length>=3&&poly.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)))
      .map(poly=>"M"+poly.map(p=>p.join(" ")).join("L")+"Z").join("");
    const box=!d;
    if(box){
      fallback=true;
      const [l,b,r,t]=layer.bbox_nm||info.bbox_nm;
      d="M"+l+" "+b+"H"+r+"V"+t+"H"+l+"Z";
    }
    return '<path vector-effect="non-scaling-stroke" fill="'+color+'" fill-opacity="'+(box?0:.22)+'" stroke="'+color+'"'+(box?' stroke-dasharray="4 3"':'')+' d="'+esc(d)+'"><title>'+esc(gdsKey(layer))+'</title></path>';
  }).join("");
  const caption=(mapped?T("XY 材料投影","XY material projection"):s.exporting?
    (s.mode==="slice"?T("导出截面","Exported slice")+" · Z["+s.z_index+"]":T("导出版图","Exported layout")):
    T("XY 光刻图形","XY mask"))+" · "+gdsNumber(w/1000)+" × "+gdsNumber(h/1000)+" µm";
  const bounds=[x0,y0,w,h].join(" ");
  return '<div class="layout-preview"><div class="layout-art"><svg role="img" aria-label="'+caption+'" data-bounds="'+bounds+'" viewBox="'+bounds+'"><g transform="translate(0 '+(y0+y1)+') scale(1 -1)">'+paths+
    '</g></svg></div><div><b>'+caption+'</b><br>DBU '+gdsNumber(info.dbu_nm)+' nm · '+info.layers.length+T(" 层"," layers")+
    '<br>X ['+gdsNumber(x0)+", "+gdsNumber(x1)+'] nm · Y ['+gdsNumber(y0)+", "+gdsNumber(y1)+'] nm'+
    (fallback?'<br>'+T("虚线仅示包围盒。","Dashes show bounding boxes only."):"")+
    (legend.length?'<div class="layout-legend">'+legend.join("")+'</div>':"")+
    '<div class="layout-zoom"><button data-zoom="out" disabled aria-label="'+T("缩小","Zoom out")+'">−</button>'+
    '<output>1×</output><button data-zoom="in" aria-label="'+T("放大","Zoom in")+'">+</button>'+
    '<button data-zoom="fit">'+T("复位","Fit")+'</button>'+T("点击图形放大","Click the shape to zoom")+'</div></div></div>';
}
function gdsTable(s){
  const profile=gdsProfiles(s)[s.profile];
  const heads=s.exporting?[T("器件及材料","Object / material"),T("几何来源","Geometry"),T("工艺层","Process layer"),"Layer","Datatype"]:
    [T("图层 / 类型","Layer / type"),T("材料","Material"),"n","k",T("极性","Polarity"),
      ...(s.dimension===3?[T("底面 Z (nm)","Z (nm)"),T("厚度 (nm)","Thickness (nm)")]:[])];
  const materialOptions=[["",T("待映射","Unmapped")],["custom",t("自定义")],
    ...[...fixedMedia].map(([name,n])=>["fixed:"+name,name+" · "+n]),
    ...materials.map(m=>[m.id,m.id+" · λ"])];
  const processOptions=[["",T("手动","Manual")],...(profile?.layers||[]).filter(l=>!l.skip).map(l=>[gdsKey(l),gdsKey(l)+" "+l.name])];
  const rows=s.rows.map((r,i)=>{
    const id=esc((s.exporting?r.name:gdsKey(r))+" · ");
    const attr=(k,label)=>' data-row="'+i+'" data-value="'+k+'" aria-label="'+id+esc(label)+'"';
    const input=(k,label,readonly=false)=>'<td><input type="number" step="'+(["layer","datatype"].includes(k)?"1":"any")+'"'+attr(k,label)+' value="'+esc(r[k]??"")+'"'+(r.skip||readonly?" disabled":"")+'></td>';
    const select=(k,v,choices,label)=>'<td><select'+attr(k,label)+(r.skip?" disabled":"")+'>'+gdsOptions(v,choices)+'</select></td>';
    let row='<td><input type="checkbox"'+attr("skip",T("使用","Use"))+(r.annotation?" disabled":"")+(r.skip?"":" checked")+'></td>';
    if(s.exporting){
      const obj=config.objects[r.index],source=gdsGeometry(obj,s.mode);
      row+='<td><b>'+esc(r.name)+'</b><small>'+esc(r.material||"n = "+gdsNumber(r.n))+
        (r.polarity==="negative"&&s.mode==="layout"?T(" · 负形"," · Negative"):"")+'</small></td>'+
        '<td'+(source==="grid"&&!r.skip?' class="warning"':'')+'>'+gdsSourceLabel(source)+
        (obj.gds?'<small>'+T("原层 ","Original ")+esc(gdsKey(obj.gds))+'</small>':"")+'</td>'+
        select("pair",gdsKey(r),processOptions,heads[2])+input("layer","Layer")+input("datatype","Datatype");
    }else{
      const manual=r.choice==="custom";
      row+='<td><b style="border-color:'+gdsColor(i)+'">'+esc(gdsKey(r))+'</b><small>'+
        esc(r.name||T("图形","Shapes")+" × "+s.inspection.layers[i].count)+'</small></td>'+
        select("choice",r.choice,materialOptions,heads[1])+input("n","n",!manual)+input("k","k",!manual)+
        select("polarity",r.polarity,[["positive",T("正形","Positive")],["negative",T("负形","Negative")]],heads[4]);
      if(s.dimension===3)row+=input("z_nm",heads[5])+input("thickness_nm",heads[6]);
    }
    return '<tr'+(r.skip?' class="omitted"':'')+'>'+row+'</tr>';
  }).join("");
  return '<div class="layout-table"><table><thead><tr><th><input id="gds-all" type="checkbox" aria-label="'+T("全选图层","Select all layers")+'"'+
    (s.rows.every(r=>r.annotation||!r.skip)?" checked":"")+'></th>'+heads.map(h=>"<th>"+h+"</th>").join("")+
    '</tr></thead><tbody>'+rows+'</tbody></table></div>';
}
function gdsReport(s){
  const data=s.candidate;
  if(!data)return "";
  const {report:r,config:c}=data;
  const dims=c.shape.join(" × ")+" · "+c.spacing_nm+" nm";
  const masks=c.objects.map(o=>o.gds).filter(g=>g?.clip&&g.polygons);
  const dbu=masks[0]?.dbu_nm;
  const materialPreview=dbu?gdsPreview({dbu_nm:dbu,bbox_nm:masks[0].clip.map(x=>x*dbu),
    layers:masks.map(g=>({layer:g.layer,datatype:g.datatype,
      preview:g.polygons.flatMap(poly=>poly.map(ring=>ring.map(([x,y])=>[x*dbu,y*dbu])))}))},s,true):"";
  return '<section id="gds-review" class="layout-review"><b>'+T("待载入网格","Import preview")+" · "+dims+"</b>"+
    materialPreview+
    '<p>'+T("模型原点在版图坐标系中为 ","Model origin in layout coordinates ")+esc(r.origin_nm.join(", "))+" nm</p>"+
    (r.warnings||[]).map(w=>'<p class="warning">'+esc(T(w.zh,w.en))+'</p>').join("")+
    '<details><summary>'+T("核对各层网格与材料","Check layer mesh and materials")+'</summary>'+
    (r.layers||[]).map(v=>{
      const o=c.objects.find(x=>x.gds&&gdsKey(x.gds)===gdsKey(v));
      return meta(gdsKey(v),v.cells+T(" 格"," cells")+
        (o?" · n = "+gdsNumber(o.n)+" · k = "+gdsNumber(o.k||0):"")+
        (v.area_nm2>0?" · ΔA "+gdsNumber(100*(v.grid_area_nm2/v.area_nm2-1))+"%":"")+
        (s.dimension===3?" · Z "+gdsNumber(v.actual_z_nm)+" nm · "+gdsNumber(v.actual_thickness_nm)+" nm":""));
    }).join("")+'</details></section>';
}
function gdsForm(s){
  const field=(...args)=>gdsField(s,...args);
  const btn=(action,label)=>'<button class="tint" data-action="'+action+'">'+label+'</button>';
  const presets=gdsProfiles(s);
  if(!gdsSupport.available)return '<p>'+T("请安装 photfdtd[gds] 并重新启动工作台。","Install photfdtd[gds] and restart the workbench.")+'</p>';
  let html='<p>'+T("GDSII 只存储平面图形和图层号。不同工艺可复用同一 Layer / Datatype，须按实际 PDK 核对材料和厚度。",
    "GDSII stores XY shapes and layer numbers. Different processes reuse layer/datatype pairs. Check materials and thicknesses against your PDK.")+'</p>';
  const info=s.inspection;
  if(s.exporting){
    if(!s.rows.length||config.shape[0]===1||config.shape[1]===1)
      return html+'<p>'+T("导出需要包含器件的 XY 或三维模型。","Export requires an XY or 3D model containing devices.")+'</p>';
    html+='<div class="layout-fields">'+field("cell",T("单元名","Cell name"))+
      field("precision_nm",T("坐标精度 DBU (nm)","Coordinate DBU (nm)"))+
      field("mode",T("导出模式","Export mode"),[["layout",T("XY 版图","XY layout")],["slice",T("Z 网格截面","Z grid slice")]])+
      (s.mode==="slice"?field("z_index",T("Z 格点","Z index")+" (0–"+(config.shape[2]-1)+")"):"")+'</div>'+
      gdsExportNote(s);
  }else{
    html+='<div class="layout-fields">'+btn("pick",T("选择 GDS 文件","Choose a GDS file"))+
      '<b>'+esc(s.filename||"")+'</b>'+
      (info?field("cell",T("顶层单元","Top cell"),[["",T("选择单元","Choose cell")],...info.cells.map(c=>[c,c])]):"")+'</div>';
    if(!info?.cell)return html+'<p>'+T("支持 .gds、.gdsii，最大 8 MiB。文件仅在本机处理。载入前可预览，当前项目暂不更改。",
      "Choose .gds or .gdsii up to 8 MiB. Files are processed locally. Preview before replacing the open model.")+'</p>';
    html+='<div class="layout-fields">'+field("dimension",t("维度"),[[3,"3D"],[2,"2D · XY"]])+
      field("spacing_nm",T("网格 (nm)","Grid (nm)"))+field("padding_nm",T("留白 (nm)","Padding (nm)"))+
      field("background_n",T("背景 n","Background n"))+field("wavelength_nm","λ (nm)")+
      '<label><input type="checkbox" data-setting="cut"'+(s.cut?" checked":"")+'>'+T("裁剪","Clip")+'</label></div>';
    if(s.cut)html+='<div class="layout-fields">'+["xmin","ymin","xmax","ymax"].map(k=>field(k,k+" (nm)")).join("")+'</div>';
  }
  html+='<div id="gds-preview">'+gdsPreview(info,s)+'</div>';
  html+='<div class="layout-fields layout-map">'+field("profile",T("工艺映射","Process map"),[["",T("手动映射","Manual mapping")],...Object.entries(presets).map(([k,v])=>[k,v.name])])+
    btn("read",T("载入映射","Load map"))+btn("write",T("保存映射","Save map"))+'</div>';
  if(presets[s.profile]?.source)html+='<details><summary>'+T("预设来源 · 折射率近似取自 1550 nm","Preset source · approximate indices at 1550 nm")+'</summary><p>'+esc(presets[s.profile].source)+'</p></details>';
  if(!s.exporting)html+='<details><summary>'+T("导入范围与限制","Import scope and limits")+'</summary><p>'+
    T("层次结构展开为平面图形，忽略文本，重叠处表中靠后的层优先。网格总计不超过 3200 万格，轮廓项目上限 216 KiB。超限时请裁剪。",
      "Hierarchy is flattened. Text is ignored. Later rows take precedence in overlaps. Crop to ≤32 million cells total and a ≤216 KiB project.")+'</p></details>';
  html+='<p>'+(s.exporting?T("新器件默认分配独立层号。相同编号的图形会合并。选用工艺表后，逐项指定对应层。","New objects start on distinct layers. Equal pairs merge. When using a process map, explicitly assign each object."):
    T("勾选要使用的层。负形在裁剪框或已选层的包围盒内取补集。λ 表示按波长查材料库。","Check layers to use. Negative polarity complements the mask inside the clip or selected bounds. λ denotes library lookup."))+'</p>';
  if(!s.exporting&&s.dimension===2)html+='<p class="warning">'+T("二维忽略高度。请使用有效折射率，工艺表中的体材料值不会自动降维。","2D ignores height. Use an effective index. Bulk indices are not automatically reduced.")+'</p>';
  return html+gdsTable(s)+gdsReport(s);
}
function gdsStatus(message="",bad=false){
  const box=$("gds-status");
  box.className=bad?"warning":"";
  box.textContent=message;
}
function gdsReady(s){
  $("gds-apply").disabled=s.busy||!gdsSupport.available||!s.rows.length||
    (s.exporting&&(config.shape[0]===1||config.shape[1]===1));
  $("gds-apply").textContent=s.exporting?
    (s.blob?T("下载 GDS","Download GDS"):T("预览导出","Preview export")):
    (s.candidate?T("载入模型","Load model"):T("检查网格","Check mesh"));
}
function gdsRender(s){
  if(s!==gdsSession)return;
  const body=$("gds-body"),scroll=body.scrollTop,table=body.querySelector(".layout-table");
  const left=table?.scrollLeft,top=table?.scrollTop;
  body.innerHTML=gdsForm(s);
  body.scrollTop=scroll;
  const next=body.querySelector(".layout-table");
  if(next){next.scrollLeft=left||0;next.scrollTop=top||0}
  for(const [id,active] of [["gds-in",!s.exporting],["gds-out",s.exporting]]){
    $(id).setAttribute("aria-pressed",active);$(id).disabled=s.busy;
  }
  gdsReady(s);
}
function gdsInvalidate(s){
  s.candidate=null;s.blob=null;
  if(s.exporting)s.inspection=null;
  s.changed=true;
  if($("gds-review"))$("gds-review").hidden=true;
  if(s.exporting&&$("gds-preview"))$("gds-preview").hidden=true;
  gdsStatus();gdsReady(s);
}
async function gdsWork(s,fn){
  if(!s||s.busy)return;
  s.busy=true;
  $("gds-body").inert=true;
  $("gds-in").disabled=$("gds-out").disabled=true;
  gdsStatus(T("正在处理版图…","Processing layout…"));gdsReady(s);
  try{
    const message=await fn();
    if(s===gdsSession)gdsStatus(message||"");
  }catch(e){
    if(s===gdsSession)gdsStatus(e instanceof SyntaxError?T("映射文件不是有效 JSON。","Invalid mapping JSON."):e.message,true);
  }finally{
    if(s===gdsSession){
      s.busy=false;$("gds-body").inert=false;
      gdsRender(s);
      if(s.candidate)$("gds-review")?.scrollIntoView({block:"nearest"});
      else if(s.blob)$("gds-preview")?.scrollIntoView({block:"nearest"});
    }
  }
}
function gdsBase64(blob){
  if(!blob.size||blob.size>gdsSupport.max_bytes)gdsError("文件为空或超过大小限制。","Empty or oversized GDS file.");
  return new Promise((resolve,reject)=>{
    const reader=new FileReader();
    reader.onload=()=>resolve(reader.result.split(",")[1]);
    reader.onerror=()=>reject(Error(T("无法读取文件。","Cannot read file.")));
    reader.readAsDataURL(blob);
  });
}
async function gdsInspect(s,file,cell){
  const data=file?await gdsBase64(file):s.data;
  if(s!==gdsSession)return;
  const info=await api("/api/gds/inspect",{data,...(cell?{cell}:{})});
  if(s!==gdsSession)return;
  if(file){s.filename=file.name;s.profile="";s.custom=null}
  s.data=data;s.inspection=info;s.cell=info.cell||"";s.cut=false;
  [s.xmin,s.ymin,s.xmax,s.ymax]=info.bbox_nm||[];
  gdsSetProfile(s,s.profile);s.changed=false;
  $("gds-body").scrollTop=0;
  return !s.cell?T("请选择顶层单元。","Choose a top cell."):T("请指定工艺或逐层设置材料。","Select a process or assign materials layer by layer.");
}
async function gdsApply(s){
  if(s.blob){
    download(s.blob,s.cell+".gds");
    return T("已导出图形。请另存工艺映射以便复用。","Layout exported. Save the process map separately to reuse it.");
  }
  if(s.candidate){
    const previous=config,version=revision;
    const ok=await confirmAction(T("替换当前模型？","Replace the open model?"),
      T("只载入版图几何和材料。当前未导出的修改将丢失。请另行设置光源、探测器和边界。历史结果保持不变。",
        "Only geometry and materials will load. Unsaved changes will be lost. Configure sources, probes and boundaries separately. Saved results are unchanged."),T("替换并载入","Replace and load"));
    if(!ok||s!==gdsSession)return;
    if(config!==previous||version!==revision||modeView.busy||meshing)
      gdsError("项目状态已改变，请重新导入。","The model changed. Reopen the layout.");
    $("gds-dialog").close();
    loadModel(s.candidate.config,true);page("model");
    toast(T("已载入 GDS。运行前请设置光源、探测器和边界。","GDS imported. Configure sources, probes and boundaries before running."));
    return;
  }
  const body=gdsPayload(s);
  if(s.exporting){
    const blob=await api("/api/gds/export",body,true);
    if(s!==gdsSession)return;
    const info=await api("/api/gds/inspect",{data:await gdsBase64(blob)});
    s.inspection=info;s.blob=blob;
    return info.cell+" · "+(blob.size/1024).toFixed(1)+" KiB · "+T("请核对实际导出图形。","Review the exported masks.");
  }
  s.candidate=await api("/api/gds/import",body);
  return T("检查完成。确认载入后才会替换项目。","Mesh checked. The project changes only after confirmation.");
}
function gdsEdit(s,el){
  const {setting,row,value:key}=el.dataset;
  const num=el.type==="number";
  let value=num?(Number.isFinite(el.valueAsNumber)?el.valueAsNumber:""):el.type==="checkbox"?el.checked:el.value;
  if(setting==="cell"&&!s.exporting){
    if(value&&value!==s.cell)return gdsWork(s,()=>gdsInspect(s,null,value));
    el.value=s.cell;return;
  }
  if(setting==="profile"){
    gdsSetProfile(s,value);s.changed=false;
    gdsStatus();gdsRender(s);return;
  }
  if(el.id==="gds-all")s.rows.forEach(r=>r.skip=r.annotation||!value);
  else if(setting)s[setting]=setting==="dimension"?Number(value):value;
  else if(row!==undefined){
    const r=s.rows[Number(row)];
    if(key==="pair"){
      const pair=gdsProfiles(s)[s.profile]?.layers.find(v=>gdsKey(v)===value);
      r.layer=pair?.layer??"";r.datatype=pair?.datatype??"";
    }else if(key==="choice"){
      r.choice=value;
      r.n=value==="custom"?r.n||1.5:fixedMedia.get(value.slice(6))??"";
      r.k=value==="custom"?r.k||0:value.startsWith("fixed:")?0:"";
    }else r[key]=key==="skip"?!value:value;
  }else return;
  gdsInvalidate(s);
  if(!num&&el.type!=="text")gdsRender(s);
  if(key==="layer"||key==="datatype"){
    const menu=el.closest("tr")?.querySelector("select");
    if(menu)menu.value=[...menu.options].some(o=>o.value===gdsKey(s.rows[row]))?gdsKey(s.rows[row]):"";
  }
}
function setupGds(capability){
  if(!capability)return;
  gdsSupport=capability;
  const dialog=$("gds-dialog"),body=$("gds-body");
  const start=exporting=>{
    const s=gdsSession=gdsInit(exporting);
    body.inert=false;body.scrollTop=0;gdsStatus();gdsRender(s);
  };
  $("gds-open").disabled=false;
  $("gds-open").onclick=()=>{
    if(modeView.busy||meshing)return toast(T("请等待当前操作结束。","Wait for the current operation."),true);
    start(false);dialog.showModal();
  };
  $("gds-in").onclick=()=>{if(gdsSession.exporting)start(false)};
  $("gds-out").onclick=()=>{if(!gdsSession.exporting)start(true)};
  $("gds-close").onclick=$("gds-cancel").onclick=()=>dialog.close();
  dialog.onclose=()=>{gdsSession=null;body.innerHTML=""};
  const files=(id,fn)=>$(id).onchange=()=>{
    const f=$(id).files[0];$(id).value="";
    const s=gdsSession;if(f)return gdsWork(s,()=>fn(s,f));
  };
  files("gds-file",gdsInspect);
  files("gds-map-file",async(s,file)=>{
    if(file.size>262144)gdsError("映射文件过大。","Mapping file is too large.");
    s.custom=gdsReadMap(JSON.parse(await file.text()));
    gdsSetProfile(s,"custom");
    return T("已按编号载入映射，请核对未匹配的层。","Loaded map. Check unmatched layer pairs.");
  });
  body.onclick=e=>{
    const panel=e.target.closest(".layout-preview"),zoom=e.target.closest("[data-zoom]")?.dataset.zoom;
    if(panel&&(zoom||e.target.closest("svg")))return gdsZoom(panel,zoom||"center",e);
    const action=e.target.closest("[data-action]")?.dataset?.action;
    if(action==="pick")$("gds-file").click();
    if(action==="read")$("gds-map-file").click();
    if(action==="write"){
      try{
        const data=gdsMapDocument(gdsSession);
        download(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}),"photfdtd-layers.json");
        gdsStatus(T("已保存工艺映射。","Saved process map."));
      }catch(err){gdsStatus(err.message,true)}
    }
  };
  body.oninput=e=>{if(["number","text"].includes(e.target.type))gdsEdit(gdsSession,e.target)};
  body.onchange=e=>{if(!["number","text"].includes(e.target.type))gdsEdit(gdsSession,e.target)};
  $("gds-apply").onclick=()=>{
    const s=gdsSession;return gdsWork(s,()=>gdsApply(s));
  };
}
