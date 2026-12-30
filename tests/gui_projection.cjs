"use strict";
// Offline unit test. Only the DOM and drawing context are stubs. The catalog,
// selection, property forms, camera, masks and Path2D vertices are production JS.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const {initial, examples, controls, previews, mesh, optics, ringMesh, analyses, replays,sections,volumes,volumeMesh,soi} = JSON.parse(fs.readFileSync(0, "utf8"));
let failOutline=false,failGrid=false;
let meshResponse=null, meshRequest;
const base = path.join(__dirname, "..", "photfdtd", "gui", "static");
const read = name => fs.readFileSync(path.join(base, name), "utf8");
const tick = () => new Promise(resolve => setImmediate(resolve));
const noop = () => {};

class Path {
  constructor(){ this.points=[];this.parts=[] }
  moveTo(x,y){ this.points.push([x,y]) }
  lineTo(x,y){ this.points.push([x,y]) }
  addPath(p){ this.points.push(...p.points);this.parts.push(p) }
  closePath(){this.closed=true}
  roundRect(){}
  arc(){}
  ellipse(){}
}
const drawing = {
  createLinearGradient:()=>({addColorStop:noop}),createRadialGradient:()=>({addColorStop:noop}),
  setTransform:noop, clearRect:noop, save:noop, restore:noop, setLineDash:noop,
  translate:noop, rotate:noop, stroke:noop, fill:noop, fillText:noop,
  measureText:s=>({width:s.length*8})
};
const nodes = new Map();
for(const [,id] of read("index.html").matchAll(/ id="([^"]+)"/g)){
  nodes.set(id, {
    id, style:{}, value:"", classList:{toggle:noop}, setAttribute:noop, addEventListener:noop,
    querySelector:()=>({scrollIntoView:noop}), querySelectorAll:()=>[], getContext:()=>drawing,
    showModal:noop, close:noop, focus:noop
  });
}
for(const id of ["estimate","pml_nm","duration_fs","cell-count","pml-actual","time-actual","time-delta","mesh-report"]){
  nodes.set(id,{});
}
const width=1120,height=640;
const sceneEvents={};
Object.assign(nodes.get("scene"),{clientWidth:width,clientHeight:height,setPointerCapture:noop,
  addEventListener:(type,handler)=>{sceneEvents[type]=handler}});
const context = vm.createContext({
  document:{
    documentElement:{}, getElementById:id=>nodes.get(id), querySelectorAll:()=>[],
    createTreeWalker:()=>({nextNode:()=>false}), addEventListener:noop, createElement:()=>({})
  },
  window:{devicePixelRatio:1}, NodeFilter:{}, Path2D:Path, ResizeObserver:class{observe(){}},
  requestAnimationFrame:()=>1, clearTimeout:noop, setTimeout:noop, URLSearchParams,Blob,structuredClone,
  async fetch(url,params){
    if(url.includes("?dimension=")){
      const [base,dimension]=url.split("?dimension=");
      const kind=base.split("/").at(-1);
      if(soi?.[kind]){
        const spacing=new URLSearchParams(url.split("?")[1]).get("spacing_nm")||"20";
        return {ok:true,json:async()=>structuredClone(soi[kind][spacing])};
      }
      const doc=(dimension==="3"?volumes:base.startsWith("/api/controls/")?controls:examples)[kind];
      assert.ok(doc,url);
      return {ok:true,json:async()=>structuredClone(doc)};
    }
    if(url==="/api/analysis"){
      const {kind}=JSON.parse(params.body);
      const defaults={rt:{reflection:0,transmission:1},ports:{input:1,outputs:[0],directions:[1]},
        focus:{plane:0,axis_y:64,exit_x:160,focus_nm:1500}};
      return {ok:true,json:async()=>({kind,...defaults[kind]})};
    }
    if(url==="/api/analysis/input"){
      return {ok:true,json:async()=>({detector:{name:"Input mode",type:"line",position:[38,22,0],size:[1,84,1],component:"Ey"}})};
    }
    if(url.startsWith("/api/preview")){
      const grid=url.endsWith("?mesh=1");
      if(grid?failGrid:failOutline)return {ok:false,status:400,json:async()=>({error:"invalid preview"})};
      return {ok:true,json:async()=>grid?ringMesh:previews.ring};
    }
    if(url==="/api/remesh"){
      meshRequest=JSON.parse(params.body);
      if(!meshResponse)return {ok:false,status:400,json:async()=>({error:"PML 越界",error_en:"PML outside grid"})};
      return {ok:true,json:async()=>structuredClone(meshResponse)};
    }
    const routes={
      "/api/config":initial, "/api/materials":[], "/api/jobs":{jobs:[]},
      "/api/validate":meshResponse||{estimated_mib:5,output_mib:1}
    };
    const payload=url.startsWith("/api/materials?")?
      {supported:true,n:3.47,k:0,wavelength_nm:1550,has_k:true}:
      routes[url]||(url.startsWith("/api/controls/")?controls:examples)[url.split("/").at(-1)];
    assert.ok(payload,url);
    return {ok:true,json:async()=>structuredClone(payload)};
  }
});
const run = code => vm.runInContext(code,context);
for(const [,file] of read("index.html").matchAll(/<script defer src="\/([\w-]+\.js)"><\/script>/g))run(read(file));

function projection(kind,c){
  const [object,...leads]=c.objects, [nx,ny]=c.shape, [lx,ly]=object.size;
  const data=previews[kind], graph=run("graph");
  assert.deepEqual(data.shape,object.size);
  const faces=run("maskFaces")(data);
  graph.meshes.set(object,{faces,outlines:data.outlines});

  // Reconstruct every occupied cell from merged upper faces, not from a
  // bounding box. Adjacent and overlapping intervals use half-open ranges.
  const expected=new Uint8Array(lx*ly), actual=new Uint8Array(lx*ly);
  for(const [x,y,,,id] of data.runs)expected[x*ly+y]=id;
  for(const {vertices:v,id,side} of faces){
    if(side!==5)continue;
    for(let i=Math.round(v[0][0]*lx);i<Math.round(v[2][0]*lx);i++)
      for(let j=Math.round(v[0][1]*ly);j<Math.round(v[2][1]*ly);j++)actual[i*ly+j]=id;
  }
  assert.deepEqual(actual,expected);
  for(const x of [0,lx]){
    const mask=[],design=[],connected=[];
    for(let j=0;j<ly;j++){
      if(actual[(x===0?0:lx-1)*ly+j])mask.push(j);
      if(data.outlines.some(poly=>{
        const y=poly.filter(pt=>pt[0]===x).map(pt=>pt[1]);
        return y[0]<=j+.5&&j+.5<y.at(-1);
      }))design.push(j);
    }
    for(const lead of leads){
      const edge=lead.start[0]+(x?0:lead.size[0]);
      if(edge===object.start[0]+x){
        for(let j=0;j<lead.size[1];j++)connected.push(lead.start[1]+j-object.start[1]);
      }
    }
    assert.ok(mask.length);
    assert.deepEqual(mask,connected.sort((a,b)=>a-b));
    assert.deepEqual(design,mask);
  }
  for(const display of ["outline","cells"]){
    graph.display=display;
    graph.view("XY");
    const scale=Math.min((width-155)/nx,(height-158)/ny);
    for(const zoom of [1,2.75]){
      if(zoom!==1)graph.zoomBy(zoom);
      graph.render();
      const lines=graph.targets.filter(t=>t.stroke);
      const signals=[...c.sources,...c.detectors];
      assert.equal(lines.length,signals.length);
      for(const [i,item] of signals.entries()){
        const points=lines[i].path.points;
        assert.equal(points.length,2);
        for(const [end,[x,y]] of points.entries()){
          const index=[(x-width/2)/(scale*zoom)+nx/2-.5,(height*.51-y)/(scale*zoom)+ny/2-.5];
          for(let axis=0;axis<2;axis++){
            const target=item.position[axis]+end*(item.size[axis]-1);
            assert.ok(Math.abs(index[axis]-target)<1e-7,
                      [kind,item.name,display,zoom,axis,index[axis],target].join(" "));
          }
        }
      }
    }
  }
}

async function ringProjection(c){
  const [body,...leads]=c.objects;
  const graph=run("graph"),[nx,ny]=c.shape;
  const [lx,ly]=body.size,[x0,y0]=body.start;
  const {port_cells:w,gap_cells:g}=body.params;
  assert.deepEqual(previews.ring.runs,ringMesh.runs);
  assert.equal(previews.ring.outlines.length,4);
  assert.equal(ringMesh.outlines,undefined);
  const expected=new Uint8Array(nx*ny);
  for(const [i,j] of ringMesh.runs)expected[(x0+i)*ny+y0+j]=1;
  for(const lead of leads)for(let i=0;i<lead.size[0];i++){
    const j=(lead.start[0]+i)*ny+lead.start[1];
    expected.fill(1,j,j+lead.size[1]);
  }
  graph.view("XY");
  const load=async()=>{
    const entry=graph.meshes.get(body);
    if(!entry.faces&&!entry.error)await graph.loadPreview(body,entry);
    graph.render();
  };
  await load();
  const capture={};
  for(const display of ["outline","cells"]){
    nodes.get("display").onclick({target:{closest:()=>({dataset:{display}})}});
    graph.render();
    const parts=graph.targets.filter(t=>t.list==="objects"&&t.path.parts.length)
      .flatMap(t=>t.path.parts);
    assert.ok(parts.every(p=>p.closed));
    assert.equal(parts.length===8,display==="outline");
    const scale=Math.min((width-155)/nx,(height-158)/ny);
    const polygons=parts.map(p=>p.points.map(([x,y])=>
      [(x-width/2)/scale+nx/2,(height*.51-y)/scale+ny/2]));
    // Scan every physical column in viewport paths, including both leads.
    const actual=new Uint8Array(nx*ny);
    for(let i=0;i<nx;i++){
      for(const polygon of polygons){
        const ys=[];
        let [a,b]=polygon.at(-1);
        for(const [x,y] of polygon){
          if((a>i+.5+1e-9)!==(x>i+.5+1e-9))ys.push(b+(y-b)*(i+.5-a)/(x-a));
          a=x;b=y;
        }
        ys.sort((a,b)=>a-b);
        for(let j=0;j<ys.length;j+=2){
          // The racetrack includes the inner arc on both sides. Exact
          // half-cell ties use (low,high] below the center line.
          const tie=display==="outline"&&ys[j+1]<=y0+ly/2+1e-8?1e-7:-1e-7;
          actual.fill(1,i*ny+Math.ceil(ys[j]-.5+tie),i*ny+Math.ceil(ys[j+1]-.5+tie));
        }
      }
      for(const y of [y0,y0+ly-w]){
        assert.equal(actual.slice(i*ny+y,i*ny+y+w).reduce((a,b)=>a+b),w);
      }
    }
    const mid=(x0+Math.floor(lx/2))*ny+y0;
    for(let j=0;j<g;j++){
      assert.equal(actual[mid+w+j],0);
      assert.equal(actual[mid+ly-w-1-j],0);
    }
    assert.equal(actual[mid+w+g],1);
    assert.equal(actual[mid+ly-w-1-g],1);
    const diff=actual.findIndex((v,i)=>v!==expected[i]);
    assert.equal(diff,-1,display+" mask differs at "+Math.floor(diff/ny)+","+diff%ny);
    capture[display]=polygons;
  }
  if(process.argv.includes("--ring-projection"))console.log(JSON.stringify({capture,config:c}));
  graph.display="outline";
  const reset=()=>{graph.meshes.delete(body);graph.set(c,{list:"objects",index:0})};
  failOutline=true;reset();await load();
  assert.ok(graph.meshes.get(body).fallback);
  assert.equal(nodes.get("display").hidden,true);
  assert.match(nodes.get("preview-note").textContent,/网格/);
  failGrid=true;reset();await load();
  assert.match(nodes.get("preview-note").textContent,/失败/);
  assert.equal(graph.targets.filter(t=>t.list==="objects").length,0);
  failOutline=failGrid=false;
  nodes.get("preview-note").onclick();await load();
  assert.equal(nodes.get("preview-note").hidden,true);
  assert.equal(nodes.get("display").hidden,false);
}

function sourceAxes(){
  // Each of the six directed axis pairings has two allowed polarizations.
  const geometry=run("sourceGeometry");
  for(const axis of [0,1,2]){
    for(const transverse of [0,1,2]){
      if(axis===transverse)continue;
      const normal=3-axis-transverse;
      const shape=[31,33,35],size=[1,1,1];
      shape[normal]=1;size[transverse]=11;
      const item={type:"line",profile:"mode",size,polarization:"xyz"[transverse]};
      const g=geometry(item,shape);
      assert.equal(g.mode,true);
      assert.equal(g.propagation,axis);
      assert.deepEqual([...g.allowed],[transverse,normal]);
      size[transverse]=2;
      assert.equal(geometry(item,shape).mode,false);
    }
    const size=[9,11,13];size[axis]=1;
    const g=geometry({type:"plane",size},[31,33,35]);
    assert.equal(g.mode,false);
    assert.equal(g.propagation,axis);
    assert.deepEqual([...g.allowed],[0,1,2].filter(i=>i!==axis));
    const plane={type:"plane",size,position:[9,9,9],profile:"mode"};
    const vector=geometry(plane,[31,33,35],5);
    assert.equal(vector.mode,true);
    assert.equal(vector.propagation,axis);
    assert.deepEqual([...vector.allowed],[0,1,2].filter(i=>i!==axis));
    plane.position[axis]=5;
    assert.equal(geometry(plane,[31,33,35],5).mode,false);
    plane.position[axis]=9;
    plane.size[(axis+1)%3]=2;
    assert.equal(geometry(plane,[31,33,35],5).mode,false);
    plane.size=[129,129,129];plane.size[axis]=1;
    assert.equal(geometry(plane,[180,180,180],5).mode,false);
  }
}

function planarViews(){
  const graph=run("graph");
  for(const normal of [0,1,2]){
    const [u,v]=[0,1,2].filter(i=>i!==normal);
    const shape=[75,75,75],size=[1,1,1],position=[0,0,0];
    shape[normal]=1;
    size[v]=21;
    position[u]=20;
    position[v]=11;
    const object={name:"Guide",type:"box",n:2.4,size:shape,start:[0,0,0]};
    const probe={name:"D1",type:"line",size,position};
    const c={shape,name:"Section",spacing_nm:25,objects:[object],sources:[],detectors:[probe]};
    graph.set(c,{list:"objects",index:0});
    assert.equal(graph.flatView,["YZ","XZ","XY"][normal]);
    graph.view(graph.flatView);
    graph.render();
    const line=graph.targets.find(item=>item.stroke);
    const [a,b]=line.path.points;
    assert.ok(Math.abs(a[0]-b[0])<1e-7);
    assert.ok(a[1]>b[1]);
    assert.match(graph.coordinates(...a),/\[20, 11\]/);
    assert.match(graph.coordinates(...b),/\[20, 31\]/);
    assert.doesNotMatch(line.description,/undefined/);
  }
}

function coordinateReadout(){
  const graph=run("graph"),tip=nodes.get("hover"),canvas=nodes.get("scene");
  const original={select:graph.select,pml:graph.flags.pml,locale:run("locale")};
  let selected,hitPath;
  const pointer=(name,x,y,extra={})=>sceneEvents[name]({offsetX:x,offsetY:y,button:0,preventDefault:noop,...extra});
  const move=(x,y)=>pointer("pointermove",x,y);
  Object.assign(drawing,{getTransform:()=>({a:2}),isPointInPath:p=>p===hitPath,isPointInStroke:p=>p===hitPath});
  Object.assign(tip,{offsetWidth:220,offsetHeight:65});
  graph.select=(list,index)=>selected=[list,index];
  try{
    for(const planar of [true,false])for(const view of ["XY","XZ","YZ"]){
      run(planar?'locale="zh"':'locale="en"');
      const [u,v]=[...view].map(n=>"XYZ".indexOf(n)),normal=3-u-v;
      const shape=[36,36,36];shape[u]=64;shape[v]=40;
      if(planar)shape[normal]=1;
      const center=shape.map(n=>n>>1),size=shape.map(n=>n===1?1:6);
      const c={shape,spacing_nm:25,pml:3,
        objects:[{name:"Core",type:"box",n:2,start:center,size}],
        sources:[{name:"S1",type:"point",position:center,polarization:"y",wavelength_nm:1550,waveform:"continuous"}],
        detectors:[{name:"Probe",type:"point",position:center}]};
      graph.set(c,{list:"objects",index:0});
      graph.flags.pml=true;graph.view(view);graph.render();
      const scale=Math.min((width-155)/64,(height-158)/40);
      const ox=width/2,oy=height*.51;
      const at=(i,j)=>move(ox+(i-32)*scale,oy-(j-20)*scale);
      const assertTip=(i,j)=>{
        assert.equal(tip.hidden,false);
        assert.ok(tip.textContent.startsWith(view[0]+" = "+i*25+" nm · "+view[1]+" = "+j*25+" nm"),tip.textContent);
      };
      for(const [i,j] of [[0,0],[1,1],[7.25,10.5],[7.75,10.5],[32,20],[64,40]]){
        at(i,j);assertTip(i,j);
        assert.ok(parseFloat(tip.style.left)+tip.offsetWidth<=width);
        assert.ok(parseFloat(tip.style.top)+tip.offsetHeight<=height);
      }
      assert.match(tip.textContent,/\[63, 39\]/);
      at(64.1,40);assert.ok(tip.hidden);
      for(const list of ["objects","sources","detectors"]){
        const target=graph.targets.find(t=>t.list===list);
        hitPath=target.path;
        at(32,20);assertTip(32,20);assert.ok(tip.textContent.includes(target.description));
        assert.equal(canvas.style.cursor,"pointer");
        pointer("pointerdown",ox,oy);pointer("pointerup",ox,oy);
        assert.deepEqual(selected,[list,0]);
      }
      hitPath=graph.targets.at(-1).path;
      at(29,17);assertTip(29,17);
      at(-1,18);assert.equal(tip.textContent,graph.targets.at(-1).description);
      hitPath=null;at(32,20);assertTip(32,20);assert.equal(canvas.style.cursor,"grab");
      pointer("pointerdown",ox,oy,{shiftKey:true});move(ox+37,oy-12);graph.render();
      assertTip(32,20);pointer("pointerup",ox+37,oy-12);
      pointer("wheel",ox+37+scale,oy-12,{deltaY:-310});graph.render();
      assertTip(33,20);
      graph.view("3D");graph.render();move(ox,oy);
      if(planar)assertTip(32,20);else assert.ok(tip.hidden);
      pointer("pointerleave",ox,oy);graph.render();assert.ok(tip.hidden);
    }
  }finally{
    graph.select=original.select;graph.flags.pml=original.pml;
    run('locale="'+original.locale+'"');
  }
}
function pmlChecks(){
  const issue=run("sensorIssue"),domain=run("gridIssue");
  context.savedProject=run("config");
  run("selection={list:'domain',index:0};nm=false");
  for(const pml of [0,3]){
    for(const singleton of [-1,0,1,2]){
      const shape=[19,23,25];
      if(singleton>=0)shape[singleton]=1;
      const c={shape,pml,objects:[],sources:[],detectors:[],spacing_nm:25};
      context.candidate=c;
      run("config=candidate");
      const active=[0,1,2].filter(i=>i!==singleton);
      for(const [list,types] of [["sources",["point","line","plane","soft"]],
                                  ["detectors",["point","line","block","current"]]]){
        for(const type of types){
          if(type==="plane"&&singleton>=0){
            assert.throws(()=>run("newSensor")(list,type),/2D|二维/);
            continue;
          }
          const created=run("newSensor")(list,type);
          assert.equal(issue(created,c),"");
          const support=Number(type==="soft"||type==="current");
          for(const i of active){
            const upstream=Number(type==="plane"&&created.size?.[i]===1);
            const low=pml+support+upstream,high=shape[i]-pml-(created.size?.[i]??1);
            const original=created.position[i];
            for(const ok of [low,high]){
              created.position[i]=ok;
              assert.equal(issue(created,c),"");
            }
            for(const bad of [low-1,high+1]){
              created.position[i]=bad;
              assert.match(issue(created,c),/PML/);
            }
            created.position[i]=original;
          }
        }
      }
      const full={
        type:"block",name:"Full",
        position:shape.map(n=>n===1?0:pml),
        size:shape.map(n=>n===1?1:n-2*pml)
      };
      assert.equal(issue(full,c),"");
      for(let i=0;i<3;i++){
        full.size[i]++;
        assert.match(issue(full,c),/PML/);
        full.size[i]--;
      }
      c.detectors=[full];
      assert.equal(run("pmlLimit()"),pml);
      assert.match(domain({...c,pml:pml+1}),/PML/);
      for(const n of active){
        const mode={...full,type:singleton<0?"plane":"line",profile:"mode",direction:singleton<0?0:1,
          size:[...full.size],position:[...full.position]};
        mode.size[n]=1;
        for(const ok of [pml+1,shape[n]-pml-2]){
          mode.position[n]=ok;
          assert.equal(issue(mode,c),"");
        }
        for(const bad of [pml,shape[n]-pml-1]){
          mode.position[n]=bad;
          assert.match(issue(mode,c),/PML/);
          if(singleton>=0)assert.equal(issue({...mode,direction:0},c),"");
        }
      }
    }
  }
  context.candidate={shape:[7,17,1],pml:3,objects:[],sources:[],detectors:[]};
  run("config=candidate");
  assert.throws(()=>run('newSensor("detectors","current")'),/PML/);
  assert.throws(()=>run('newSensor("sources","soft")'),/PML/);
  assert.equal(issue(run('newSensor("sources","point")')),"");
  run("config=savedProject");
}

function rejectedChanges(){
  const before=run("JSON.stringify(config)");
  const edit=(field,axis,value)=>{
    context.change={dataset:{field,axis},valueAsNumber:value,type:"number",closest:()=>field==="pml"};
    run("fieldChanged({target:change})");
    assert.equal(run("JSON.stringify(config)"),before);
    assert.match(nodes.get("message").textContent,/PML/);
  };
  for(const language of ["en","zh"]){
    context.language=language;
    run("locale=language;nm=false;select('sources',0)");
    edit("position","0",run("config.pml"));
    assert.ok(nodes.get("fields").innerHTML.includes(language==="en"?"Valid starts":"有效起点"));
    assert.match(run("gridIssue({...config,pml:config.sources[0].position[0]})"),/PML/);
    run("select('domain',0)");
    edit("shape","0",run("config.shape[0]-20"));
    run("nm=true;select('detectors',0)");
    edit("size","1",run("config.shape[1]*config.spacing_nm"));
    assert.match(nodes.get("message").textContent,/nm/);
  }
  run("locale='en';nm=false;select('sources',0)");
  nodes.get("message").textContent=undefined;
}

function ribSlices(){
  const graph=run("graph"),fill=drawing.fill;
  const saved=run("({report,chart,locale})"),pml=graph.flags.pml;
  let band,order;
  drawing.fill=function(path,rule){
    if(this.fillStyle==="#41587633"){
      assert.equal(rule,"evenodd");
      band=path;order.push("pml");
    }else if(typeof this.fillStyle==="object"&&path.points.length===4)order.push("solid");
  };
  try{
    for(const lang of ["en","zh"])for(const spacing of [10,20]){
      const c=structuredClone(soi.soi_rib[spacing]);
      context.rib=c;
      run(`locale="${lang}";report={config:rib,shape:rib.shape,spacing_nm:rib.spacing_nm,components:["Ey"],detectors:rib.detectors};initialChart("xy")`);
      const idx=c.detectors[0].position[2];
      assert.equal(run("chart.index"),idx);
      assert.equal(run("sliceInfo().position"),"z = "+idx*spacing/1000+" µm");
      assert.match(run("sliceControls()"),lang==="en"?/Default probe slice/:/默认探测器层/);
      assert.ok(run("sliceInfo().context").includes("[0.24, 3.12) µm"));
      assert.ok(run("pmlRanges(rib)").includes("[0.24, 3.12) µm"));
      assert.equal(run('defaultSlice("yz")'),2360/spacing);
      assert.equal(run('defaultSlice("xz")'),1000/spacing);
      const n=c.shape[2],pad=c.pml;
      for(const k of [0,pad-1,pad,n/2,n-pad-1,n-pad,n-1]){
        const info=run("chart.index="+k+";sliceInfo()");
        assert.equal(info.inPml,k<pad||k>=n-pad);
        if(k===n/2)assert.equal(info.position,"z = 1.68 µm");
      }
      c.detectors.push({...c.detectors[0],position:[c.detectors[0].position[0],13,idx-1]});
      assert.equal(run('defaultSlice("xy")'),n/2);
      c.detectors.pop();
      graph.flags.pml=true;
      graph.set(c,{list:"objects",index:0});
      for(const view of ["YZ","XZ","XY","3D"]){
        band=null;order=[];
        graph.view(view);graph.render();
        assert.ok(order.indexOf("solid")>=0&&order.lastIndexOf("solid")<order.indexOf("pml"));
        assert.ok(nodes.get("model-kind").title.includes("Z [0.24, 3.12) µm"));
        if(view==="3D")assert.equal(band.parts.length,6);
        else{
          const [outer,inner]=band.parts;
          const span=(path,a)=>Math.max(...path.points.map(p=>p[a]))-Math.min(...path.points.map(p=>p[a]));
          for(const [axis,name] of [...view].entries()){
            assert.ok(Math.abs(span(inner,axis)/span(outer,axis)-(1-2*pad/c.shape["XYZ".indexOf(name)]))<1e-8);
          }
        }
      }
      graph.flags.pml=false;band=null;graph.render();
      assert.equal(band,null);
    }
  }finally{
    context.ribState=saved;run("({report,chart,locale}=ribState)");
    drawing.fill=fill;graph.flags.pml=pml;
  }
}
async function slicePage(){
  const out=nodes.get("output"),timers=new Set(),requests=[],images=[];
  const saved={fetch:context.fetch,setTimeout:context.setTimeout,clearTimeout:context.clearTimeout,
    URL:context.URL,Image:context.Image};
  const state=run("({report,chart,shownId,locale,figureUrl})");
  const field=id=>({id,dataset:{field:"index"},setAttribute(k,v){this[k]=v}});
  const range=field("slice-range"),number=field("index"),readout={};
  const frame={dataset:{},classList:{remove:noop,contains:()=>false},setAttribute:noop,
    querySelector:()=>null,replaceChildren:img=>images.push(img.src)};
  for(const [k,v] of Object.entries({"slice-range":range,index:number,"slice-position":readout,figure:frame}))nodes.set(k,v);
  context.fetch=url=>new Promise(resolve=>requests.push({url,finish:()=>resolve({ok:true,blob:async()=>url})}));
  context.URL={revokeObjectURL:noop,createObjectURL:url=>url};
  context.Image=class{setAttribute(){}};
  context.setTimeout=fn=>{timers.add(fn);return fn};
  context.clearTimeout=fn=>timers.delete(fn);
  const flush=()=>{for(const fn of timers){timers.delete(fn);fn()}};
  const move=(node,v)=>{node.value=String(v);out.oninput({target:node})};
  const params=url=>new URL(url,"http://localhost").searchParams;
  const select=plane=>out.onchange({target:{dataset:{field:"plane"},value:plane}});
  try{
    run('shownId="saved";report={shape:[11,7,9],spacing_nm:25,components:["Ey"],detectors:[],config:{sources:[{polarization:"y"}]}}');
    for(const lang of ["en","zh"]){
      run(`locale="${lang}";initialChart("xy");controls()`);
      for(const [plane,axis,max] of [["xy","Z",8],["xz","Y",6],["yz","X",10]]){
        select(plane);
        assert.match(out.innerHTML,/id="slice-range" type="range"/);
        assert.ok(out.innerHTML.includes(axis+(lang==="zh"?" 格点":" index")));
        const bounds=`min="0" max="${max}" step="1" value="${max/2}"`;
        assert.equal(out.innerHTML.split(bounds).length,3);
        requests.at(-1).finish();await tick();
        const count=requests.length;
        for(let i=0;i<=max;i++)move(range,i);
        out.onchange({target:range});
        assert.equal(requests.length,count);
        assert.equal(timers.size,1);
        assert.equal(number.value,max);
        assert.equal(readout.textContent,axis.toLowerCase()+" = "+max*25/1000+" µm");
        assert.ok(range["aria-valuetext"].endsWith(readout.textContent));
        flush();
        assert.equal(requests.length,count+1);
        const last=images.length;
        move(number,0);flush();
        assert.equal(range.value,0);
        assert.equal(requests.length,count+1);
        requests.at(-1).finish();await tick();
        assert.equal(images.length,last); // superseded response
        assert.equal(requests.length,count+2);
        requests.at(-1).finish();await tick();
        assert.equal(params(images.at(-1)).get("index"),"0");
        for(const fmt of ["svg","png","pdf","csv"]){
          const url=run("resultPath")(fmt,true);
          assert.ok(url.includes("/saved/"));
          assert.equal(params(url).get("index"),"0");
          assert.equal(params(url).get("plane"),plane);
        }
        for(const bad of ["","1.5","-1",String(max+1)]){
          move(number,bad);out.onchange({target:number});assert.equal(number.value,0);
        }
        flush();
        assert.equal(requests.length,count+2);
      }
    }
    move(range,1);
    const count=requests.length;
    run('outputMessage("Loading","");shownId="new";report.shape=[9,9,1];initialChart("xy");controls()');
    flush();assert.equal(requests.length,count);
    assert.doesNotMatch(out.innerHTML,/slice-range|id="index"|id="plane"/);
    run('report.shape=[9,9,9];chart.kind="trace";controls()');
    assert.doesNotMatch(out.innerHTML,/slice-range/);
  }finally{
    for(const key of ["slice-range","index","slice-position","figure"])nodes.delete(key);
    Object.assign(context,saved,{sliceState:state});
    run("invalidatePlot();({report,chart,shownId,locale,figureUrl}=sliceState)");
  }
}
function resultChannels(){
  const fields=["Ex","Ey","Ez","Hx","Hy","Hz","|E|","|H|"];
  const detectors=[
    {name:"D1",component:"Ey",components:fields},
    {name:"D2",component:"I",components:[...fields,"I"]},
    {name:"Old",component:"Hz"}
  ];
  const report={components:fields,detectors,shape:[80,53,1],config:examples.sbend};
  run("report="+JSON.stringify(report));
  assert.equal(run("sourceComponent()"),"Ey");
  for(const kind of ["field","trace","spectrum"]){
    const channels=kind==="field"?fields:[...fields,"I"];
    for(const value of channels){
      run("Object.assign(chart,"+JSON.stringify({kind,detector:1,component:value})+");controls()");
      const output=nodes.get("output").innerHTML;
      assert.ok(output.includes('value="'+value+'" selected'));
      for(const format of ["svg","png","csv"]){
        const query=new URL(run("resultPath("+JSON.stringify(format)+",true)"),"http://localhost").searchParams;
        assert.equal(query.get("component"),value);
        assert.equal(query.get("kind"),kind);
        assert.equal(query.get("detector"),"1");
        assert.equal(query.get("scale"),kind==="field"&&format!=="csv"?"linear":null);
      }
    }
  }
  run('chart.kind="field";controls();$("output").onchange({target:{dataset:{field:"scale"},value:"asinh"}})');
  assert.match(run('resultPath("svg")'),/scale=asinh/);
  assert.doesNotMatch(run('resultPath("csv",true)'),/scale=/);
  run('chart.kind="trace"');
  // A legacy trace only has its recorded component, even when switching
  // from a modern current or magnitude chart.
  run("chart.detector=2;controls()");
  assert.equal(run("chart.component"),"Hz");
  assert.doesNotMatch(nodes.get("output").innerHTML,/value="Ex"/);
  run("chart.kind='field';controls()");
  assert.match(nodes.get("output").innerHTML,/value="Ex"/);
  assert.doesNotMatch(nodes.get("output").innerHTML,/value="I"/);
  // A stored Ez default must not hide the Ey signal on a straight output.
  run('chart.kind="trace";chart.detector=0;report.detectors[0].component="Ez";initialChannel()');
  assert.equal(run("chart.component"),"Ey");
  run('report.detectors[0].size=[11,1,1];report.detectors[0].component="Ex";initialChannel()');
  assert.equal(run("chart.component"),"Ex");
  run('$("output").onchange({target:{dataset:{field:"component"},value:"Hz"}});initialChannel()');
  assert.equal(run("chart.component"),"Hz");
  run('chart.kind="field";initialChannel()');
  assert.equal(run("chart.component"),"Hz");
  run("chosenComponent=null");
  run('report.detectors=[{component:"Hz"}]');
  assert.equal(run("sourceComponent()"),"Hz");
  for(const kind of ["tff","grating","ring","fwg"]){
    for(const waveform of ["continuous","gaussian"]){
      const actual=optics?.[kind+"_"+waveform]||optics?.[kind];
      context.opticalReport=actual?.optics?.waveform===waveform?actual:
        {...report,optics:{kind,waveform,center_nm:1550}};
      run('report=opticalReport;chart.kind="optics";locale="zh";controls()');
      assert.match(nodes.get("output").innerHTML,kind==="ring"?/入射导模功率/:
        kind==="fwg"?/轴上峰值/:/参考入射功率/);
      run('locale="en";controls()');
      if(context.opticalReport===actual){
        const summary=run("opticsSummary(report.optics)");
        assert.match(summary,/nm/);
        assert.doesNotMatch(summary,/NaN|undefined/);
        if(kind!=="fwg")assert.match(summary,/%/);
      }
      const output=nodes.get("output").innerHTML;
      assert.match(output,/data-kind="optics"/);
      assert.doesNotMatch(output,/data-field="(component|detector)"|data-port=/);
      if(kind==="ring")assert.match(output,/Through T/);
      else if(kind==="fwg")assert.match(output,/Ey/);
      else assert.match(output,/R and T/);
      for(const f of ["svg","csv","pdf"]){
        const url=new URL(run("resultPath")(f,true),"http://localhost");
        assert.equal(url.searchParams.get("kind"),"optics");
        assert.equal(url.searchParams.get("component"),null);
        assert.equal(url.searchParams.get("format"),f);
      }
      run('chart.kind="spectrum";chart.detector=0;controls()');
      assert.match(nodes.get("output").innerHTML,/Hann/);
    }
  }
}

// Exercise real click handlers. Mock only HTTP and native dialog lifetime.
async function lowMemory(button,route,action){
  const previous=context.fetch, requests=[];
  const dialog=nodes.get("memory-check");
  let opens=0;
  dialog.showModal=()=>{opens++;dialog.open=true};
  dialog.close=value=>{if(dialog.open){dialog.open=false;dialog.returnValue=value;dialog.onclose()}};
  context.fetch=async(url,options)=>{
    if(url!==route||!options?.body)return previous(url,options);
    const body=JSON.parse(options.body);
    requests.push(body);
    if(requests.length===1){
      if(action==="busy")return {ok:false,status:409,json:async()=>({error:"Busy"})};
      return {ok:false,status:409,json:async()=>({
        code:"memory_confirmation",error:"RAM",confirmation:{
          token:"abc12345".repeat(4),estimated_mib:900,reserve_mib:550,
          recommended_mib:1450,available_mib:1000,expires_in_s:60,pause_mib:760,minimum_mib:890}
      })};
    }
    assert.equal(requests.length,2);
    assert.deepEqual(body,{config:requests[0],memory_confirmation:"abc12345".repeat(4)});
    if(action==="expired")return {ok:false,status:409,json:async()=>({code:"memory_confirmation_invalid",error:"Expired"})};
    if(route==="/api/run")return {ok:true,json:async()=>({id:"x",step:0,steps:100,status:"queued",elapsed_s:0})};
    return previous(url,{...options,body:JSON.stringify(body.config)});
  };
  try{
    const result=button.onclick();
    await tick();
    assert.equal(requests.length,1);
    assert.equal(opens,action==="busy"?0:1);
    if(action!=="busy"){
      assert.match(nodes.get("memory-title").textContent,run("locale")==="zh"?/可用内存/:/Available RAM/);
      assert.match(nodes.get("memory-warning").textContent,run("locale")==="zh"?/暂停/:/pause/);
      assert.match(nodes.get("memory-protection").textContent,/760 MiB.*890 MiB.*60/);
      for(const text of ["900 MiB","550 MiB","1,450 MiB","1,000 MiB","450 MiB"])
        assert.ok(nodes.get("memory-budget").innerHTML.includes(text));
      if(route==="/api/run"){
        await button.onclick();
        assert.equal(requests.length,1);
      }
      if(action==="stale")run("revision++");
      if(action==="cancel")nodes.get("memory-cancel").onclick();
      else{
        nodes.get("memory-accept").onclick();
        nodes.get("memory-accept").onclick();
      }
    }
    await result;
    assert.equal(opens,action==="busy"?0:1);
    assert.equal(requests.length,["expired","start"].includes(action)?2:1);
    assert.equal(run("pending"),false);
  }finally{
    context.fetch=previous;
    dialog.showModal=dialog.close=noop;
  }
}
async function memoryPage(){
  const button=nodes.get("run");
  nodes.get("results").hidden=true;
  for(const action of ["busy","cancel","stale","expired","start"]){
    run(action==="cancel"?"locale='zh'":"locale='en'");
    await lowMemory(button,"/api/run",action);
    assert.equal(button.disabled,false);
    assert.equal(run("!!inProgress(job)"),action==="start");
  }
  run("job=undefined;shownId=undefined;locale='zh';runButton()");
}
async function navigation(){
  const saved=run("JSON.stringify(config)");
  const html=read("index.html");
  assert.doesNotMatch(html,/pcf|光纤本征模|Fiber modes/i);
  assert.deepEqual([...html.matchAll(/id="([\w-]+)-tab"/g)].map(m=>m[1]),["model","results"]);
  assert.ok(nodes.has("mode-run"));
  assert.match(html,/id="run-heading"[^>]*>\s*<h2 id="run-name"><\/h2>\s*<button id="restore"/);
  assert.ok(html.indexOf('id="restore"')<html.indexOf('id="analysis-bar"'));
  const fetch=context.fetch,confirm=run("confirmAction"),button=nodes.get("restore");
  context.fetch=(url,opts)=>url.endsWith("/config")?
    {ok:true,json:async()=>({...JSON.parse(saved),name:url.split("/")[3]})}:fetch(url,opts);
  for(const lang of ["zh","en"]){
    run(`locale="${lang}"`);
    nodes.get("results-tab").onclick();await tick();
    assert.equal(nodes.get("results").hidden,false);
    assert.equal(nodes.get("model").hidden,true);
    assert.equal(nodes.get("run-heading").hidden,true);
    run('historyList=[{id:"a",name:"First",status:"failed"},{id:"b",name:"Second",status:"cancelled"}]');
    await run('openResult("a")');
    assert.equal(nodes.get("run-heading").hidden,false);
    assert.equal(nodes.get("run-name").textContent,"First");
    assert.doesNotMatch(nodes.get("details").innerHTML,/id="restore"/);
    const stale=button.onclick();
    await run('openResult("b")');await stale;
    assert.equal(nodes.get("run-name").textContent,"Second");
    assert.equal(run("JSON.stringify(config)"),saved);
    run("dirty=true;confirmAction=async()=>false");
    await button.onclick();
    assert.equal(run("JSON.stringify(config)"),saved);
    run("confirmAction=async()=>true");
    await button.onclick();await tick();
    assert.equal(run("config.name"),"b");
    assert.equal(nodes.get("results").hidden,true);
    assert.equal(nodes.get("model").hidden,false);
    assert.equal(nodes.get("run").hidden,false);
    run('loadModel('+saved+',false,"waveguide")');await tick();
  }
  context.fetch=fetch;context.confirmAction=confirm;
  run('locale="zh"');
}

async function meshPage(){
  context.files=[];
  run("download=(blob,name)=>files.push({blob,name})");
  const edit=async(field,value,response)=>{
    meshResponse=response;
    const node={dataset:{field},type:"number",valueAsNumber:value,closest:id=>id==="#solver"};
    const request=run("fieldChanged")({target:node});
    assert.equal(nodes.get("run").disabled,true);
    assert.equal(nodes.get("model").inert,true);
    await request;
    assert.equal(nodes.get("model").inert,false);
    assert.equal(nodes.get("run").disabled,false);
    assert.equal(meshRequest[field],value);
    if(!response)return node;
    const c=response.config,r=response.report;
    assert.deepEqual(JSON.parse(run("JSON.stringify(config.shape)")),c.shape);
    assert.equal(run("graph.config===config"),true);
    assert.equal(run("selectedItem()===config.objects[0]"),true);
    assert.ok(nodes.get("pml-actual").textContent.startsWith(c.pml+" "));
    assert.ok(nodes.get("time-actual").textContent.startsWith(c.steps+" "));
    assert.ok(nodes.get("time-delta").textContent.includes("fs"));
    assert.ok(nodes.get("estimate").textContent.includes(response.estimated_mib+" MiB"));
    assert.ok(nodes.get("mesh-report").innerHTML.includes("µm"));
    assert.equal(+nodes.get("pml_nm").value,+r.pml_nm.toPrecision(10));
    assert.equal(+nodes.get("duration_fs").value,+r.duration_fs.toPrecision(10));
    assert.doesNotMatch(nodes.get("mesh-report").innerHTML,/NaN|undefined/);
  };
  for(const language of ["zh","en"]){
    meshResponse=mesh.original;
    context.inputModel=structuredClone(initial.config);
    run("locale="+JSON.stringify(language)+";loadModel(inputModel)");
    await tick();
    const html=nodes.get("solver").innerHTML;
    assert.match(html,/data-field="pml_nm"/);
    assert.match(html,/data-field="duration_fs"/);
    assert.doesNotMatch(html,/data-field="(steps|pml)"/);
    assert.equal(run("config._physical"),undefined);
    await edit("spacing_nm",mesh.finer.config.spacing_nm,mesh.finer);
    assert.deepEqual(meshRequest.config.shape,initial.config.shape);
    assert.notDeepEqual(mesh.finer.config.shape,initial.config.shape);
    assert.equal(mesh.finer.report.duration_fs,mesh.original.report.duration_fs);
    await edit("pml_nm",mesh.thinPml.report.pml_nm,mesh.thinPml);
    await edit("duration_fs",mesh.edited.report.duration_fs,mesh.edited);
    await edit("spacing_nm",initial.config.spacing_nm,mesh.restored);
    assert.ok(meshRequest.config._physical);
    assert.deepEqual(mesh.restored.config.shape,initial.config.shape);
    assert.equal(mesh.restored.report.duration_fs,mesh.edited.report.duration_fs);
    const before=run("JSON.stringify(config)");
    const node=await edit("pml_nm",100000,null);
    assert.equal(+node.value,mesh.restored.report.pml_nm);
    assert.match(nodes.get("message").textContent,/PML/);
    assert.equal(run("JSON.stringify(config)"),before);
    meshResponse=mesh.restored;
    await nodes.get("save").onclick();
    assert.deepEqual(JSON.parse(await context.files.at(-1).blob.text()),JSON.parse(before));
    run('nm=true;select("sources",0)');
    const source=run("selectedItem()");
    const dx=run("config.spacing_nm"),oldX=source.position[0];
    const markup=nodes.get("fields").innerHTML;
    assert.ok(markup.includes('value="'+(oldX+.5)*dx+'"'));
    assert.ok(markup.includes('value="'+source.position[1]*dx+'"'));
    run("fieldChanged")({target:{type:"number",dataset:{field:"position",axis:"0"},
      valueAsNumber:(oldX+1.5)*dx,closest:()=>null}});
    assert.equal(source.position[0],oldX+1);
    await tick();
    // Deleting a source shifts subsequent geometry and waveform keys together.
    const anchor=run("config._physical");
    anchor.fields["s1.soft.x.p0"]=[101,100];
    anchor.waves["1"]=[.1,[0,1]];
    run('dropMeshItem("sources",0)');
    assert.equal(anchor.fields["s0.soft.x.p0"][0],101);
    assert.equal(anchor.waves["0"][1][1],1);
    assert.equal(Object.hasOwn(anchor.fields,"s1.soft.x.p0"),false);
    assert.equal(Object.hasOwn(anchor.waves,"1"),false);
  }
}

async function manualAnalysis(){
  run('dirty=false;nm=false;locale="zh";confirmAction=async()=>true');
  nodes.get("new-project").onclick();
  const create=async rank=>{
    nodes.get("blank-rank").value=rank;
    nodes.get("blank-rank").onchange();
    nodes.get("blank-dx").value="30";
    await nodes.get("blank-form").onsubmit({preventDefault:noop});
    await tick();
  };
  await create("3");
  assert.deepEqual([...run("config.shape")],[128,72,40]);
  await create("2");
  assert.deepEqual([...run("config.shape")],[256,128,1]);
  nodes.get("blank-x").value="4096";
  await nodes.get("blank-form").onsubmit({preventDefault:noop});
  assert.deepEqual([...run("config.shape")],[4096,128,1]);
  const editX=n=>run("fieldChanged")({target:{dataset:{field:"shape",axis:"0"},
    type:"number",valueAsNumber:n,closest:()=>null}});
  editX(8192);
  assert.equal(run("config.shape[0]"),8192);
  editX(250001);
  assert.equal(run("config.shape[0]"),8192);
  assert.match(nodes.get("message").textContent,/3200 万/);
  assert.equal(run("exceedsGridBudget([250000,128,1])"),false);
  const longStrip=run("localPlan({config:{shape:[4000000,3,1],spacing_nm:30,steps:2},report:{dt_fs:1,actual_duration_fs:2,max_error_nm:0}})");
  assert.ok(longStrip.includes("4000000 × 3 × 1")&&longStrip.length<20000);
  const launch=run(`(()=>{const saved=config;
    try{
      config={shape:[1700,1200,12],pml:2,objects:[{type:"waveguide",start:[0,20,4],size:[1700,1100,3],n:2}],sources:[],background_n:1};
      const src={type:"plane",position:[4,2,2],size:[1,1196,8],polarization:"y"};
      configureLaunch(src,0);return src;
    }finally{config=saved}
  })()`);
  assert.equal(launch.profile,"mode");
  assert.ok(launch.size[1]>1024&&launch.size[1]*launch.size[2]<=initial.mode3d.max_cells);
  await create("2");
  assert.equal(run("config.objects.length"),0);
  assert.equal(run("config.sources.length"),0);
  const add=async(family,kind)=>{
    await nodes.get("add-menu").onclick({target:{closest:()=>({dataset:{family,new:kind}})}});
    await tick();
  };
  await add("objects","box");
  await add("sources","line");
  for(const x of [36,222]){
    await add("detectors","point");
    run("fieldChanged")({target:{dataset:{field:"position",axis:"0"},valueAsNumber:x,type:"number",closest:()=>null}});
  }
  const change=(key,value)=>run("fieldChanged")({target:{dataset:{analysis:key},value}});
  const action=key=>run("measurementAction")({dataset:{analysisAction:key}});
  run('select("analysis",0)');
  await change("kind","rt");
  await action("plane");
  await action("layers");
  change("waveform","gaussian");
  await tick();
  const c=JSON.parse(run("JSON.stringify(config)"));
  assert.deepEqual(c.capture,{kind:"rt"});
  assert.equal(c.analysis,undefined);
  assert.equal(c.sources[0].waveform,"gaussian");
  assert.doesNotMatch(nodes.get("fields").innerHTML,/data-analysis="(samples|range|transmission)"/);
  assert.equal(c.sources[0].size[1],128);
  assert.equal(c.objects[0].type,"box");
  assert.equal(c.objects[0].size[1],128);
  assert.equal(c.detectors[1].position[0],222);
  assert.equal(run("gridIssue(config)"),"");
  assert.equal(Object.hasOwn(c,"optical"),false);
  if(process.argv.includes("--manual-model"))console.log(JSON.stringify(c));
  run("fieldChanged")({target:{dataset:{analysis:"reference",index:"0"},checked:true}});
  assert.deepEqual([...run("config.capture.reference_keep")],[0]);
  await change("kind","focus");
  await action("beam");
  assert.equal(run("config.sources[0].profile"),"gaussian");
  assert.doesNotMatch(nodes.get("fields").innerHTML,/data-analysis="axis_y"/);
  await change("kind","off");
  assert.equal(run("config.analysis"),undefined);
  await create("2");
  await add("objects","waveguide");
  await add("sources","line");
  await add("detectors","line");
  run('select("analysis",0)');
  await change("kind","ports");
  await action("input");
  assert.equal(run("config.detectors.length"),2);
  assert.equal(run("config.sources[0].profile"),"mode");
  assert.equal(run("config.capture.kind"),"ports");
  assert.equal(run("config.analysis"),undefined);
  for(const fixture of Object.values(analyses||{})){
    context.customConfig=fixture.config;
    context.customResult=fixture.result;
    const kind=fixture.config.analysis.kind;
    run('loadModel(customConfig);select("analysis",0)');
    await tick();
    assert.equal(run("analysisType()"),kind);
    assert.equal(run("gridIssue(config)"),"");
    if(!fixture.result)continue;
    for(const lang of ["en","zh"]){
      run('locale="'+lang+'";report=customResult;chart.kind="optics";renderFields();controls()');
      assert.match(nodes.get("output").innerHTML,/data-kind="optics"/);
      assert.equal(nodes.get("output").innerHTML.includes("unsteady"),fixture.result.optics.max_window_delta>.01);
      assert.doesNotMatch(run("opticsSummary(report.optics)"),/undefined|NaN/);
      assert.match(run('resultPath("csv",true)'),/kind=optics/);
      assert.match(run('resultPath("svg",true)'),/kind=optics/);
    }
  }
}

async function resultRecipes(){
  const sample=structuredClone(examples.ysplitter);
  const defaults={config:sample,shape:sample.shape,spacing_nm:sample.spacing_nm,detectors:sample.detectors,
    components:["Ey","Ez","|E|"],capture:{kind:"ports",input_probe:{position:[36,0,0],size:[1,30,1]},
      detectors:[0,1],reference_keep:[]}};
  // Exercise the production editor, selector, plot and export URL generation.
  // Only the HTTP responses and image element are replaced.
  const history={revision:0,analyses:[]};
  let missing=false;
  const curve={kind:"phase",component:"Ey",x:[100,125,150,175],y:[null,10,-20,42],
    x_unit:"THz",y_unit:"deg",peak_x:175,peak_y:42};
  const fetch=context.fetch;
  context.fetch=async(url,options)=>{
    const body=options?.body&&JSON.parse(options.body);
    if(url.endsWith("/analyze")){
      if(missing)return {ok:false,status:422,json:async()=>({error:"缺少采样",error_en:"Missing data",missing:true})};
      const spec=body.analysis||history.analyses.find(o=>o.id===body.id).analysis;
      return {ok:true,json:async()=>({optics:replays?.[spec.kind]?.optics||curve})};
    }
    assert.ok(url.endsWith("/analyses"),url);
    if(body){
      assert.equal(history.revision,body.revision);
      const source=history.analyses.find(o=>o.id===body.id);
      history.revision++;
      if(body.action==="delete"){
        history.analyses.splice(history.analyses.indexOf(source),1);
        history.selected=history.analyses[0]?.id;
      }else{
        const item=body.action==="update"?source:{id:"id"+history.revision};
        Object.assign(item,{name:body.name,analysis:body.analysis||source.analysis});
        if(item!==source)history.analyses.push(item);
        history.selected=item.id;
      }
    }
    return {ok:true,json:async()=>structuredClone(history)};
  };
  context.received=defaults;
  run('shownId="fixture";report=received;plot=()=>{};locale="en";chart.kind="field";chart.component="Ey"');
  await run("loadRecipes(shownId,requestSeq,false)");
  assert.match(nodes.get("analysis-bar").innerHTML,/None saved/);
  run("openRecipe()");
  assert.equal(run("draft.analysis.kind"),"ports");
  assert.equal(run("draft.analysis.input"),-1);
  assert.equal(run("draft.analysis.outputs.length"),2);
  const field=(key,value)=>run("updateRecipeField")({dataset:{analysis:key},value});
  field("kind","phase");
  run("updateRecipeField")({dataset:{analysis:"f_min_thz"},value:"125",valueAsNumber:125,type:"number"});
  await run("previewRecipe(previewTicket)");
  assert.equal(nodes.get("recipe-save").disabled,false);
  assert.doesNotMatch(nodes.get("recipe-preview").innerHTML,/null|NaN|undefined/);
  nodes.get("recipe-name").value='<script>"test"</script>';
  const save=()=>nodes.get("recipe-form").onsubmit({preventDefault:noop});
  await save();
  assert.equal(history.analyses[0].analysis.f_min_thz,125);
  assert.doesNotMatch(nodes.get("analysis-bar").innerHTML,/<script>/);
  assert.match(run('resultPath("csv",true)'),/analysis=id1&revision=1/);
  await run('changeRecipe("duplicate",{name:"second"})');
  run("openRecipe(true)");
  field("kind","profile");
  field("axis","y");
  await run("previewRecipe(previewTicket)");
  await save();
  assert.equal(history.analyses[1].analysis.axis,"y");
  assert.equal(history.analyses[0].analysis.kind,"phase");
  await run('changeRecipe("delete")');
  assert.match(run('resultPath("svg")'),/analysis=id1&revision=4/);
  missing=true;
  await run('selectRecipe("id1")');
  assert.equal(nodes.get("analysis-notice").hidden,false);
  assert.match(nodes.get("analysis-notice").innerHTML,/Set up rerun/);
  assert.equal(run("chart.kind"),"field");
  await run('changeRecipe("delete")');
  assert.equal(run("book.analyses.length"),0);
  missing=false;
  for(const [kind,fixture] of Object.entries(replays||{})){
    context.received=fixture.result;
    context.actual=fixture.analysis;
    run('report=received;openRecipe();draft.analysis=actual');
    for(const lang of ["zh","en"]){
      run('locale="'+lang+'";renderRecipe()');
      await run("previewRecipe(previewTicket)");
      assert.equal(nodes.get("recipe-save").disabled,false,kind);
      assert.doesNotMatch(nodes.get("recipe-fields").innerHTML,/NaN|undefined/);
      assert.doesNotMatch(nodes.get("recipe-preview").innerHTML,/NaN|undefined/);
    }
    run("closeRecipe()");
  }
  context.fetch=fetch;
}

async function modeSections(){
  const original=context.fetch;
  const all=sections||{};
  const cfg=structuredClone(initial.config);
  const test=all.strip||{
    config:cfg,
    params:{axis:"x",position:16,start:[6,6],size:[60,28],wavelength_nm:1550,count:2,polarization:"any",boundary:"pec"}
  };
  const makeData=({config,params})=>{
    const [u,v]=[0,1,2].filter(j=>"xyz"[j]!==params.axis);
    const dx=config.spacing_nm/1000,[nu,nv]=params.size,[i,j]=params.start;
    const modes=[1.98,1.78].map(neff=>({neff,polarization:"y",polarization_fraction:.95,residual:1e-10,edge_fraction:.005}));
    return {id:"c".repeat(32),name:"Test",created:100,config,params,shape:[nu,nv],dimension:nv===1?1:2,
      spacing_nm:config.spacing_nm,position_um:(params.position+.5)*dx,
      extent_um:[i*dx,(i+nu)*dx,j*dx,(j+nv)*dx],axes:["xyz"[u],"xyz"[v]],
      index:Array.from({length:nv},()=>Array.from({length:nu},(_,k)=>k>12&&k<24?3.41:1.44)),
      modes,components:{Ey:"real",Ex:"imag"},estimated_mib:112,cells_per_wavelength:12,uniform:true};
  };
  const d=test.result||makeData(test);
  context.fetch=async(url,options)=>{
    if(url==="/api/modes/preview"){
      const body=JSON.parse(options.body);
      return {ok:true,json:async()=>makeData(body)};
    }
    if(url==="/api/modes"&&options?.body)return {ok:true,json:async()=>d};
    if(url==="/api/modes")return {ok:true,json:async()=>({jobs:[d]})};
    if(url.includes("/api/modes/")&&url.endsWith("/result"))return {ok:true,json:async()=>d};
    if(url==="/api/run")throw Error("A mode solve must not start a simulation");
    return original(url,options);
  };
  context.caseMode=test;
  run('locale="en";nm=false;loadModel(caseMode.config);modeView.params=modeCopy(caseMode.params);select("modes",0)');
  await tick();
  assert.equal(run("modeActive()"),true);
  assert.equal(nodes.get("run").hidden,true);
  assert.equal(nodes.get("mode-run").hidden,false);
  assert.equal(nodes.get("mode-run").disabled,false);
  assert.equal(run("modeIssue(config,modeView.params)"),"");
  assert.equal(run("modeVertices(config,modeView.params).length"),4);
  const before=run("JSON.stringify(config)");
  run('modeView.screen="index";renderModeWorkspace()');
  assert.match(nodes.get("mode-figures").innerHTML,/Refractive index/);
  await lowMemory(nodes.get("mode-run"),"/api/modes","cancel");
  assert.equal(run("modeView.busy"),false);
  await lowMemory(nodes.get("mode-run"),"/api/modes","start");
  assert.equal(run("modeView.result.id"),d.id);
  assert.equal(run("modeView.screen"),"result");
  assert.match(nodes.get("mode-metrics").innerHTML,/nₑff/);
  nodes.get("mode-toolbar").onchange({target:{dataset:{ms:"ordinal"},value:"1"}});
  nodes.get("mode-toolbar").onchange({target:{dataset:{ms:"component"},value:"Ex"}});
  assert.equal(run("modeView.ordinal"),1);
  assert.match(run('modeGraphic(modeView.result,1,"csv",true)'),/mode=1&component=Ex&part=auto/);
  await run("lookupMode('compare',modeView.result.id)");
  assert.match(nodes.get("mode-metrics").innerHTML,/Δnₑff/);
  run('nm=true;changeModeSetting({dataset:{ms:"position"},valueAsNumber:config.spacing_nm*23.5})');
  await tick();
  assert.equal(run("modeView.params.position"),23);
  assert.equal(run("config===modeProject().config"),true);
  assert.equal(run("modeProject().params.position"),23);
  run('changeModeSetting({dataset:{ms:"axis"},value:"z"})');
  await tick();
  assert.equal(run("modeView.params.axis"),"z");
  assert.equal(run("JSON.stringify(config)"),before);
  run('nm=false;changeModeSetting({dataset:{ms:"count"},valueAsNumber:8})');
  assert.equal(nodes.get("mode-run").disabled,true);
  run('select("domain",0)');
  assert.equal(nodes.get("mode-run").hidden,true);
  assert.equal(nodes.get("run").hidden,false);
  for(const [key,fixture] of Object.entries(all)){
    context.modal=fixture;
    const p=fixture.params,preview=fixture.preview;
    assert.equal(run("modeIssue(modal.config,modal.params)"),"",key);
    const vertices=run("modeVertices(modal.config,modal.params)");
    assert.equal(vertices.length,preview.dimension===1?2:4);
    assert.ok(vertices.every(x=>x["xyz".indexOf(p.axis)]===p.position+.5));
    for(let k=0;k<preview.dimension;k++){
      const pos=vertices.map(v=>v["xyz".indexOf(preview.axes[k])]*preview.spacing_nm/1000);
      assert.ok(Math.abs(Math.min(...pos)-preview.extent_um[2*k])<1e-10);
      assert.ok(Math.abs(Math.max(...pos)-preview.extent_um[2*k+1])<1e-10);
    }
    for(const lang of ["en","zh"]){
      run('locale="'+lang+'"');
      const svg=run("indexSection(modal.preview)");
      assert.match(svg,/<svg/);
      assert.doesNotMatch(svg,/NaN|undefined/);
      for(const [i,mode] of fixture.result.modes.entries()){
        const metrics=run("modeInfo")(fixture.result,i);
        assert.ok(metrics.includes(mode.neff.toFixed(8)));
      }
    }
  }
  context.fetch=original;
}

async function dimensionPage(){
  if(!volumes)return;
  const graph=run("graph");
  for(const lang of ["zh","en"]){
    run(`locale="${lang}";dirty=false;$("examples").onclick()`);
    const menu=nodes.get("add-menu").innerHTML;
    const heading=lang==="zh"?"波导与弯曲":"Waveguides & bends";
    const guides=menu.split("</section>").find(s=>s.includes(`<h3>${heading}</h3>`));
    assert.ok(guides);
    assert.doesNotMatch(menu,/<h3>[^<]*SOI/i);
    for(const [key,pair] of Object.entries(soi||{})){
      const card=guides.split(`data-example="${key}"`)[1]?.split("</div>")[0];
      assert.ok(card,key);
      assert.match(card,/data-spacing="10"/);
      assert.match(card,/data-spacing="20"/);
      const input=nodes.get("catalog-search");
      for(const query of [heading,"SOI","10 nm","20 nm",key==="soi_rib"?"脊形":"条形",key.replace("_"," ")]){
        input.value=query;input.oninput();
        const filtered=nodes.get("add-menu").innerHTML;
        assert.ok(filtered.includes(`<h3>${heading}</h3>`),query);
        assert.ok(filtered.includes(`data-example="${key}"`),query);
      }
      input.value="";input.oninput();
      for(const spacing of ["10","20"]){
        const entry={dataset:{example:key}};
        await nodes.get("add-menu").onclick({target:{closest:()=>({dataset:{spacing},closest:()=>entry})}});
        await tick();
        assert.deepEqual(JSON.parse(run("JSON.stringify(config)")),pair[spacing]);
        assert.equal(run("gridIssue(config)"),"",key);
        const html=nodes.get("fields").innerHTML;
        assert.match(html,/fixed:SiO₂" selected/);
        const p=run("defaultMode(config)");
        assert.equal(run("modeIssue(config,defaultMode(config))"),"");
        assert.deepEqual(Array.from(p.start,v=>v*spacing),[380,1480]);
        assert.deepEqual(Array.from(p.size,v=>v*spacing),[1260,1260]);
        assert.equal(p.polarization,"y");
        const sample={material:"Si",n:3.4757,k:.001};
        run("changeMaterial")(sample,"fixed:Si");
        assert.deepEqual(sample,{n:3.476,k:0});
        run("changeMaterial")(sample,"fixed:Air");
        assert.deepEqual(sample,{n:1,k:0});
        assert.match(html,/500 × 220 nm/);
        assert.doesNotMatch(html,/undefined|NaN|pml_model/);
        if(key==="soi_rib")assert.match(html,spacing==="10"?/9 层|Nine silicon/:/等效层|half-filled/);
        assert.ok(html.includes(`data-soi-grid="${spacing}" aria-pressed="true"`));
        const other=spacing==="10"?"20":"10";
        await nodes.get("fields").onclick({target:{closest:()=>({dataset:{soiGrid:other}})}});
        await tick();
        assert.deepEqual(JSON.parse(run("JSON.stringify(config)")),pair[other]);
      }
    }
    assert.equal(menu.match(/data-dimension="3"/g).length,Object.keys(volumes).length);
    assert.equal(menu.match(/data-dimension="2"/g).length,Object.values(initial.dimensions).filter(v=>v.includes(2)).length);
    for(const [key,c] of Object.entries(volumes)){
      const control=initial.controls.includes(key);
      const entry={dataset:control?{control:key}:{example:key}};
      await nodes.get("add-menu").onclick({target:{closest:()=>({dataset:{dimension:"3"},closest:()=>entry})}});
      await tick();
      assert.deepEqual(JSON.parse(run("JSON.stringify(config)")),c);
      assert.equal(run("invalid"),"",key);
      assert.equal(run("gridIssue(config)"),"",key);
      assert.equal(graph.flatView,undefined);
      assert.ok(nodes.get("fields").innerHTML.includes("μm"));
      assert.doesNotMatch(nodes.get("fields").innerHTML,/undefined|NaN/);
      assert.equal(run("supportsRecording(config,'ports')"),false);
      assert.equal(run("supportsRecording(config,'focus')"),false);
      if(["grating","tff"].includes(key)){
        assert.equal(run("axisPml(config,2)"),0);
        assert.equal(run("isFullWidthSource(config.sources[0])"),true);
        assert.match(nodes.get("fields").innerHTML,/YZ/);
      }
      if(key==="ring"){
        assert.match(nodes.get("fields").innerHTML,/瞬态|transient/);
        const o=run("config.objects[0]"),geometry=run("previewGeometry")(volumeMesh,o);
        assert.equal(geometry.sampled,false);
        assert.deepEqual(geometry.shape,o.size);
        assert.ok(geometry.faces.length>8);
        graph.meshes.set(o,geometry);
        for(const view of ["XY","XZ","YZ","3D"]){
          graph.view(view);graph.render();
          for(const list of ["objects","sources","detectors"])for(const [i] of c[list].entries()){
            assert.ok(graph.targets.some(it=>it.list===list&&it.index===i),[key,view,list,i].join(" "));
          }
        }
      }
      if(initial.dimensions[key].length===1){
        assert.doesNotMatch(nodes.get("fields").innerHTML,/data-pair=/);
        continue;
      }
      const pair=n=>nodes.get("fields").onclick({target:{closest:selector=>selector==="[data-pair]"?{dataset:{pair:n}}:null}});
      await pair("2");await tick();
      assert.deepEqual(JSON.parse(run("JSON.stringify(config)")),(control?controls:examples)[key]);
      assert.equal(graph.flatView,"XY");
      await pair("3");await tick();
      assert.deepEqual(JSON.parse(run("JSON.stringify(config)")),c);
    }
  }
  run('loadModel(config);select("objects",0)');
  assert.doesNotMatch(nodes.get("fields").innerHTML,/data-pair=/);
  await run('openExample("tff",false,3)');
  const shape=run("[...config.shape]"),pad=run("config.pml");
  run('select("analysis",0);confirmAction=async()=>true');
  await run('switchAnalysis("off")');
  assert.deepEqual([...run('config.shape')],[shape[0],shape[1]+2*pad,shape[2]+2*pad]);
  assert.equal(run("gridIssue(config)"),"");
  run('config.objects=[];config.sources=[];config.detectors=[];config.name="Custom"');
  await run('switchAnalysis("rt")');
  run('config.objects.push(newObject("box"))');
  await run('measurementAction({dataset:{analysisAction:"source"}})');
  await run('measurementAction({dataset:{analysisAction:"new-probe"}})');
  await run('measurementAction({dataset:{analysisAction:"new-probe"}})');
  assert.equal(run("config.sources[0].type"),"plane");
  assert.equal(run("isFullWidthSource(config.sources[0])"),true);
  assert.deepEqual([...run("config.objects[0].size.slice(1)")],[...run("config.shape.slice(1)")]);
  assert.equal(run("gridIssue(config)"),"");
  run('locale="zh";dirty=false');
  await run('openExample("ring",false,3)');
  run('report={config,shape:config.shape,components:["Ex","Ey"],detectors:config.detectors.map(d=>({...d,components:["Ex","Ey"]}))};chart.kind="trace";chosenComponent=null');
  run('initialChart("xy")');
  assert.equal(run('chart.kind'),"trace");
  assert.equal(run('chart.component'),"Ex");
  assert.match(run('chartHelp()'),/瞬态/);
  for(const [i,probe] of volumes.ring.detectors.entries()){
    await nodes.get("output").onclick({target:{closest:()=>({dataset:{port:String(i)}})}});
    assert.equal(run('chart.component'),probe.component);
  }
}
async function storagePage(){
  const fetch=context.fetch,create=context.document.createElement;
  const prepare=node=>Object.assign(node,{children:[],append(x){this.children.push(x)},replaceChildren(){this.children=[]}});
  for(const key of ["storage-nav","storage-list"])prepare(nodes.get(key));
  context.document.createElement=()=>prepare({});
  const state={path:"D:/runs",free_mib:2048,default_path:"D:/photfdtd/gui",history:[],override:null};
  let request,denied=false;
  context.fetch=async(url,options)=>{
    const body=options.body&&JSON.parse(options.body);
    if(url.endsWith("/browse"))return {ok:true,json:async()=>({
      ...state,path:body.path,parent:"D:/",home:"C:/home",roots:["D:/","C:/"],directories:["实验 1"]
    })};
    assert.equal(url,"/api/storage");
    if(body){
      request=body;
      if(denied)return {ok:false,status:409,json:async()=>({error:"任务中",error_en:"Busy"})};
      state.path=body.path;
    }
    return {ok:true,json:async()=>({...state})};
  };
  const input=nodes.get("storage-path"),save=nodes.get("storage-save");
  run('locale="en"');
  await nodes.get("storage").onclick();
  assert.equal(input.value,"D:/runs");
  assert.match(nodes.get("storage-space").textContent,/2\.0 GiB/);
  await nodes.get("storage-browse").onclick();
  await nodes.get("storage-list").children[0].onclick();
  assert.equal(input.value,"D:/runs/实验 1");
  denied=true;
  await save.onclick();
  assert.equal(nodes.get("storage-error").textContent,"Busy");
  denied=false;
  await save.onclick();
  assert.deepEqual(request,{path:"D:/runs/实验 1",previous:"D:/runs"});
  run('locale="zh"');
  state.override="cli";
  await nodes.get("storage").onclick();
  assert.ok(save.hidden&&input.readOnly);
  assert.match(nodes.get("storage-info").textContent,/锁定/);
  context.fetch=fetch;context.document.createElement=create;
}
function mirrorCoordinates(full){
  const graph=run("graph"),fields=nodes.get("fields");
  const gradient=drawing.createRadialGradient;
  let markerY;
  drawing.createRadialGradient=(x,y,...args)=>{markerY=y;return gradient(x,y,...args)};
  try{
    for(const n of [40,41])for(const type of ["point","line"]){
      // Even N has a tangential E sample at iΔ. Odd N has a normal E
      // sample at (i+1/2)Δ. Both must project onto the same mirror plane.
      const source={type,name:"Test",position:[12,20,0],polarization:n===40?"z":"y",
        waveform:"continuous",amplitude:1,wavelength_nm:1550};
      if(type==="line"){
        source.profile="plane";source.size=[1,9,1];source.position[1]-=4;
      }
      run("loadModel")({...full,objects:[],detectors:[],sources:[source],shape:[48,n,1],
        spacing_nm:40,symmetry:{y:n===40?1:-1}});
      run('nm=true;select("sources",0)');
      const pos=()=>Number(fields.innerHTML.match(/data-field="position" data-axis="1"[^>]*value="([^"]+)"/)[1]);
      const coordinate=type==="line"?16*40:n*20;
      assert.equal(pos(),coordinate);
      assert.match(fields.innerHTML,/iΔ/);
      run("fieldChanged")({target:{type:"number",dataset:{field:"position",axis:"1"},
        valueAsNumber:coordinate,closest:()=>null}});
      assert.equal(pos(),coordinate);
      assert.equal(run("config.sources[0].position[1]"),type==="line"?16:20);
      const span=()=>Number(fields.innerHTML.match(/data-field="size" data-axis="1"[^>]*value="([^"]+)"/)[1]);
      if(type==="line"){
        const length=n===40?320:360;
        assert.equal(span(),length);
        const input={type:"number",dataset:{field:"size",axis:"1"},valueAsNumber:length,closest:()=>null};
        run("fieldChanged")({target:input});
        assert.equal(run("config.sources[0].size[1]"),9);
        assert.equal(span(),length);
        if(n===40){
          assert.match(fields.innerHTML,/min="40" max="680"[^>]*data-field="size" data-axis="1"/);
          assert.match(fields.innerHTML,/\(N−1\)Δ/);
          input.valueAsNumber=0;
          run("fieldChanged")({target:input});
          assert.equal(input.value,length);
          assert.equal(run("config.sources[0].size[1]"),9);
        }
      }
      markerY=undefined;
      graph.view("XY");graph.render();
      if(type==="line"){
        const [a,b]=graph.targets.find(t=>t.list==="sources"&&t.stroke).path.points;
        markerY=(a[1]+b[1])/2;
      }
      assert.ok(Math.abs(markerY-height*.51)<1e-6);
      run("nm=false;renderFields()");
      assert.equal(pos(),type==="line"?16:20);
      if(type==="line")assert.equal(span(),9);
    }
  }finally{drawing.createRadialGradient=gradient}
}
async function mirrorPage(){
  const graph=run("graph"),fields=nodes.get("fields"),fetch=context.fetch,fill=drawing.fill;
  const full=structuredClone(initial.config);
  full.yee_average=true;
  for(const key of ["symmetry","optical","analysis","capture"])delete full[key];
  const edit=async(axis,value)=>{
    run("fieldChanged")({target:{dataset:{field:"symmetry",axis},value:String(value),closest:()=>null}});
    await tick();
  };
  const overlay=[];
  drawing.fill=function(path){if(this.fillStyle==="#2564b51a")overlay.push(path.points)};
  let response=true;
  context.fetch=async(url,params)=>{
    if(url!=="/api/validate")return fetch(url,params);
    const {shape:full_shape,symmetry}=JSON.parse(params.body);
    const data={estimated_mib:123,output_mib:17};
    if(symmetry&&response){
      const shape=full_shape.map((n,i)=>symmetry["xyz"[i]]?Math.ceil(n/2)+1:n);
      const cells=arr=>arr.reduce((a,b)=>a*b,1);
      data.symmetry_info={shape,full_shape,fraction:cells(shape)/cells(full_shape)};
    }
    return {ok:true,json:async()=>data};
  };
  nodes.set("mirror-budget",{});
  try{
    run('mirrorSupport=true;locale="en"');
    run("loadModel")(structuredClone(full));
    run('select("domain",0)');
    assert.match(fields.innerHTML,/Mirror symmetry/);
    assert.match(fields.innerHTML,/Antisymmetric/);
    assert.equal((fields.innerHTML.match(/data-field="symmetry"/g)||[]).length,3);
    await edit("y",-1);
    await edit("z",1);
    assert.equal(run("invalid"),"");
    assert.equal(run("mirrorLabel(config)"),"Y− Z+");
    assert.deepEqual(run("config.shape"),full.shape);
    assert.deepEqual(run("config.detectors"),full.detectors);
    assert.match(nodes.get("mirror-budget").innerHTML,/123 MiB/);
    assert.match(nodes.get("mirror-budget").innerHTML,/guard cells/);
    assert.match(fields.innerHTML,/Solved region/);
    assert.match(nodes.get("tree").innerHTML,/Y− Z\+/);
    for(const view of ["XY","YZ","XZ","3D"]){
      overlay.length=0;
      graph.view(view);graph.render();
      assert.ok(overlay.length>0);
      if(view==="YZ"){
        const points=overlay.flat();
        assert.ok(Math.abs(Math.max(...points.map(p=>p[0]))-width/2)<1e-6);
        assert.ok(Math.abs(Math.min(...points.map(p=>p[1]))-height*.51)<1e-6);
      }
    }
    run('locale="zh";renderFields()');
    assert.match(fields.innerHTML,/反对称/);
    assert.match(fields.innerHTML,/计算范围/);
    response=false;
    await run("validate()");
    assert.match(run("invalid"),/缩域网格/);
    assert.equal(nodes.get("mirror-budget").innerHTML,"");
    await edit("z",0);await edit("y",0);
    assert.equal(run("config.symmetry"),undefined);
    assert.equal(run("invalid"),"");
    overlay.length=0;graph.render();
    assert.equal(overlay.length,0);
    mirrorCoordinates(full);
    const planar=structuredClone(examples.waveguide);
    planar.symmetry={y:-1};planar.capture={kind:"ports"};
    run("loadModel")(planar);
    run('select("domain",0)');
    assert.doesNotMatch(fields.innerHTML,/id="mirror-z"/);
    assert.match(fields.innerHTML,/id="mirror-recording"/);
    nodes.get("fields").onclick({target:{closest:selector=>selector==="#mirror-recording"?{id:"mirror-recording"}:null}});
    assert.equal(run("selection.list"),"analysis");
    assert.equal(run("config.capture.kind"),"ports");
    run('mirrorSupport=false;select("domain",0)');
    await run("validate()");
    assert.match(run("invalid"),/服务不支持镜像/);
  }finally{
    context.fetch=fetch;drawing.fill=fill;
    nodes.delete("mirror-budget");
  }
}
async function layoutPage(){
  const base=structuredClone(initial.config),oldFetch=context.fetch;
  const prism={shape:[3,2,5],runs:[[1,1,0,5,1],[2,1,0,5,1],[1,0,0,5,1]]};
  assert.deepEqual(run("maskFaces")(prism,true),run("maskFaces")(prism));
  const source={layer:2,datatype:0,count:1,bbox_nm:[-50,0,600,500],preview:[[[-50,0],[600,0],[600,500]]]};
  const extra={...source,datatype:4};
  const inspection={cell:"A<script>",cells:["A<script>"],dbu_nm:1,bbox_nm:source.bbox_nm,
    layers:[source,extra,{...source,layer:99,count:0,texts:1}]};
  const presets=Object.fromEntries([90,150].map(h=>["p"+h,{name:"Process "+h,layers:[
    {layer:2,datatype:0,name:"Si",z_nm:0,n:3.476,thickness_nm:h}]}]));
  const result={config:{...base,objects:[{name:"GDS 2/0",type:"gds",n:3.476,k:0,axis:"z",
    start:[10,10,10],size:[20,20,5],gds:{layer:2,datatype:0,dbu_nm:1,cell:"A<script>",
      dimension:3,polarity:"positive",wavelength_nm:1550,z_nm:0,thickness_nm:90,
      clip:[-50,0,600,500],polygons:[source.preview]}}],
    sources:[],detectors:[]},report:{origin_nm:[-400,-400,-400],warnings:[],
      layers:[{layer:2,datatype:0,cells:2000,actual_z_nm:0,actual_thickness_nm:100}]}};
  const catalog={always:["waveguide"],planar:["mmi"],port:["ring","phc_waveguide"],centered:["fiber"],focal:["fwg"],layered:["tff"]};
  run("setupGds")({available:true,max_bytes:8388608,presets,catalog});
  const sourceOf=run("gdsGeometry");
  assert.equal(sourceOf({type:"mmi",axis:"y"},"layout"),"design");
  assert.equal(sourceOf({type:"mmi",axis:"z"},"layout"),"grid");
  assert.equal(sourceOf({type:"mmi",axis:"x"},"slice"),"slice");
  assert.equal(sourceOf({type:"phc_waveguide"},"layout"),"design");
  for(const [type,key] of [["ring","port_cells"],["fiber","centered"],["fwg","focal_cells"],["tff","exact_layers"]]){
    assert.equal(sourceOf({type,params:{[key]:1}},"layout"),"design");
    assert.equal(sourceOf({type,params:{[key]:0}},"layout"),"grid");
  }
  const bounds=[-50,0,650,500];
  assert.deepEqual([...run("gdsZoomBox")(bounds,2,600,0)],[275,0,325,250]);
  assert.deepEqual([...run("gdsZoomBox")(bounds,1,600,0)],bounds);
  const dialog=nodes.get("gds-dialog");
  dialog.showModal=()=>dialog.open=true;dialog.close=()=>{dialog.open=false;dialog.onclose()};
  try{
    for(const lang of ["zh","en"]){
      run('locale="'+lang+'"');
      nodes.get("gds-open").onclick();
      const s=run("gdsSession");
      Object.assign(s,{data:"layout",cell:inspection.cell,inspection});
      run("gdsSetProfile")(s,"");
      assert.throws(()=>run("gdsMapping")(s),/2\/0/);
      run("gdsSetProfile")(s,"p150");
      assert.equal(s.rows[0].thickness_nm,150);
      assert.equal(s.rows[2].skip,true);
      assert.throws(()=>run("gdsMapping")(s),/2\/4/);
      run("gdsSetProfile")(s,"p90");
      assert.equal(s.rows[0].thickness_nm,90);
      s.rows[1].skip=true;
      const payload=run("gdsPayload")(s);
      assert.equal(payload.mapping[0].n,3.476);
      assert.equal(payload.mapping[0].thickness_nm,90);
      assert.equal(payload.mapping[1].skip,true);
      const form=run("gdsForm")(s);
      assert.doesNotMatch(form,/<script>|undefined|NaN/);
      assert.match(form,/A&lt;script&gt;/);
      assert.match(form,lang==="zh"?/工艺映射/:/Process map/);
      assert.match(run("gdsPreview")({...inspection,layers:[{...source,preview_complete:false}]},s),/stroke-dasharray/);
      const map=run("gdsMapDocument")(s);
      assert.equal(run("gdsReadMap")(map).layers[0].thickness_nm,90);
      assert.throws(()=>run("gdsReadMap")({...map,layers:[map.layers[0],map.layers[0]]}));
      s.dimension=2;
      assert.ok(!("z_nm" in run("gdsMapping")(s)[0]));
      s.dimension=3;
      const before=run("JSON.stringify(config)");
      context.fetch=async(url,opts)=>{
        if(url==="/api/gds/import"){
          assert.deepEqual(JSON.parse(opts.body),JSON.parse(JSON.stringify(payload)));
          return {ok:true,json:async()=>structuredClone(result)};
        }
        return oldFetch(url,opts);
      };
      await nodes.get("gds-apply").onclick();
      assert.ok(s.candidate);
      assert.match(run("gdsReport")(s),lang==="zh"?/XY 材料投影/:/XY material projection/);
      assert.equal(run("JSON.stringify(config)"),before);
      run("confirmAction=async()=>false");
      await nodes.get("gds-apply").onclick();
      assert.equal(run("JSON.stringify(config)"),before);
      run("gdsEdit")(s,{type:"number",dataset:{row:"0",value:"n"},valueAsNumber:3.476});
      assert.equal(s.candidate,null);
      await nodes.get("gds-apply").onclick();
      run("confirmAction=async()=>true");
      await nodes.get("gds-apply").onclick();await tick();
      assert.equal(run("config.objects[0].type"),"gds");
      assert.match(nodes.get("fields").innerHTML,/GDS 2\/0/);
      assert.doesNotMatch(nodes.get("fields").innerHTML,/data-field="(axis|start|size|type)"/);
      assert.equal(run("config.sources.length"),0);
      nodes.get("gds-open").onclick();nodes.get("gds-out").onclick();
      const out=run("gdsSession");
      assert.equal(run("gdsPayload")(out).mapping[0].layer,2);
      const exported=run("gdsPreview")({...inspection,layers:[source]},out);
      assert.match(exported,lang==="zh"?/2\/0 · 原掩模/:/2\/0 · Imported mask/);
      assert.match(exported,/data-zoom="fit"/);
      out.mode="slice";out.z_index=99999;
      assert.throws(()=>run("gdsPayload")(out));
      out.z_index=11;
      assert.match(run("gdsForm")(out),lang==="zh"?/网格截面/:/Grid slice/);
      run("gdsSetProfile")(out,"p90");
      assert.throws(()=>run("gdsPayload")(out));
      run("gdsEdit")(out,{type:"select-one",dataset:{row:"0",value:"pair"},value:"2/0"});
      assert.equal(run("gdsPayload")(out).mapping[0].datatype,0);
      nodes.get("gds-cancel").onclick();
      run("loadModel")(structuredClone(examples.mmi));await tick();
      const mmi=run("gdsInit")(true);
      assert.match(run("gdsForm")(mmi),lang==="zh"?/设计轮廓/:/Design outline/);
      assert.throws(()=>run("gdsPayload")({...mmi,precision_nm:run("config.spacing_nm")+1}),/DBU/);
      run("config.objects[0].axis='z'");
      assert.match(run("gdsForm")(mmi),lang==="zh"?/网格投影/:/Grid projection/);
      run("loadModel")(structuredClone(base));await tick();
    }
  }finally{context.fetch=oldFetch}
}
async function main(){
  await tick();
  const confirm=run("confirmAction");
  for(const lang of ["zh","en"]){
    run(`locale="${lang}"; confirmAction=async(title,description)=>{globalThis.warningText=description;return false}`);
    for(const archived of [{pml:6},{pml:6,pml_model:"legacy"}]){
      assert.equal(await run("confirmPmlMigration")(archived),false);
      assert.match(context.warningText,lang==="zh"?/匹配 PML/:/matched PML/);
    }
    assert.equal(await run("confirmPmlMigration")({pml:6,pml_model:"matched"}),true);
    assert.equal(await run("confirmPmlMigration")(initial.config),true);
  }
  context.confirmAction=confirm;
  run('locale="zh"');
  await storagePage();
  await memoryPage();
  await navigation();
  run('select("objects",0)');
  const options=nodes.get("fields").innerHTML.match(/<select id="type"[^>]*>(.*?)<\/select>/)[1];
  assert.deepEqual([...options.matchAll(/value="([^"]+)"/g)].map(m=>m[1]).sort(),
    [...initial.examples,...initial.soi||[],...initial.controls.map(k=>"control:"+k)].sort());
  // A mode source must not intersect the ARF. An independent feeder remains allowed.
  const port=run("config.sources[0]");
  const hollow={type:"hc_arf",start:[...port.position],size:[1,48,48]};
  run("config.objects").push(hollow);
  assert.doesNotMatch(run("sourceFields")({...port,profile:"gaussian"}),/value="mode"/);
  hollow.start[0]+=3;
  assert.match(run("sourceFields")({...port,profile:"gaussian"}),/value="mode"/);
  run("config.objects.pop()");
  const startup=initial.config.sources[0];
  assert.equal(startup.type,"plane");
  assert.equal(startup.profile,"mode");
  assert.equal(startup.polarization,"y");
  assert.equal(startup.waveform,"continuous");
  run("select('sources',0)");
  assert.match(nodes.get("fields").innerHTML,/模式阶数/);
  assert.match(nodes.get("fields").innerHTML,/双向/);
  for(const [field,value] of [["polarization","z"],["waveform","gaussian"],["polarization","y"]]){
    context.change={dataset:{field},value,type:"select-one",closest:()=>null};
    run("fieldChanged({target:change})");
    assert.equal(run("selectedItem().profile"),"mode");
    assert.equal(run("selectedItem().direction"),undefined);
    assert.equal(run("selectedItem()")[field],value);
  }
  run("dirty=false");
  await tick();
  sourceAxes();
  planarViews();
  pmlChecks();
  assert.equal(run("invalid"),"");
  assert.equal(run('spaceAvailable(newObject("sbend").size,newObject("sbend").start)'),true);
  for(const locale of ["zh","en"]){
    run("locale="+JSON.stringify(locale)+';$("examples").onclick()');
    assert.deepEqual([...nodes.get("add-menu").innerHTML.matchAll(/data-example="([^"]+)"/g)]
      .map(m=>m[1]).sort(),[...initial.examples,...initial.soi||[]].sort());
    assert.equal(nodes.get("catalog-tabs").hidden,true);
    assert.deepEqual([...nodes.get("add-menu").innerHTML.matchAll(/data-control="([^"]+)"/g)]
      .map(m=>m[1]).sort(),initial.controls);
    assert.ok(nodes.get("add-menu").innerHTML.indexOf("phc_w1")<nodes.get("add-menu").innerHTML.indexOf("phc_w0"));
    for(const kind of initial.controls){
      await run("openExample")(kind,true);
      assert.deepEqual(JSON.parse(run("JSON.stringify(config)")),controls[kind]);
      assert.match(nodes.get("fields").innerHTML,kind==="phc_w1"?/缺陷导引|guide light/:/阻挡|blocking/);
      assert.equal(run("config.sources[0].waveform"),"continuous");
    }
    run('$("add").onclick()');
    assert.doesNotMatch(nodes.get("add-menu").innerHTML,/soi_strip|soi_rib/);
    assert.equal(nodes.get("add-menu").innerHTML.match(/data-new=/g).length,initial.devices.length);
    for(const [kind,config] of Object.entries(examples)){
      await run("openExample("+JSON.stringify(kind)+")");
      await tick();
      assert.equal(run("demoKind"),kind);
      assert.equal(run("selection.list"),"objects");
      assert.notEqual(nodes.get("message").className,"bad",nodes.get("message").textContent);
      assert.equal(nodes.get("run").disabled,false);
      assert.deepEqual(JSON.parse(run("JSON.stringify(config)")),config);
      const source=config.sources[0];
      assert.equal(source.polarization,"y",kind);
      assert.equal(source.waveform,["grating","tff","ring"].includes(kind)?"gaussian":"continuous",kind);
      if(["grating","tff"].includes(kind)){
        assert.equal(config.optical,kind);
        assert.equal(run("axisPml(config,1)"),0);
        assert.equal(run("axisPml(config,0)"),config.pml);
        assert.equal(run("gridIssue(config)"),"");
        assert.equal(run("sensorBounds(config.sources[0])[1][1]"),config.shape[1]);
        assert.match(nodes.get("fields").innerHTML,/高斯脉冲|Gaussian pulse/);
      }
      const {propagation,allowed}=run("sourceGeometry")(source,config.shape);
      const pol="xyz".indexOf(source.polarization);
      assert.ok(allowed.includes(pol),kind);
      assert.notEqual(propagation,pol,kind);
      for(const detector of config.detectors){
        if(detector.component)assert.equal(detector.component,kind==="arc"?"Ex":"Ey",kind);
      }
      const before=run("JSON.stringify(config)");
      const add=run('newSensor("sources",config.sources[0].type)');
      assert.equal(add.waveform,"continuous",kind);
      assert.equal(add.polarization,"y",kind);
      assert.equal(run("sensorIssue")(add),"",kind);
      if(source.profile==="mode"){
        assert.equal(add.profile,"mode",kind);
        assert.notEqual(add.position[propagation],source.position[propagation],kind);
        const fresh=run('(()=>{const [prior]=config.sources.splice(0);try{return newSensor("sources",prior.type)}finally{config.sources.push(prior)}})()');
        assert.equal(fresh.profile,"mode",kind);
        assert.equal(fresh.polarization,"y",kind);
        assert.equal(run("sensorIssue")(fresh),"",kind);
      }
      assert.equal(run("JSON.stringify(config)"),before);
      if(kind==="ring"){
        const before=run("JSON.stringify(config)");
        assert.match(nodes.get("fields").innerHTML,/1502–1602 nm/);
        assert.match(nodes.get("fields").innerHTML,/201 (点|points) · 0.5 nm/);
        run('select("analysis",0)');
        assert.match(nodes.get("fields").innerHTML,/data-analysis-action="ring-wave"/);
        assert.doesNotMatch(nodes.get("fields").innerHTML,/原项目|Original preset/);
        await run("measurementAction")({dataset:{analysisAction:"ring-wave",value:"continuous"}});
        await tick();
        assert.equal(run("config.sources[0].waveform"),"continuous");
        assert.match(nodes.get("fields").innerHTML,/1552 nm/);
        assert.doesNotMatch(nodes.get("fields").innerHTML,/1502–1602/);
        run('select("objects",0)');
        await run("measurementAction")({dataset:{analysisAction:"ring-wave",value:"gaussian"}});
        await tick();
        assert.equal(run("JSON.stringify(config)"),before);
        const band=run("portSpectrum(1552,1600)");
        assert.match(band,/625 GHz/);
        assert.match(band,/5\.022 nm/);
        assert.match(band,/58\.43–66\.42 GHz/);
        run("refreshRecording")({temporary_mib:201,estimated_mib:375,output_mib:242,recording:{
          kind:"ports",sample_count:47000,window_count:4,samples:45872000,stored_mib:175,
          working_mib:40,temporary_mib:175,streamed:true}});
        const budget=run("recordingBudget()");
        for(const v of ["45,872,000","47,000","201 MiB","175 MiB","375 MiB","242 MiB"])
          assert.ok(budget.includes(v),v);
        run("refreshRecording(null);dirty=false");
      }
      if(kind==="ring"&&locale==="zh")await ringProjection(run("config"));
      else if(previews[kind]&&locale==="zh")projection(kind,config);
      for(const unit of ["false","true"]){
        run("nm="+unit+";select('objects',0)");
        assert.match(nodes.get("fields").innerHTML,/id="type"/);
        if(config.objects[0].params?.port_cells)assert.match(nodes.get("fields").innerHTML,/data-key="port_cells"/);
        run("select('domain',0)");
        assert.doesNotMatch(nodes.get("fields").innerHTML,/pml_model|PML model|PML 模型/);
        assert.match(nodes.get("fields").innerHTML,/id="yee_average"/);
        run("select('sources',0)");
        if(source.profile==="mode"){
          if(config.optical==="ring"){
            assert.match(nodes.get("fields").innerHTML,/基模|Mode 0/);
          }else assert.match(nodes.get("fields").innerHTML,/value="mode" selected/);
          assert.match(nodes.get("fields").innerHTML,/模式阶数|Mode order/);
          assert.match(nodes.get("fields").innerHTML,/主偏振|Primary E/);
        }
        run("select('detectors',0)");
        assert.doesNotMatch(nodes.get("fields").innerHTML,/data-field="component"/);
      }
      if(config.optical){
        // Changing temporal bandwidth must preserve the launch profile,
        // orientation, optical measurement type and fixed aperture.
        const expected=run("JSON.stringify(config.sources[0])");
        run('select("sources",0)');
        const alternate=source.waveform==="continuous"?"gaussian":"continuous";
        for(const waveform of [alternate,source.waveform]){
          run("fieldChanged")({target:{dataset:{field:"waveform"},type:"select-one",
            value:waveform,closest:()=>null}});
          await tick();
          assert.equal(run("config.optical"),kind);
          assert.equal(run("selectedItem().waveform"),waveform);
          assert.equal(run("selectedItem().profile"),source.profile);
          assert.equal(run("gridIssue(config)"),"");
        }
        assert.equal(run("JSON.stringify(config.sources[0])"),expected);
        run("dirty=false");
      }
    }
  }
  await run("openExample('ysplitter')");
  await tick();
  run('report={...config,components:["Ez"]};controls()');
  assert.match(nodes.get("output").innerHTML,/data-port="1"/);
  assert.doesNotMatch(nodes.get("output").innerHTML,/id="plane"/);
  await slicePage();
  run('plot=()=>{};$("output").onclick({target:{closest:()=>({dataset:{port:"1"}})}})');
  assert.equal(run("chart.detector"),1);
  assert.equal(run("chart.kind"),"trace");
  assert.match(run('resultPath("svg")'),/detector=1/);
  resultChannels();
  await run("openExample('sbend')");
  await tick();
  rejectedChanges();
  assert.equal(run('newSensor("detectors","line").component'),undefined);
  run("select('sources',0)");
  assert.equal(run("selectedItem().direction"),1);
  assert.equal(run("selectedItem().waveform"),"continuous");
  assert.match(nodes.get("fields").innerHTML,/value="y" selected/);
  assert.doesNotMatch(nodes.get("fields").innerHTML,/value="x"/);
  const edit=(field,value)=>{
    context.change={dataset:{field},value,type:"select-one",closest:()=>null};
    run("fieldChanged({target:change})");
  };
  for(const polarization of ["z","y"]){
    edit("polarization",polarization);
    assert.equal(run("selectedItem().profile"),"mode");
    assert.equal(run("selectedItem().polarization"),polarization);
    assert.equal(run("selectedItem().direction"),1);
  }
  edit("waveform","gaussian");
  assert.equal(run("selectedItem().profile"),"mode");
  assert.equal(run("selectedItem().direction"),1);
  run("delete selectedItem().direction; renderFields()");
  assert.match(nodes.get("fields").innerHTML,/value="0" selected/);
  edit("direction","-1");
  assert.equal(run("selectedItem().direction"),-1);
  edit("profile","gaussian");
  assert.equal(run("selectedItem().direction"),undefined);
  edit("waveform","continuous");
  assert.equal(run('sourceSummary(selectedItem())'),"Super-Gaussian · Continuous");
  edit("profile","mode");
  assert.equal(run("selectedItem().direction"),1);
  run("orientSource(selectedItem(),1)");
  assert.equal(run("selectedItem().polarization"),"x");
  assert.equal(run("selectedItem().size[1]"),1);
  assert.equal(run("sourceGeometry(selectedItem()).mode"),true);
  run("select('objects',0)");
  run('nm=true;fieldChanged({target:{dataset:{field:"param",key:"port_cells"},valueAsNumber:17*config.spacing_nm,type:"number",closest:()=>null}})');
  await tick();
  assert.equal(run("config.objects[0].params.port_cells"),17);
  assert.equal(run("dirty"),true);
  run("confirmAction=async()=>false");
  await run("openExample('mmi')");
  assert.equal(run("config.objects[0].type"),"sbend");
  run("dirty=false");
  await run("openExample('mzi')");
  await tick();
  const arm=run('config.objects.findIndex(o=>o.name==="Phase section")');
  assert.ok(arm>0);
  assert.ok(nodes.get("fields").innerHTML.includes('data-phase="'+arm+'"'));
  nodes.get("fields").onclick({target:{closest:()=>({dataset:{phase:arm}})}});
  const old=run("config.objects[0].n");
  run('fieldChanged({target:{dataset:{field:"n"},valueAsNumber:2.81,type:"number",closest:()=>null}})');
  assert.equal(run("selectedItem().n"),2.81);
  assert.equal(run("config.objects[0].n"),old);
  await meshPage();
  await manualAnalysis();
  await dimensionPage();
  await resultRecipes();
  await modeSections();
  await mirrorPage();
  ribSlices();
  coordinateReadout();
  await layoutPage();
  await scatteringPage();
  await conformalPage();
  await phaseFitPage();
  await refinementPage();
}

async function phaseFitPage(){
  const previous=context.fetch,flag=run("phaseFitSupport");
  const info={wavelength_nm:1550,min_index:1.44,max_index:3.48,min_fitted_index:1.4385,max_fitted_index:3.455};
  let submitted;
  context.fetch=async(url,options)=>{
    if(url!=="/api/validate")return previous(url,options);
    submitted=JSON.parse(options.body);
    return {ok:true,json:async()=>({estimated_mib:30,output_mib:1,phase_fit:submitted.phase_fit?info:null})};
  };
  const toggle=value=>run("fieldChanged")({target:{dataset:{field:"phase_fit"},value,type:"select-one",closest:()=>null}});
  for(const lang of ["en","zh"]){
    context.fitModel=structuredClone(examples.waveguide);
    run('locale="'+lang+'";phaseFitSupport=true;loadModel(fitModel);select("domain",0)');
    await tick();
    assert.match(nodes.get("fields").innerHTML,/id="phase_fit"[^>]+><option value="false" selected/);
    toggle("true");await tick();
    assert.equal(submitted.phase_fit,true);
    assert.equal(run("invalid"),"");
    run("renderFields()");
    assert.match(nodes.get("fields").innerHTML,/1\.4385 – 3\.455/);
    assert.match(nodes.get("fields").innerHTML,/1550 nm/);
    assert.match(run("phaseFitResult(config)"),/1550 nm/);
    run("config.background_k=.01;renderFields()");
    assert.match(nodes.get("fields").innerHTML,/id="phase_fit"[^>]+><option[^>]*>[^<]+<\/option><option value="true" selected disabled/);
    run("delete config.background_k");
    toggle("false");await tick();
    assert.equal(Object.hasOwn(submitted,"phase_fit"),false);
    run("config.sources.push({...config.sources[0],wavelength_nm:1500})");
    assert.match(run("phaseFitIssue(config)"),lang==="en"?/same center wavelength/:/同一中心波长/);
    run("config.mesh_regions=[{}]");
    assert.match(run("phaseFitIssue(config)"),lang==="en"?/uniform grid/:/均匀网格/);
  }
  context.fetch=previous;run("phaseFitSupport="+flag);
}

async function refinementPage(){
  const old=meshResponse;
  const {local,uniform}=mesh,actual=local.mesh,e=actual.edges_nm[1];
  const apiModel=structuredClone(local.config);
  Object.assign(apiModel,{shape:actual.shape,detectors:actual.detectors,
    sources:actual.sources,_mesh_edges_nm:actual.edges_nm});
  context.archived={shape:actual.shape,config:apiModel,design_config:local.config,spacing_nm:40};
  for(const lang of ["en","zh"]){
    meshResponse=mesh.original;
    context.baseModel=structuredClone(mesh.original.config);
    run('locale="'+lang+'";setupRefinement(true);loadModel(baseModel);select("domain",0)');
    await tick();
    assert.match(nodes.get("solver").innerHTML,lang==="zh"?/局部加密/:/Refinement/);
    run("openLocal();appendLocal()");
    assert.match(nodes.get("local-rules").innerHTML,/data-rule="factor"/);
    run('changeLocalField({dataset:{rule:"factor"},value:"4",closest:()=>({dataset:{row:0},querySelector:()=>({})})})');
    assert.equal(run("localDraft.rules[0].spacing_nm"),10);
    meshResponse=local;
    run("localDraft.rules=structuredClone(archived.design_config.mesh_regions)");
    await run("previewLocal()");
    assert.deepEqual(meshRequest.mesh_regions,local.config.mesh_regions);
    assert.equal(nodes.get("local-apply").disabled,false);
    assert.ok(nodes.get("local-plan").innerHTML.includes(actual.shape.join(" × ")));
    assert.equal(run("!!config.mesh_regions"),false);
    run("localChanged()");
    assert.equal(nodes.get("local-apply").disabled,true);
    await run("previewLocal()");await run("applyLocal()");
    assert.equal(run("invalid"),"");
    assert.equal(run("JSON.stringify(config.shape)"),JSON.stringify(local.config.shape));
    assert.equal(run("JSON.stringify(graph.refinement.shape)"),JSON.stringify(actual.shape));
    assert.equal(run("JSON.stringify(config).includes('_mesh_edges_nm')"),false);
    assert.equal(run("supportsRecording(config,'focus')"),false);
    assert.match(run("modeIssue(config,{})"),lang==="zh"?/均匀网格/:/uniform mesh/);
    assert.equal(run("sampleNm(archived.config._mesh_edges_nm[1],31,'Hy',1)"),e[31]);
    assert.equal(run("sampleNm(archived.config._mesh_edges_nm[1],31,'Ey',1)"),(e[31]+e[32])/2);
    run('report=archived;chart={kind:"field",plane:"xz",component:"Ey",index:31}');
    assert.equal(run("sliceInfo().position"),"y = "+Number(((e[31]+e[32])/2000).toPrecision(8))+" µm");
    assert.equal(run('defaultSlice("xz")'),actual.detectors[0].position[1]);
    assert.match(run("sliceInfo().context"),/0\.24, 2\.64/);
    assert.ok(run('profileCoordinates({axis:"x",component:"Ez",position:[0,31,20]})').includes("Y = "+Number(e[31].toPrecision(8))+" nm"));
    assert.throws(()=>run("requireMesh(config,null)"));
    run("openLocal();closeLocal()");await tick();
    assert.ok(run("localGrid(config)"));
    meshResponse=uniform;
    run("openLocal()");nodes.get("local-clear").onclick();
    await run("previewLocal()");await run("applyLocal()");
    assert.equal(run("localGrid(config)"),false);
    assert.equal(run("graph.refinement"),null);
    assert.deepEqual(meshRequest.mesh_regions,[]);
  }
  meshResponse=old;
}

async function conformalPage(){
  const change=value=>nodes.get("fields").onchange({target:{dataset:{field:"yee_average"},value,
    type:"select-one",closest:()=>null}});
  for(const lang of ["en","zh"]){
    context.inputModel=structuredClone(examples.waveguide);
    run('locale="'+lang+'";conformalSupport=true;mirrorSupport=true;loadModel(inputModel);select("domain",0)');
    const field=()=>nodes.get("fields").innerHTML;
    assert.match(field(),/value="tensor"/);
    const shape=run("JSON.stringify(config.shape)");
    change("tensor");
    assert.equal(run("config.conformal&&config.conformal_tensor"),true);
    assert.equal(run("JSON.stringify(config.shape)"),shape);
    assert.match(field(),lang==="zh"?/共形 · XY 耦合/:/Conformal · XY coupled/);
    assert.match(field(),/Ex.*Ey/);
    assert.match(run('gdsExportNote({mode:"slice"})'),lang==="zh"?/不含共形/:/omits conformal/);
    run('modeView.params=defaultMode(config,"x")');
    assert.doesNotMatch(run("modeSettings()"),/value="periodic"/);
    assert.match(run('modeIssue(config,{...modeView.params,boundary:"periodic"})'),/PEC/);
    assert.equal(run('modeIndexLabel({config,params:modeView.params})'),"√(1/Bxx)");
    change("conformal");
    assert.equal(run('config.conformal&&!("conformal_tensor" in config)'),true);
    change("true");
    assert.equal(run('config.yee_average&&!("conformal" in config)'),true);
    change("false");
    assert.equal(run('config.yee_average'),false);
    run('config.symmetry={y:-1};renderFields()');
    assert.match(field(),/value="conformal"\s+disabled/);
    run('delete config.symmetry;config.background_k=.01;renderFields()');
    assert.match(field(),/value="tensor"\s+disabled/);
    run('delete config.background_k;config.capture={kind:"rt"};renderFields()');
    assert.doesNotMatch(field(),/value="tensor"/);
    run('delete config.capture;config.shape[2]=33;renderFields()');
    assert.doesNotMatch(field(),/value="tensor"/);
    assert.match(field(),/value="conformal"/);
    await tick();
  }
}

async function scatteringPage(){
  const project=structuredClone(examples.waveguide);
  const [nx,ny]=project.shape;
  const spec={min_nm:1550,max_nm:1550,samples:1,ports:[
    {name:"port 1",x:24,y0:30,y1:ny-30,side:"left"},
    {name:"port 2",x:nx-25,y0:30,y1:ny-30,side:"right"}]};
  const previous=context.fetch;
  let last=null;
  context.fetch=async(url,options)=>{
    last={url,body:JSON.parse(options.body)};
    if(url==="/api/smatrix/suggest")return {ok:true,json:async()=>structuredClone(spec)};
    assert.equal(url,"/api/smatrix/validate");
    return {ok:true,json:async()=>({estimated_mib:250,output_mib:8})};
  };
  context.mockModel=project;
  run('config=mockModel;setupMatrix(true);smDraft=null;modeView.busy=false;pending=false;job=null;meshing=false;locale="en"');
  nodes.set("sm-map",{});
  await run("openMatrix()");
  assert.equal(last.url,"/api/smatrix/suggest");
  assert.ok(nodes.get("sm-editor").innerHTML.includes("independent launches"));
  assert.match(nodes.get("sm-editor").innerHTML,/193\.414\d+ THz/);
  assert.match(nodes.get("sm-editor").innerHTML,/X plane · Y span/);
  assert.match(nodes.get("sm-editor").innerHTML,/two cells outward/);
  assert.match(nodes.get("sm-editor").innerHTML,/data-sm-wave="continuous" aria-pressed="true"/);
  nodes.set("sm-summary",{});
  nodes.set("sm-time-window",{});
  const duration=valueAsNumber=>nodes.get("sm-editor").oninput({target:{dataset:{smField:"duration_fs"},valueAsNumber}});
  const dt=run("smDtFs(config)");
  for(const invalid of [NaN,0,dt,100001*dt]){
    duration(invalid);
    await assert.rejects(run("smRequest()"),/2–100000/);
  }
  for(const count of [2,100000,1000]){
    duration(count*dt);
    assert.equal((await run("smRequest()")).config.steps,count);
  }
  duration(1000.5*dt);
  assert.match(nodes.get("sm-summary").textContent,/2002 total steps/);
  assert.match(nodes.get("sm-time-window").textContent,/1001 steps/);
  const button=dataset=>({target:{closest:()=>({dataset})}});
  const click=nodes.get("sm-editor").onclick;
  duration(100000*dt);
  click(button({smAct:"extend"}));
  assert.equal((await run("smRequest()")).config.steps,100000);
  duration(70.1234);
  click(button({smAct:"extend"}));
  assert.equal(run("smDurationFs"),105.1851);
  click(button({smAct:"add"}));
  assert.equal(run("smDraft.ports.length"),3);
  click(button({smRemove:"2"}));
  click(button({smWave:"gaussian"}));
  assert.match(nodes.get("sm-editor").innerHTML,/data-sm-wave="gaussian" aria-pressed="true"/);
  assert.match(nodes.get("sm-editor").innerHTML,/Frequency sample count/);
  assert.match(nodes.get("sm-editor").innerHTML,/data-sm-field="duration_fs"[^>]+value="105\.1851"/);
  assert.match(nodes.get("sm-editor").innerHTML,/Δf \d+.* GHz/);
  await run("smSubmit(false)");
  assert.match(nodes.get("sm-status").textContent,/RAM 250 MiB · Results 8 MiB · Temp 0 MiB/);
  assert.equal(last.url,"/api/smatrix/validate");
  assert.equal(last.body.config.steps,Math.round(105.1851/dt));
  assert.equal(last.body.config.sources[0].waveform,"gaussian");
  assert.equal(last.body.spec.samples,101);
  assert.equal(last.body.spec.ports.length,2);
  assert.equal(run("config.sources[0].waveform"),project.sources[0].waveform);
  const frequencies=[190e12,193e12,196e12];
  const data={kind:"smatrix",config:project,spacing_nm:project.spacing_nm,
    spec:{...spec,ports:structuredClone(spec.ports),samples:3},
    real:frequencies.map(()=>[[0,.2],[.6,0]]),imag:frequencies.map(()=>[[0,.1],[.8,0]]),
    wavelength_nm:frequencies.map(f=>299792458e9/f),frequency_hz:frequencies,
    group_delay_s:frequencies.map(()=>[[null,3e-15],[4e-15,null]]),
    warnings:["质量警告 / Quality warning"]};
  data.spec.ports[0].name="<b>X</b>";
  context.mockMatrix=data;
  run('report=mockMatrix;shownId="job";showMatrix(report,shownId,"")');
  const html=nodes.get("output").innerHTML;
  assert.ok(html.includes("S21")&&html.includes("INTERCONNECT .dat")&&html.includes("Quality warning"));
  assert.ok(html.includes("&lt;b&gt;X")&&!html.includes("<b>X</b>"));
  assert.equal(run('smValue(report,0,1,0,"power")'),1);
  assert.equal(run('smValue(report,0,0,0,"delay")'),null);
  assert.ok(Math.abs(run('smValue(report,0,1,0,"delay")')-4)<1e-12);
  assert.match(html,/every frequency and port pair/);
  run('smResultChange({dataset:{smParam:"sample"},value:"0"})');
  assert.equal(run("smView.k"),2);
  assert.match(nodes.get("details").innerHTML,/196 THz/);
  run('smResultChange({dataset:{smParam:"metric"},value:"delay"})');
  assert.match(nodes.get("output").innerHTML,/Delay · fs/);
  await run('smResultButton({dataset:{smPair:"0,1"}})');
  assert.ok(nodes.get("output").innerHTML.includes("S12"));
  run('locale="zh";showMatrix(report,shownId,"")');
  assert.ok(nodes.get("output").innerHTML.includes("质量警告"));
  assert.match(nodes.get("output").innerHTML,/群时延 · fs/);
  assert.match(nodes.get("details").innerHTML,/诊断 · 196 THz/);
  run('smRender()');
  assert.match(nodes.get("sm-editor").innerHTML,/次独立激励/);
  context.volumeMatrixModel=volumes.waveguide;
  const nz=volumes.waveguide.shape[2],pml=volumes.waveguide.pml;
  for(const p of spec.ports)Object.assign(p,{z0:pml,z1:nz-pml});
  run('config=volumeMatrixModel;smDraft=null;locale="en"');
  await run("openMatrix()");
  const volumeEditor=nodes.get("sm-editor").innerHTML;
  assert.match(volumeEditor,/XY top projection/);
  assert.match(volumeEditor,/YZ · P2/);
  assert.match(volumeEditor,/data-sm-field="z0"/);
  assert.match(volumeEditor,/data-sm-field="z1"/);
  assert.ok(Math.abs(run("smDtFs(config)")-.99*volumes.waveguide.spacing_nm/(299.792458*Math.sqrt(3)))<1e-14);
  await run("smSubmit(false)");
  assert.equal(last.body.spec.ports[1].z1,nz-pml);
  assert.equal(last.body.config.steps,volumes.waveguide.steps);
  context.fetch=previous;
}
main().catch(error=>{console.error(error);process.exitCode=1});
