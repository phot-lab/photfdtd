"use strict";
// Convert the server's sampled material mask into visible rectangular faces.
// A boundary is emitted only where material meets air. Identical neighbours
// merge into one face before projection, so rotation never rebuilds the mesh.
function maskFaces({shape,runs},extruded=false){
  // GDS masks are constant along Z. Normalized faces for a single layer
  // extrude exactly across the object without allocating a full 3D volume.
  if(extruded)shape=[shape[0],shape[1],1];
  const [nx,ny,nz]=shape, stride=[ny*nz,nz,1], voxels=new Uint8Array(nx*ny*nz),result=[];
  for(const [x,y,z,count,id] of runs){
    const offset=(x*ny+y)*nz+z;
    voxels.fill(id,offset,offset+(extruded?1:count));
  }
  for(let side=0;side<6;side++){
    const n=side>>1,u=(n+1)%3,v=(n+2)%3,normal=side%2?1:-1;
    const width=shape[u],height=shape[v],mask=new Uint8Array(width*height);
    for(let layer=0;layer<shape[n];layer++){
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const i=layer*stride[n]+x*stride[u]+y*stride[v];
        mask[y*width+x]=layer+normal>=0&&layer+normal<shape[n]&&voxels[i+normal*stride[n]]?0:voxels[i];
      }
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const i=y*width+x,id=mask[i];if(!id)continue;
        let w=1,h=1;
        while(x+w<width&&mask[i+w]===id)w++;
        rows:while(y+h<height){
          for(let j=0;j<w;j++)if(mask[i+h*width+j]!==id)break rows;
          h++;
        }
        for(let j=0;j<h;j++)mask.fill(0,i+j*width,i+j*width+w);
        const vertices=[[0,0],[w,0],[w,h],[0,h]].map(([dx,dy])=>{
          const p=[];p[n]=(layer+side%2)/shape[n];p[u]=(x+dx)/width;p[v]=(y+dy)/height;return p;
        });
        result.push({vertices,side,id});
      }
    }
  }
  return result;
}
// Preserve the solver mask when an optional analytical outline is absent
// or malformed. A failed outline request must not leave detached leads.
function previewGeometry(data,obj,meshOnly=false){
  if(!Array.isArray(data?.shape)||data.shape.length!==3||
     !data.shape.every((n,i)=>Number.isInteger(n)&&n>0&&n<=obj.size[i])||
     !Array.isArray(data.runs)||!data.runs.length){
    throw Error(T("未取得有效的器件网格","Missing or invalid device grid"));
  }
  const outlines=data.outlines;
  const ring=obj.type==="ring"&&obj.params?.port_cells&&(obj.axis||"x")==="x";
  const valid=Array.isArray(outlines)&&outlines.length>0&&(!ring||outlines.length===4)&&
    outlines.every(poly=>Array.isArray(poly)&&poly.length>=3&&poly.every(point=>
      Array.isArray(point)&&point.length===2&&point.every(Number.isFinite)));
  const extruded=obj.type==="gds"&&data.runs.every(run=>run[2]===0&&run[3]===data.shape[2]);
  return {shape:data.shape,faces:maskFaces(data,extruded),sampled:data.shape.some((n,i)=>n<obj.size[i]),
    outlines:valid&&!meshOnly?outlines:undefined,
    fallback:meshOnly||(!valid&&!!(ring||outlines))};
}
// Orthographic projection in grid coordinates. All geometry uses a single
// scale on X/Y/Z, independent of the browser's backing-store resolution.
class ModelView {
  constructor(canvas, select) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.select = select;
    this.flags = {grid:true, tags:true, pml:false};
    this.tooltip = document.getElementById("hover");
    this.display="outline";
    document.getElementById("preview-note").onclick=()=>this.retryPreview();
    document.getElementById("display").onclick=event=>{
      const button=event.target.closest("button");if(!button)return;
      this.display=button.dataset.display;this.draw();
    };
    this.view("3D");
    new ResizeObserver(()=>this.draw()).observe(canvas);
    canvas.addEventListener("pointerdown", event=>{
      if (event.button > 1) return;
      this.clearPointer();
      canvas.setPointerCapture(event.pointerId);
      this.drag = [event.offsetX,event.offsetY,this.a,this.b,this.x,this.y,event.shiftKey||event.button===1];
    });
    canvas.addEventListener("pointerenter",event=>{
      if(!this.drag)this.showPointer(event.offsetX,event.offsetY);
    });
    canvas.addEventListener("pointermove", event=>{
      const x=event.offsetX,y=event.offsetY;
      if(!this.drag){
        this.showPointer(x,y);
        return;
      }
      const [sx,sy,a,b,px,py,move] = this.drag;
      if(move){
        this.x=px+x-sx; this.y=py+y-sy;
        this.pointer=[x,y];
      }else if(Math.hypot(x-sx,y-sy)>3){
        this.a=a+(x-sx)*.009;
        this.b=Math.max(-Math.PI/2,Math.min(Math.PI/2,b+(y-sy)*.008));
        this.markView("3D");
      }
      this.draw();
    });
    canvas.addEventListener("pointerup", event=>{
      if(this.drag && Math.hypot(event.offsetX-this.drag[0],event.offsetY-this.drag[1])<4){
        const item=this.hit(event.offsetX,event.offsetY);
        if(item) this.select(item.list,item.index);
      }
      this.drag=null;
      if(event.pointerType!=="touch")this.showPointer(event.offsetX,event.offsetY);
      else this.clearPointer();
    });
    canvas.addEventListener("pointercancel",()=>{this.drag=null;this.clearPointer()});
    canvas.addEventListener("pointerleave",()=>this.clearPointer());
    canvas.addEventListener("dblclick",()=>this.fit());
    canvas.addEventListener("wheel",event=>{
      event.preventDefault();
      this.pointer=[event.offsetX,event.offsetY];
      this.zoomBy(Math.exp(-event.deltaY*.001),event.offsetX,event.offsetY);
    }, {passive:false});
    canvas.addEventListener("keydown",event=>{
      if(event.key==="Home") this.fit();
      else if(event.key==="+"||event.key==="=") this.zoomBy(1.2);
      else if(event.key==="-") this.zoomBy(1/1.2);
      else if(event.key.startsWith("Arrow")){
        event.preventDefault();
        this.a+=({ArrowLeft:-.1,ArrowRight:.1}[event.key]||0);
        this.b=Math.max(-Math.PI/2, Math.min(Math.PI/2,this.b+({ArrowUp:.1,ArrowDown:-.1}[event.key]||0)));
        this.markView("3D");this.draw();
      }
    });
  }
  clearPointer(){
    this.pointer=null;
    this.tooltip.hidden=true;
    this.canvas.style.cursor="";
  }
  showPointer(x,y){
    if(!this.w||!this.h||x<0||y<0||x>this.w||y>this.h){this.clearPointer();return}
    this.pointer=[x,y];
    const coords=this.coordinates?.(x,y);
    const item=this.drag?null:this.hit(x,y);
    this.canvas.style.cursor=this.drag?"grabbing":item?"pointer":"grab";
    const tip=this.tooltip;
    tip.hidden=!coords&&!item;
    if(tip.hidden)return;
    // Coordinate readout describes the pointer, even over empty space or a
    // callout. Hit testing contributes only the object name and click target.
    const content=[coords,item?.description].filter(Boolean).join("\n");
    if(tip.textContent!==content)tip.textContent=content;
    const tw=tip.offsetWidth,th=tip.offsetHeight;
    const left=x+14+tw<=this.w-6?x+14:x-14-tw;
    const top=y-12-th>=6?y-12-th:y+14;
    tip.style.left=Math.max(6,Math.min(left,this.w-tw-6))+"px";
    tip.style.top=Math.max(6,Math.min(top,this.h-th-6))+"px";
  }
  markView(name){
    document.querySelectorAll("[data-view]").forEach(b=>{
      const current=b.dataset.view===name;
      b.classList.toggle("active",current);b.setAttribute("aria-pressed",current);
    });
  }
  retryPreview(){
    if(!this.config)return;
    for(const o of this.config.objects){
      const entry=this.meshes.get(o);
      if(entry?.error||entry?.fallback)this.meshes.delete(o);
    }
    this.set(this.config,this.selection);
  }
  async loadPreview(o,entry){
    const current=()=>this.meshes.get(o)===entry&&this.config.objects.includes(o);
    if(!current())return;
    try{
      const data=await api("/api/preview",o);
      if(!current())return;
      Object.assign(entry,previewGeometry(data,o));
    }catch(error){
      if(!current())return;
      if(o.params?.port_cells&&(o.axis||"x")==="x"){
        try{
          const data=await api("/api/preview?mesh=1",o);
          if(!current())return;
          Object.assign(entry,previewGeometry(data,o,true));
        }catch(gridError){
          if(!current())return;
          entry.error=gridError.message;
        }
      }else entry.error=error.message;
    }
    this.draw();
  }
  set(config, selection){
    if(this.config!==config)this.refinement=null;
    if(this.config!==config)this.config?.objects.forEach(o=>clearTimeout(this.meshes.get(o)?.timer));
    this.config=config;this.selection=selection;
    const flat=["YZ","XZ","XY"][config.shape.indexOf(1)];
    for(const btn of document.querySelectorAll("[data-view]")){
      btn.disabled=!!flat&&btn.dataset.view!=="3D"&&btn.dataset.view!==flat;
    }
    if(flat!==this.flatView)this.view(flat||"3D");
    this.flatView=flat;
    this.meshes??=new WeakMap();
    config.objects.forEach(o=>{
      if(o.type==="waveguide"||o.type==="box"){this.meshes.delete(o);return}
      const key=JSON.stringify([o.type,o.size,o.axis,o.params]);
      const previous=this.meshes.get(o);
      if(previous?.key===key)return;
      clearTimeout(previous?.timer);
      const entry={key};
      this.meshes.set(o,entry);
      entry.timer=setTimeout(()=>this.loadPreview(o,entry),120);
    });
    this.draw();
  }
  view(name){
    const [a,b] = ({"3D":[31,29],XY:[0,90],XZ:[0,0],YZ:[90,0]})[name];
    this.a=a*Math.PI/180; this.b=b*Math.PI/180;
    this.markView(name); this.fit();
  }
  fit(){this.x=this.y=0;this.zoom=1;this.fitAngles=[this.a,this.b];this.draw()}
  zoomBy(f,x,y){
    const cx=this.canvas.clientWidth/2,cy=this.canvas.clientHeight*.51;
    const next=Math.min(40,Math.max(.2,this.zoom*f));
    this.x+=((x??cx)-this.x-cx)*(1-next/this.zoom);
    this.y+=((y??cy)-this.y-cy)*(1-next/this.zoom);
    this.zoom=next;this.draw();
  }
  hit(x,y){
    const point=this.ctx.getTransform().a;
    this.ctx.save();this.ctx.lineWidth=14;
    const result=this.targets?.findLast(t=>t.stroke?this.ctx.isPointInStroke(t.path,x*point,y*point):this.ctx.isPointInPath(t.path,x*point,y*point,t.rule||"nonzero"));
    this.ctx.restore();return result;
  }
  draw(){
    if(!this.config||this.queued) return;
    this.queued=requestAnimationFrame(()=>{ this.queued=0; this.render() });
  }
  render(){
    const canvas=this.canvas, ctx=this.ctx, c=this.config;
    const w=this.w=canvas.clientWidth,h=this.h=canvas.clientHeight;
    if(!w||!h){this.clearPointer();return}
    const ratio=Math.min(2,window.devicePixelRatio||1);
    if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
      canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    ctx.lineJoin=ctx.lineCap="round";
    const [nx,ny,nz]=c.shape, shape=c.shape, dx=c.spacing_nm;
    const refined=this.refinement;
    const sa=Math.sin(this.a), ca=Math.cos(this.a), sb=Math.sin(this.b), cb=Math.cos(this.b);
    const axes=[[ca,sa*sb,sa*cb],[sa,-ca*sb,-ca*cb],[0,-cb,sb]];
    const normal=shape.indexOf(1),planar=normal>=0;
    const facing=axes.findIndex(axis=>Math.abs(axis[2])>.999999);
    const gridNormal=planar?normal:facing>=0?facing:2;
    const [u,v]=[0,1,2].filter(i=>i!==gridNormal);
    // Lock the fit scale until an explicit fit/view change. Rotation
    // otherwise changes the apparent size and zoom under the pointer.
    const [a,b]=this.fitAngles;
    const span=axis=>axis===0?nx*Math.abs(Math.cos(a))+ny*Math.abs(Math.sin(a)):
      (ny*Math.abs(Math.cos(a))+nx*Math.abs(Math.sin(a)))*Math.abs(Math.sin(b))+nz*Math.abs(Math.cos(b));
    const s=this.zoom*Math.min((w-Math.min(.19*w,155))/span(0),(h-Math.min(h*.38,158))/span(1));
    const ox=w/2+this.x,oy=h*.51+this.y;
    const project=([x,y,z])=>{
      x-=nx/2;y-=ny/2;z-=nz/2;
      return [ox+s*(x*ca+y*sa),oy+s*(x*sa*sb-y*ca*sb-z*cb),x*sa*cb-y*ca*cb+z*sb];
    };
    // Invert the two projected basis vectors. A planar model has a unique
    // plane even when tilted. A volume has no unique depth in an oblique view.
    const [ux,uy]=axes[u],[vx,vy]=axes[v],det=ux*vy-uy*vx;
    const physical=t=>Number((t*dx).toFixed(4));
    const snap=t=>Math.abs(t-Math.round(t))<1e-9?Math.round(t):t;
    this.coordinates=(planar?Math.abs(det)>1e-8:Math.abs(det)>1-1e-12)?(x,y)=>{
      const a=snap(shape[u]/2+((x-ox)*vy-(y-oy)*vx)/(s*det));
      const b=snap(shape[v]/2+((y-oy)*ux-(x-ox)*uy)/(s*det));
      if(a<0||a>shape[u]||b<0||b>shape[v])return "";
      // At the high exterior face, the last cell is the only adjacent cell.
      if(refined){
        const eu=refined.edges_nm[u],ev=refined.edges_nm[v];
        const i=meshIndex(eu,a*dx),j=meshIndex(ev,b*dx);
        const center=(e,k)=>meshNumber((e[k]+e[k+1])/2);
        return `${"XYZ"[u]} = ${physical(a)} nm · ${"XYZ"[v]} = ${physical(b)} nm\n`+
          `${T("求解网格","Solver grid")} [${i}, ${j}] · ${T("中心","center")} (${center(eu,i)}, ${center(ev,j)}) nm`;
      }
      const i=Math.min(shape[u]-1,Math.floor(a)),j=Math.min(shape[v]-1,Math.floor(b));
      return `${"XYZ"[u]} = ${physical(a)} nm · ${"XYZ"[v]} = ${physical(b)} nm\n`+
        `[${i}, ${j}] · ${T("中心","center")} (${physical(i+.5)}, ${physical(j+.5)}) nm`;
    }:null;
    const layer=this.selection;
    const selected=(key,i)=>layer.list===key&&layer.index===i;
    this.targets=[];
    const path=(points,closed=false)=>{
      const p=new Path2D();
      points.forEach(([x,y],i)=>i?p.lineTo(x,y):p.moveTo(x,y));
      if(closed)p.closePath();
      return p;
    };
    function paint(p,stroke,width,fill,dash=[],rule="nonzero"){
      if(fill){ctx.fillStyle=fill;ctx.fill(p,rule)}
      if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke(p)}
      ctx.setLineDash([]); return p;
    }
    function line(a,b,color,width=1,dash=[]){ paint(path([a,b]),color,width,null,dash) }
    function dot(pt,r,fill,stroke,width=1){
      const p=new Path2D(); p.arc(pt[0],pt[1],r,0,Math.PI*2);return paint(p,stroke,width,fill);
    }
    function text(t,x,y,color,size=12,weight=500,align="center"){
      ctx.save();ctx.fillStyle=color;ctx.font=`${weight} ${size}px "Segoe UI","Microsoft YaHei UI",sans-serif`;
      ctx.textAlign=align;ctx.textBaseline="middle";ctx.fillText(t,x,y);ctx.restore();
    }
    function length(nm){return nm>=1000?+(nm/1000).toFixed(4)+" μm":+nm.toFixed(3)+" nm"}
    function corners(start,size){
      return Array.from({length:8},(_,i)=>project(start.map((x,j)=>x+((i>>j)&1)*size[j])));
    }
    const box=corners([0,0,0],shape);
    const faces=[[0,2,6,4],[1,3,7,5],[0,1,5,4],[2,3,7,6],[0,1,3,2],[4,5,7,6]];
    function visible(k){return axes[k>>1][2]*(k%2?1:-1)>1e-6}
    function frame(vertices,color,width,dash=[]){
      for(let i=0;i<8;i++)for(let bit=1;bit<=4;bit*=2)
        if(!(i&bit))line(vertices[i],vertices[i|bit],color,width,dash);
    }
    if(this.flags.grid&&!refined){
      // Grid marks sit on the lower domain plane. Powers of two avoid
      // drawing thousands of indistinguishable lines on zoomed-out views.
      const stride=2**Math.max(0,Math.ceil(Math.log2(20/s)));
      const depth=planar?.5:axes[gridNormal][2]<0?shape[gridNormal]:0;
      for(const axis of [u,v]){
        const other=axis===u?v:u;
        for(let step=0;step<=shape[axis];step+=stride){
          const a=[0,0,0];a[axis]=step;a[gridNormal]=depth;
          const b=[...a];b[other]=shape[other];
          line(project(a),project(b),step%(stride*4)?"#d7e5ef":"#cadde9",.8);
        }
      }
    }
    const highlight=layer.list==="domain";
    for(let k=0;k<6;k++) if(visible(k)){
      paint(path(faces[k].map(i=>box[i]),true),null,0,["#5eb3de12","#71b9e017","#94cfea0b"][k>>1]);
    }
    frame(box,highlight?"#2388b8":"#90b2c8",highlight?1.55:1);
    // Draw the physical half-domain, excluding any extra Yee guard samples.
    // The original box, geometry, picking and coordinate transform stay full size.
    const mirror=highlight?mirrorAxes(c):[];
    const retained=mirror.length?corners([0,0,0],shape.map((n,i)=>mirror.includes("xyz"[i])?n/2:n)):null;
    if(retained){
      for(let k=0;k<6;k++)if(visible(k)){
        paint(path(faces[k].map(i=>retained[i]),true),null,0,"#2564b51a");
      }
    }
    if(this.flags.tags && w>=450){
      // Locate the outermost projected edge along each axis.
      for(let j=0;j<3;j++){
        const [ux,uy]=axes[j],d=Math.hypot(ux,uy);
        if(d*s*shape[j]<73)continue;
        let px=-uy/d,py=ux/d;
        if((j===2&&px<0)||(j!==2&&py<0)){px*=-1;py*=-1}
        let best=-Infinity,index=0;
        box.forEach(([x,y],i)=>{
          const distance=x*px+y*py;
          if(distance>best&&!(i&(1<<j))){index=i;best=distance}
        });
        const a=box[index],b=box[index|(1<<j)];
        const offset=(p,r)=>[p[0]+r*px,p[1]+r*py];
        line(offset(a,16),offset(b,16),"#94acbf",.9);
        for(const p of [a,b]){
          line(offset(p,7),offset(p,21),"#94acbf",.9);
          dot(offset(p,16),1.45,"#829bb0");
        }
        const m=offset([(a[0]+b[0])/2,(a[1]+b[1])/2],29);
        ctx.save();ctx.translate(...m);ctx.rotate(Math.atan2(uy,ux)+(ux<0?Math.PI:0));
        text(length(shape[j]*dx),0,0,"#577188");ctx.restore();
      }
    }
    const queue=[];
    const addLabel=(pt,key,index,name,color,align,description,below=key==="objects")=>{
      if(this.flags.tags&&(c[key].length<=8||selected(key,index)))queue.push({pt,key,index,name,color,align,description,below});
    };
    let sampled=false,previewError="",pending=false;
    const fallback=c.objects.some(o=>this.meshes.get(o)?.fallback);
    const palette=[[175,67],[209,67],[242,53],[154,56],[193,79]];
    const analytic=normal===2&&c.objects.some(o=>this.meshes.get(o)?.outlines?.length);
    const cellsView=this.display==="cells"||!analytic||fallback;
    if(planar){
      const toScreen=(x,y)=>{
        const point=[.5,.5,.5];point[u]=x;point[v]=y;
        return project(point);
      };
      // Paths in the same material share one fill. A lead and its taper
      // therefore meet without doubled strokes, hairlines or false end caps.
      const materials=[];
      const missing=c.objects.filter(o=>o.type==="ring"&&!this.meshes.get(o)?.faces);
      c.objects.forEach((o,i)=>{
        const mesh=this.meshes.get(o),lx=o.size[u],ly=o.size[v];
        if(mesh&&!mesh.faces){
          if(mesh.error)previewError=mesh.error;else pending=true;
          const x=o.start[u],y=o.start[v];
          paint(path([[x,y],[x+lx,y],[x+lx,y+ly],[x,y+ly]].map(([a,b])=>toScreen(a,b)),true),mesh.error?"#bd5d48":"#8da5b3",1,null,[5,4]);
          return;
        }
        // A failed or pending ring has no trusted bus geometry yet.
        // Hide its four connecting stubs until the body arrives.
        if(o.type==="waveguide"&&missing.some(b=>
          (o.start[u]+lx===b.start[u]||o.start[u]===b.start[u]+b.size[u])&&
          o.start[v]>=b.start[v]&&o.start[v]+ly<=b.start[v]+b.size[v]))return;
        sampled||=mesh?.sampled;
        const top=mesh?.faces.filter(f=>f.side===2*normal+1);
        const lowerLeft=([x,y])=>toScreen(o.start[u]+x,o.start[v]+y);
        const combined=new Path2D();
        // Merged mask rings use parity within one object. Never cancel
        // overlaps between stacked layers or other objects of the same n.
        const rule=o.type==="gds"&&!cellsView&&mesh?.outlines?.length?"evenodd":"nonzero";
        const add=(coords,id)=>{
          const contour=path(coords.map(lowerLeft),true);
          combined.addPath(contour);
          const key=[id===2?o.n2:o.n,id===2?0:o.k||0].join();
          const group=rule==="evenodd"?o:key;
          if(materials.at(-1)?.group!==group)materials.push({key,group,rule,contour:new Path2D()});
          materials.at(-1).contour.addPath(contour);
        };
        if(!mesh)add([[0,0],[lx,0],[lx,ly],[0,ly]],1);
        else if(!cellsView&&mesh.outlines?.length){
          for(const points of mesh.outlines)add(points,1);
        }else{
          for(const {vertices:points,id} of top){
            // The Y-normal face's local winding is Z then X. Normalize
            // its winding so an overlapping XZ rectangle cannot cancel it.
            const x0=lx*points[0][u],x1=lx*points[2][u];
            const y0=ly*points[0][v],y1=ly*points[2][v];
            add([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],id);
          }
        }
        const description=`${exampleName(o.name)} · n = ${+o.n.toPrecision(6)}`;
        this.targets.push({path:combined,list:"objects",index:i,description,rule});
        if(selected("objects",i)||c.objects.length===1){
          // Anchor on a genuine occupied cell in a branch, never in the gap.
          let anchor=[lx*.45,ly/2],distance=Infinity;
          for(const {vertices:points} of top||[]){
            const x=Math.max(points[0][u]*lx+.5,Math.min(points[2][u]*lx-.5,lx*.4));
            const y=(points[0][v]+points[2][v])*ly/2;
            const d=Math.hypot(x-lx*.4,y-ly/2);
            if(d<distance){distance=d;anchor=[x,y]}
          }
          addLabel(lowerLeft(anchor),"objects",i,exampleName(o.name),"#117e85",1,description);
        }
      });
      const colors=new Map();
      for(const {key,contour,rule} of materials){
        if(!colors.has(key))colors.set(key,palette[colors.size%palette.length]);
        const [hue,saturation]=colors.get(key);
        paint(contour,null,0,`hsl(${hue} ${saturation}% 43%)`,[],rule);
      }
      if(cellsView&&this.flags.grid&&!refined&&s>=6){
        for(let i=0;i<=shape[u];i++)line(toScreen(i,0),toScreen(i,shape[v]),"#749fbd60",.6);
        for(let i=0;i<=shape[v];i++)line(toScreen(0,i),toScreen(shape[u],i),"#749fbd60",.6);
      }
    }else c.objects.map((o,i)=>({o,i,mid:project(o.start.map((x,j)=>x+o.size[j]/2))}))
      .sort((a,b)=>a.mid[2]-b.mid[2]).forEach(({o,i,mid})=>{
        const verts=corners(o.start,o.size),[hue,sat]=palette[i%palette.length];
        const description=`${exampleName(o.name)} · ${o.material?o.material+" · ":""}n = ${+o.n.toPrecision(6)}`;
        const on=selected("objects",i);
        const edge=`hsl(${hue} ${sat}% 30%)`;
        const mesh=this.meshes?.get(o);
        if(mesh){
          if(!mesh.faces){
            if(mesh.error)previewError=mesh.error;else pending=true;
            frame(verts,mesh.error?"#bc6058":"#55869e",1.4,[5,3]);return;
          }
          sampled||=mesh.sampled;
          const planes=[];
          for(const {vertices,id,side} of mesh.faces){
            if(!visible(side))continue;
            const points=vertices.map(v=>project(v.map((a,j)=>o.start[j]+a*o.size[j])));
            planes.push({points,side,id,z:(points[0][2]+points[2][2])/2});
          }
          planes.sort((a,b)=>a.z-b.z);
          const combined=new Path2D();
          for(const {points,side,id} of planes){
            const light=[36,44,58][side>>1];
            const fill=id===2?`hsl(217 62% ${light+12}%)`:`hsl(${hue} ${sat}% ${light}%)`;
            const p=path(points,true);paint(p,fill,.75,fill);
            combined.addPath(p);
          }
          this.targets.push({path:combined,list:"objects",index:i,description});
          addLabel(mid,"objects",i,exampleName(o.name),edge,1,description);
          return;
        }
        for(let k=0;k<6;k++)if(visible(k)){
          const pts=faces[k].map(v=>verts[v]),l=[34,43,58][k>>1];
          const gradient=ctx.createLinearGradient(pts[0][0],pts[0][1],pts[2][0],pts[2][1]);
          gradient.addColorStop(0,`hsl(${hue} ${sat}% ${l-4}%)`);
          gradient.addColorStop(.5,`hsl(${hue+3} ${sat}% ${l+6}%)`);
          gradient.addColorStop(1,`hsl(${hue+5} ${sat}% ${l-6}%)`);
          const p=paint(path(pts,true),edge,on?1.5:.9,gradient);
          this.targets.push({path:p,list:"objects",index:i,description});
        }
        if(on && this.flags.grid&&!refined){
          const stride = 2**Math.max(0,Math.ceil(Math.log2(11/s)));
          for(let k=0;k<6;k++)if(visible(k)){
            const normal=k>>1;
            for(let j=0;j<3;j++)if(j!==normal){
              const start=[...o.start],cross=3-j-normal;
              start[normal]+=k%2?o.size[normal]:0;
              for(let v=stride;v<o.size[j];v+=stride){
                start[j]=o.start[j]+v;const end=[...start];end[cross]+=o.size[cross];
                line(project(start),project(end),"#ffffff38",.7);
              }
            }
          }
        }
        // Shift the guide callout along its longest projected axis so a
        // central probe remains selectable even on narrow viewports.
        const spans=o.size.map((n,j)=>n*Math.hypot(axes[j][0],axes[j][1]));
        const longAxis=spans.indexOf(Math.max(...spans));
        const anchor=o.type==="waveguide"?project(o.start.map((x,j)=>
            x+o.size[j]*(j===longAxis?.76:.5))):mid;
        addLabel(anchor,"objects",i,exampleName(o.name),edge,1,description);
      });
    // The base mesh anchors geometry. Actual Yee boundaries are in nm.
    // In oblique 3D show the XY reference plane only to avoid false depth.
    if(refined&&this.flags.grid){
      const depth=planar?.5:axes[gridNormal][2]<0?shape[gridNormal]:0;
      for(const axis of [u,v]){
        const other=axis===u?v:u;
        const edges=refined.edges_nm[axis],pixelsPerNm=s*Math.hypot(axes[axis][0],axes[axis][1])/dx;
        for(let i=0;i<edges.length;){
          const x=edges[i];
          const a=[0,0,0];a[axis]=x/dx;a[gridNormal]=depth;
          const b=[...a];b[other]=shape[other];
          line(project(a),project(b),"#164d743d",.7);
          // Skip indistinguishable boundaries at the current zoom level.
          const next=x+2/pixelsPerNm;
          if(next>edges.at(-1))break;
          i++;
          if(edges[i]<next){
            i=meshIndex(edges,next);
            if(edges[i]<next)i++;
          }
        }
      }
    }
    // Draw after solids so a substrate spanning the domain cannot hide
    // the absorbing layers. Subtract projected silhouettes in one pass.
    const showPml=this.flags.pml&&c.pml>0;
    if(showPml){
      const pad=shape.map((_,i)=>axisPml(c,i));
      const inner=corners(pad,shape.map((n,i)=>n-2*pad[i]));
      const band=new Path2D();
      for(let k=0;k<6;k++)if(visible(k)){
        for(const hull of [box,inner])band.addPath(path(faces[k].map(i=>hull[i]),true));
      }
      ctx.fillStyle="#41587633";ctx.fill(band,"evenodd");
      const edge=(color,width)=>{
        if(facing<0)frame(inner,color,width,[4,4]);
        else {
          const face=faces[2*facing+Number(axes[facing][2]>0)];
          paint(path(face.map(i=>inner[i]),true),color,width,null,[4,4]);
        }
      };
      edge("#ffffffdb",3);
      edge("#40556c",1.5);
    }
    if(retained){
      const color="#245b9f",dash=[7,4];
      if(facing<0)frame(retained,color,1.6,dash);
      else {
        const face=faces[2*facing+Number(axes[facing][2]>0)];
        paint(path(face.map(i=>retained[i]),true),color,1.7,null,dash);
      }
    }
    if(planar&&normal===2&&layer.list==="analysis"&&c.analysis){
      const a=c.analysis;
      const marker=(x,caption)=>{
        if(!Number.isFinite(x))return;
        const base=project([x,c.pml+.5,.5]),end=project([x,ny-c.pml-.5,.5]);
        paint(path([base,end]),"#475e95",1.5,null,[5,4]);
        text(caption,end[0],end[1]-9,"#354d7f",12);
      };
      if(a.kind==="focus"){
        marker(a.exit_x,T("出射面","Exit"));
        marker(c.detectors[a.plane]?.position[0],T("观测面","Profile"));
        const origin=project([a.exit_x,a.axis_y+.5,.5]);
        const target=project([a.exit_x+a.focus_nm/dx,a.axis_y+.5,.5]);
        line(origin,target,"#b45309",1.5);dot(target,4,"#da7b19","white");
      }
      if(a.kind==="rt"){
        marker(c.detectors[a.reflection]?.position[0]+.5,"R");
        marker(c.detectors[a.transmission]?.position[0]+.5,"T");
      }
    }
    for(const list of ["sources","detectors"]){
      const source=list==="sources",color=source?"#eb8620":"#8159cf";
      c[list].forEach((item,i)=>{
        const role=source?"":analysisRole(c,i)||T("探测器","Probe");
        const delta=(item.size||[1,1,1]).map(n=>n-1);
        // Cell i occupies [i, i+1] in the design coordinates. Its sample
        // lies at i+1/2, for both point markers and line/plane endpoints.
        const origin=item.position.map((v,a)=>{
          const mapped=refined?.[list]?.[i];
          if(mapped&&shape[a]>1){
            const e=refined.edges_nm[a],start=mapped.position[a],n=mapped.size?.[a]??1;
            const component=source?"E"+mapped.polarization:mapped.component;
            if(n===1)return sampleNm(e,start,component,a)/dx;
            delta[a]=(e[start+n]-e[start])/dx;
            return e[start]/dx;
          }
          // Modal planes show their whole aperture. A scalar tangential
          // E point or line on a mirror axis lies on integer Yee nodes.
          const face=source&&item.type!=="plane"&&c.symmetry?.["xyz"[a]]&&item.polarization!=="xyz"[a];
          return v+(face?0:.5);
        });
        if(!source&&focusPlane(c,i))origin[0]=item.position[0];
        const p=project(origin.map((u,j)=>u+delta[j]/2)),[x,y]=p;
        const excitation=source?["E"+item.polarization,directionLabel(item,shape,c.pml),sourceProfile(item)].filter(Boolean).join(" · "):"";
        const desc=source?`${item.name} · ${excitation} · ${temporalProfile(item)} · ${item.wavelength_nm} nm`:`${item.name} · E, H${item.type==="current"?", Iᶻ":""}`;
        if(planar&&delta.filter(Boolean).length===1){
          const a=project(origin),b=project(origin.map((v,j)=>v+delta[j]));
          line(a,b,"#ffffffeb",4);line(a,b,color,2);
          for(const pt of [a,b])dot(pt,2.5,color,"white");
          dot(p,selected(list,i)?6:4,color,"white",1.5);
          const hit=path([a,b]);
          this.targets.push({path:hit,stroke:true,list,index:i,description:desc});
          // Route lower probe labels outwards to avoid drawing through an
          // adjacent output port. The leader starts on the measured interval.
          const below=p[1]>oy+1;
          const tip=(a[1]<b[1])!==below?a:b;
          const tag=source?excitation:role;
          addLabel(tip,list,i,item.name+(w>=540?" · "+tag:""),color,source?1:-1,desc,below);
          return;
        }
        if(delta.some(Boolean)){
          const vertices=corners(origin,delta);
          frame(vertices,color,1.8);
          if(delta.filter(Boolean).length>=2){
            for(let k=0;k<6;k++)if(visible(k)){
              const area=paint(path(faces[k].map(i=>vertices[i]),true),null,0,color+"24");
              this.targets.push({path:area,list,index:i,description:item.name});
            }
          }
        }
        const glow=ctx.createRadialGradient(x,y,0,x,y,29);
        glow.addColorStop(0,color+"93");glow.addColorStop(1,color+"00");dot(p,29,glow);
        if(source){
          for(const r of [11,17,23]){
            const ring=new Path2D(); ring.ellipse(x,y,.65*r,r,-.35,0,Math.PI*2);
            paint(ring,color+(r===23?"70":"b0"),1.5);
          }
          dot(p,6,color,"white",2);
        }else{
          dot(p,10,"#ffffffdf",color,2.4);dot(p,4,color);
          for(const [u,v] of [[1,0],[-1,0],[0,1],[0,-1]])line([x+u*8,y+v*8],[x+u*15,y+v*15],color,2);
        }
        const hit=dot(p,16,null,selected(list,i)?color:null,1.6);
        this.targets.push({path:hit,list,index:i,description:desc});
        addLabel(p,list,i,item.name+(w<530?"":source?" · "+excitation:" · "+role),color,source?-1:1,desc);
      });
    }
    if(layer.list==="modes"&&modeView.params&&!modeIssue(c,modeView.params)){
      const plane=modeVertices(c,modeView.params).map(project);
      const flat=plane.length===2;
      paint(path(plane,!flat),"#fff",4,null);
      paint(path(plane,!flat),"#a73780",2.2,flat?null:"#d82c7829");
      for(const point of plane)dot(point,3.5,"#a73780","white",1.5);
      const end=plane.reduce((a,b)=>a[1]<b[1]?a:b);
      text(modePlaneLabel(c,modeView.params),end[0],end[1]-12,"#90226f",12,600);
    }
    const preview=document.getElementById("preview-note");
    preview.hidden=!(sampled||previewError||pending||fallback);
    preview.disabled=!(previewError||fallback);
    const retry=T("点击重试","Retry");
    const notice=previewError?T("预览失败，虚线仅示范围","Preview failed. Dashes indicate bounds only")+" · "+previewError:
      fallback?T("轮廓不可用，已切换至网格","Outline unavailable. Showing mesh"):"";
    const coarse=sampled?T("预览采用降采样网格","Preview uses a coarser grid"):"";
    preview.textContent=notice?[notice,coarse,retry].filter(Boolean).join(" · "):
      pending?T("生成几何预览…","Preparing geometry…"):coarse;
    preview.classList.toggle("bad",!!previewError);
    const controls=document.getElementById("view-options");
    controls.hidden=!preview.hidden;
    document.getElementById("display").hidden=!analytic||fallback;
    const model=modelLabel(c);
    const summary=showPml?
      T("PML 投影","PML projection")+" "+shape.map((_,i)=>axisPml(c,i)?"XYZ"[i]:"").join("")+" · "+length(c.pml*dx)+T(" / 侧"," per side"):
      refined?T("非均匀网格","Nonuniform grid")+" · "+refined.shape.join(" × "):
      `${c.conformal?interfaceLabel(c):model} · Δ ${dx} nm`;
    const label=document.getElementById("model-kind");
    if(label.textContent!==summary)label.textContent=summary;
    label.title=showPml?shape.map((n,i)=>{
      const pad=axisPml(c,i);
      return pad?"XYZ"[i]+" "+cellInterval(pad,n-pad,dx):"";
    }).filter(Boolean).join(" · "):"";
    controls.querySelectorAll("[data-display]").forEach(btn=>{
      if(btn.dataset.display==="cells"){
        const caption=refined?T("设计格心","Design mask"):c.conformal?T("材料占用","Material mask"):T("求解网格","Solver grid");
        if(btn.textContent!==caption)btn.textContent=caption;
        btn.title=refined?T("材料占用沿用设计网格，网格线显示求解单元。放大以查看密集线条。","Material occupancy uses design cells. Grid lines follow solver cells. Zoom to resolve dense lines."):
          c.conformal?T("格心材料分布，未显示共形系数","Cell-center materials without conformal coefficients"):"";
      }
      const active=this.display===btn.dataset.display;
      btn.classList.toggle("active",active);btn.setAttribute("aria-pressed",active);
    });
    const occupied=[];
    for(const {pt,key,index,name,color,align,description,below} of queue){
      const core=key==="objects",on=selected(key,index);
      const limit=w>=660?24:13;
      const title=name.length>limit?name.slice(0,limit-1)+"…":name;
      ctx.font='600 13px "Segoe UI","Microsoft YaHei UI",sans-serif';
      const width=Math.ceil(ctx.measureText(title).width)+30;
      let x=pt[0]+(core?8:align*(w<450?18:36))-(align<0?width:0);
      let y=pt[1]+(below?1:-1)*Math.min(h*.19,108)-13;
      x=Math.min(w-width-8,Math.max(8,x)); y=Math.min(h-(planar?86:46),Math.max(w>=530?70:59,y));
      if(pt[0]<0||pt[0]>w||pt[1]<0||pt[1]>h)continue;
      if(occupied.some(q=>x<q.x+q.width+3&&x+width>q.x-3&&Math.abs(q.y-y)<31)){
        if(!on)continue;
        y=Math.max(60,y-34);
      }
      occupied.push({x,y,width});
      const tx=x+width*.5,ty=y+13;
      paint(path([pt,[pt[0],ty+(below?-19:19)],[tx,ty]]),color+"be",1.1);
      if(core)dot(pt,3.5,color,"white",1.3);
      const badge=new Path2D();badge.roundRect(x,y,width,27,6);
      ctx.save();ctx.shadowColor="#0c34491a";ctx.shadowBlur=7;ctx.shadowOffsetY=2;
      paint(badge,on?color:"#d3dfe7",1,"#fffffffa");ctx.restore();
      dot([x+12,ty],3.3,color);text(title,x+21,ty+.5,"#314e62",13,600,"left");
      this.targets.push({path:badge,list:key,index,description});
    }
    // Axis triad and physical scale follow camera orientation and zoom.
    const g=[w<550?43:62,h-(w<550?40:56)],r=w<550?21:28;
    axes.forEach(([u,v],i)=>{
      const color=["#d9655b","#28a575","#4385cd"][i];
      if(Math.hypot(u,v)<.05||planar&&i===normal)return;
      const tip=[g[0]+r*u,g[1]+r*v];
      line(g,tip,color,2);dot(tip,2.6,color);
      text("XYZ"[i],g[0]+(r+12)*u,g[1]+(r+12)*v,color,12,650);
    });
    dot(g,3,"#637e93");
    const target=(w<550?60:96)/s*dx, unit=10**Math.floor(Math.log10(target));
    const bar=[1,2,5,10].map(n=>n*unit).reduce((a,b)=>Math.abs(a-target)<Math.abs(b-target)?a:b);
    const x=w-25,y=h-25,barSize=bar/dx*s;
    line([x-barSize,y],[x,y],"#6f8798",1.4);
    for(const u of [x-barSize,x])line([u,y-5],[u,y+1],"#6f8798",1.4);
    text(length(bar),x-barSize/2,y-15,"#4b6579",12,600);
    if(this.pointer)this.showPointer(...this.pointer);
  }
}
