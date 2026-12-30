"use strict";

// The browser selects folders on the loopback server. Browser downloads keep
// using the browser's own destination and never grant direct filesystem access.
function setupStorage(){
  const dialog=$("storage-dialog"), input=$("storage-path"), error=$("storage-error");
  const browse=$("storage-browse"), browser=$("storage-browser"), save=$("storage-save");
  let state, ticket=0, applying=false;
  function space(mib){
    $("storage-space").textContent=mib===null?T("当前目录不可用","Current folder unavailable"):mib===undefined?"":T("可用空间 ","Available ")+
      (mib>=1024?(mib/1024).toFixed(1)+" GiB":mib+" MiB");
  }
  function edit(){
    ticket++;
    browser.hidden=true;error.textContent="";
    space(input.value===state.path?state.free_mib:undefined);
    save.disabled=!input.value.trim()||!!state.override;
  }
  function jump(label,path,folder=false){
    const item=document.createElement("button");
    if(folder)item.innerHTML=icon("open");
    item.append(label);item.onclick=()=>list(path);
    return item;
  }
  async function list(path){
    if(applying)return;
    const seq=++ticket;
    error.textContent="";
    try{
      const data=await api("/api/storage/browse",{path});
      if(seq!==ticket)return;
      input.value=data.path;
      space(data.free_mib);
      const nav=$("storage-nav"),rows=$("storage-list");
      nav.replaceChildren();rows.replaceChildren();
      if(data.parent)nav.append(jump(T("上一级","Up"),data.parent));
      nav.append(jump(T("主目录","Home"),data.home));
      for(const drive of data.roots)nav.append(jump(drive,drive));
      const separator=data.path.includes("\\")?"\\":"/";
      const prefix=data.path.endsWith(separator)?data.path:data.path+separator;
      for(const name of data.directories)rows.append(jump(name,prefix+name,true));
      if(data.limited||!data.directories.length){
        const note=document.createElement("small");
        note.textContent=data.limited?T("仅列出前 500 个文件夹，可直接输入路径。","Showing 500 folders. You can enter a path directly."):
          T("无可见子目录","No visible subfolders");
        rows.append(note);
      }
      rows.scrollTop=0;browser.hidden=false;save.disabled=!data.parent;
    }catch(e){if(seq===ticket)error.textContent=e.message}
  }
  $("storage").onclick=async()=>{
    try{
      const seq=++ticket;
      const loaded=await api("/api/storage");
      if(seq!==ticket)return;
      state=loaded;
      const fixed=!!state.override;
      $("storage-info").textContent=T("FDTD 仿真与本征模结果","FDTD and eigenmode results")+
        (fixed?" · "+(state.override==="cli"?"--data-dir":"PHOTFDTD_DATA_DIR")+T(" 已锁定本次会话目录"," overrides the folder for this session"):"");
      $("storage-hint").textContent=fixed?
        T("如需修改默认目录，请移除启动时的路径设置后重新启动服务。","Restart without the path override to edit the default folder."):
        T("输入绝对路径或浏览本机目录。保存时可创建新目录。旧记录仍可查看，文件保留在原处。浏览器下载目录不变。",
          "Enter an absolute path or browse local folders. Saving creates missing folders. Earlier runs remain accessible in place. Browser downloads are unchanged.");
      input.value=state.path;input.readOnly=fixed;
      save.hidden=browse.hidden=$("storage-reset").hidden=fixed;
      edit();
      if(state.warning)error.textContent=T("上次保存的目录不可用，已暂用默认目录。","The previous folder is unavailable. Using the default temporarily.");
      dialog.showModal();
    }catch(e){toast(e.message,true)}
  };
  browse.onclick=()=>list(input.value||state.path);
  input.oninput=edit;
  input.onkeydown=e=>{if(e.key==="Enter"&&!save.disabled&&!applying)save.click()};
  $("storage-reset").onclick=()=>{input.value=state.default_path;edit()};
  $("storage-cancel").onclick=()=>dialog.close();
  dialog.oncancel=e=>{if(applying)e.preventDefault()};
  dialog.onclose=()=>{ticket++};
  save.onclick=async()=>{
    if(applying||save.disabled)return;
    ticket++;applying=true;save.disabled=true;error.textContent="";
    browser.hidden=true;
    const controls=[input,browse,$("storage-reset"),$("storage-cancel")];
    controls.forEach(node=>node.disabled=true);
    try{
      const next=await api("/api/storage",{path:input.value,previous:state.path});
      dialog.close();
      toast(T("保存目录已更新 · ","Results folder updated · ")+next.path);
      if(!$("results").hidden)refreshHistory(shownId);
      if(modeActive())refreshModeHistory();
    }catch(e){error.textContent=e.message}
    finally{
      controls.forEach(node=>node.disabled=false);
      applying=false;save.disabled=false;
    }
  };
}
