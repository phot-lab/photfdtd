"use strict";
// Project strings remain untouched. Only the supplied example and built-in
// labels have translations. The selected locale belongs to this browser.
let locale="zh";
try{if(localStorage.getItem("photfdtd.locale")==="en")locale="en"}catch{}
const T=(zh,en)=>locale==="en"?en:zh;
const dictionary={
  "保存目录":"Results folder","恢复默认":"Use default","保存设置":"Save","浏览":"Browse",
  "新建空白项目":"New blank project","新建":"New","维度":"Dimensions","创建":"Create","采集设置":"Recording",
  "photfdtd · 光子仿真工作台":"photfdtd · Photonics workbench",
  "重命名项目":"Rename project","项目名称":"Project name","建模":"Model","结果":"Results",
  "导入":"Import","导入 JSON 项目":"Import JSON project","导出":"Export","导出 JSON 项目":"Export JSON project",
  "导入或导出 GDSII 版图":"Import or export GDSII layout",
  "运行仿真":"Run simulation","取消仿真":"Cancel run","正在提交":"Submitting","取消中":"Cancelling",
  "模型结构":"Model tree","添加":"Add","属性":"Properties","格点":"Cells","仿真记录":"Run history","刷新记录":"Refresh runs",
  "三维模型。拖动旋转，Shift 加拖动平移，滚轮缩放，双击复位。":"3D model. Drag to rotate, Shift-drag to pan, scroll to zoom and double-click to fit.",
  "等轴测视图":"Isometric view","俯视":"Top view","正视":"Front view","侧视":"Side view","显示网格":"Show grid",
  "显示名称与尺寸":"Show labels and dimensions","显示 PML 吸收层":"Show PML layers","放大":"Zoom in","缩小":"Zoom out",
  "适应视口":"Fit to view","展开视口":"Expand view","退出展开 (Esc)":"Restore view (Esc)",
  "正在连接":"Connecting","拖动旋转　 Shift + 拖动平移　 滚轮缩放":"Drag to rotate　 Shift + drag to pan　 Scroll to zoom",
  "取消":"Cancel","确定":"Confirm","添加模型元素":"Add to model","关闭":"Close",
  "查找器件、光源或探测器":"Find a device, source or detector","搜索模型元素":"Search model elements",
  "仿真区域":"Simulation region","器件":"Devices","光源":"Sources","探测器":"Detectors",
  "波导与弯曲":"Waveguides & bends","耦合与干涉":"Couplers & interferometers","光纤与锥体":"Fibres & tapers",
  "周期结构与薄膜":"Periodic devices & coatings","阵列波导光栅":"Arrayed waveguide gratings","基础几何":"Basic geometry",
  "条形波导":"Strip waveguide","长方体":"Box","点光源":"Point source","线光源":"Line source","面光源":"Plane source",
  "软源":"Soft source","点探测器":"Point detector","线探测器":"Line detector","块探测器":"Block detector","电流探测器":"Current probe",
  "硅条形波导":"Silicon waveguide","硅芯":"Silicon core","几何类型":"Geometry","名称":"Name","折射率 n":"Index n",
  "材料":"Material","背景材料":"Background","自定义":"Custom","次折射率":"Secondary n","折射率":"Refractive index",
  "起点":"Origin","尺寸":"Size","物理尺寸":"Dimensions","几何参数":"Geometry","器件参数":"Device settings",
  "传播方向":"Axis","位置":"Position","波形":"Waveform","连续波":"Continuous","高斯脉冲":"Gaussian pulse",
  "波长 λ":"Wavelength λ","偏振":"Polarization","振幅":"Amplitude","场分量":"Component","采样位置":"Position",
  "仿真区域尺寸":"Region size","边界条件":"Boundary","PML 吸收层":"PML","无 PML":"No PML",
  "网格总数":"Total cells","求解设置":"Solver settings","计算后端":"Backend","网格步长":"Cell size",
  "PML 厚度":"PML thickness","仿真步数":"Time steps","层":"cells","步":"steps","空间分布":"Profile","均匀":"Uniform","高斯":"Gaussian",
  "场分布":"Field map","时域信号":"Time trace","频谱":"Spectrum","截面":"Plane","导出结果":"Export data",
  "用时":"Elapsed","网格":"Grid","步长":"Cell size","模拟时长":"Simulated time","载入此模型":"Load model",
  "排队中":"Queued","运行中":"Running","内存保护暂停":"Paused for memory","已完成":"Completed","已取消":"Cancelled","运行失败":"Failed",
  "就绪":"Ready","连接中断，正在重试":"Disconnected. Retrying…","无法连接本地服务":"Cannot connect to the local service",
  "求解期间暂不绘图，请等待任务结束":"Plots are unavailable during a run. Wait for the solver to finish.",
  "绘图内存余量不足，请降低 DPI 或稍后再试":"Insufficient memory to render. Try again later.",
  "上次运行中断，请重新提交":"The previous run was interrupted. Submit it again.",
  "示例":"Examples","设计轮廓":"Design","求解网格":"Solver grid","示例将作为独立项目打开":"Each example opens as a separate project.",
  "求解本征模":"Solve mode",
  "至少需要一个激励源":"At least one source is required.",
};
const t=label=>T(label,Object.hasOwn(dictionary,label)?dictionary[label]:label);
const soiLabels=new Map([
  ["SiO2 BOX","SiO₂ 埋氧层"],["Si slab","硅平板"],["Si ridge","硅脊"],["Si strip","硅条"],
  ["Si-air 50% left","左翼半填充层"],["Si-air 50% right","右翼半填充层"],
  ["SOI strip · 500×220 nm · 3D","SOI 条形波导 · 500×220 nm · 3D"],
  ["SOI rib (90 nm slab) · 500×220 nm · 3D","SOI 脊形波导 · 90 nm 平板 · 500×220 nm · 3D"],
  ["SOI rib (90 nm slab, 50% fill interface) · 500×220 nm · 3D","SOI 脊形波导 · 90 nm 等效平板 · 500×220 nm · 3D"]
]);
const exampleName=name=>soiLabels.has(name)?T(soiLabels.get(name),name):
  name==="Phase section"?T("下臂相移区","Phase section"):
  ["硅条形波导","硅芯"].includes(name)?t(name):name;
const staticLabelNodes=[];
function setupLabels(){
  const walker=document.createTreeWalker(document.documentElement,NodeFilter.SHOW_TEXT);
  while(walker.nextNode()){
    const node=walker.currentNode,key=node.nodeValue.trim();
    if(key&&Object.hasOwn(dictionary,key))staticLabelNodes.push(()=>node.nodeValue=t(key));
  }
  for(const node of document.querySelectorAll("[aria-label],[title],[placeholder]")){
    for(const attr of ["title","aria-label","placeholder"]){
      const original=node.getAttribute(attr);
      if(original)staticLabelNodes.push(()=>node.setAttribute(attr,t(original)));
    }
  }
  translateStatic();
}
function translateStatic(){
  document.documentElement.lang=T("zh-CN","en");
  staticLabelNodes.forEach(change=>change());
  const button=document.getElementById("locale");
  button.title=T("Switch to English","切换到中文");
  button.querySelector("span").textContent=T("EN","中文");
}
function localizedError(message,fallback){
  const text=String(message||"");
  if(text.includes(" / ")&&/[\u3400-\u9fff]/.test(text))return T(text.split(" / ")[0],text.split(" / ").slice(1).join(" / "));
  if(locale==="en"&&/[\u3400-\u9fff]/.test(text))return t(text)!==text?t(text):fallback||"Invalid input. Check the model and try again.";
  if(locale==="zh"&&text==="Failed to fetch")return "无法连接本地服务";
  return text;
}
