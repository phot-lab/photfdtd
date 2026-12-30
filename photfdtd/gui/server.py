"""Loopback-only HTTP API for the PhotFDTD desktop workbench."""
import importlib.util
import json
import mimetypes
import os
import re
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .jobs import Busy, Jobs, MemoryConfirmation, available_mib
from .storage import Storage, browse
from .analysis_store import IncompleteRecording, recipes, replay
from ._modes import MODE3D
from .project import BACKENDS, DEFAULT, dumps, load, validate, validate_object
from . import devices, materials

STATIC = Path(__file__).resolve().parent / "static"
ROUTE = re.compile(r"/api/jobs/([0-9a-f]{32})(?:/(config|cancel|result|plot|export|download|analyses|analyze|ports))?")
MODE_ROUTE = re.compile(r"/api/modes/([0-9a-f]{32})/(config|result|plot|export)")
FORMATS = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf",
           "csv": "text/csv; charset=utf-8", "npz": "application/octet-stream"}
JSON = "application/json; charset=utf-8"


def english(message):
    if " / " in message:
        return message.split(" / ", 1)[1]
    if message.isascii():
        return message
    if "MiB" in message or "内存" in message:
        return "Insufficient available RAM. Reduce the model size or try later."
    if "PML" in message:
        return "The two PML walls must not fill any active grid dimension."
    if "任务" in message:
        return "The job is busy, missing or has no complete result."
    if "整数" in message or "数值" in message:
        return "Check the type and range of each numeric field."
    return "Check the project settings, dimensions and selected operation."


class Handler(BaseHTTPRequestHandler):
    server_version = "PhotFDTD"
    sys_version = ""

    def setup(self):
        self.request.settimeout(12)
        super().setup()

    def finish(self):
        # On Windows immediate close after a large loopback send can reset
        # the last TCP window. HTTP/1.0 responses include Content-Length, so
        # the peer can finish reading before we close the sending socket.
        if sys.platform == "win32" and getattr(self, "_large_reply", False):
            import select
            try:
                self.wfile.flush()
                select.select([self.request], [], [], .5)
            except OSError:
                pass
        super().finish()

    def log_message(self, fmt, *args):
        # Avoid untrusted request text in an interactive terminal.
        pass

    def _headers(self, code, content_type, length, filename=None):
        self._large_reply = length >= 32768
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()

    def _json(self, data, code=200):
        if code >= 400 and isinstance(data, dict) and data.get("error"):
            data["error_en"] = english(data["error"])
        payload = dumps(data).encode()
        self._headers(code, JSON, len(payload))
        self.wfile.write(payload)

    def _file(self, path, mime, filename=None):
        if not path.is_file():
            raise KeyError
        with path.open("rb") as src:
            self._headers(200, mime, os.fstat(src.fileno()).st_size, filename)
            shutil.copyfileobj(src, self.wfile, length=128 * 1024)

    def _body(self, *, envelope=False, gds=False):
        size = int(self.headers.get("Content-Length", "-1"))
        limit = 12*1024**2 if gds else 256 * 1024 + (128 if envelope else 0)
        if not 0 < size <= limit or "Transfer-Encoding" in self.headers:
            if gds:
                raise ValueError("GDS 请求过大 / GDS request exceeds 12 MiB")
            raise ValueError("项目必须是 256 KiB 以内的 JSON 文件")
        # Drain bounded requests before rejecting their media type. Closing a
        # socket with unread data can reset the connection on Windows.
        data = self.rfile.read(size)
        if self.headers.get_content_type() != "application/json":
            raise ValueError("请使用 application/json")
        result = json.loads(data.decode("utf-8-sig"))
        if not gds and size > 256 * 1024 and (not isinstance(result, dict)
                                or set(result) != {"config", "memory_confirmation"}
                                or len(dumps(result["config"]).encode()) > 256 * 1024):
            raise ValueError("项目必须是 256 KiB 以内的 JSON 文件")
        return result

    def _launch(self):
        """Only run endpoints accept a separate one-use confirmation envelope."""
        body = self._body(envelope=True)
        if isinstance(body, dict) and "memory_confirmation" in body:
            if (set(body) != {"config", "memory_confirmation"} or not isinstance(body["config"], dict)
                    or not isinstance(body["memory_confirmation"], str)
                    or not re.fullmatch(r"[0-9a-f]{32}", body["memory_confirmation"])):
                raise MemoryConfirmation()
            return body["config"], body["memory_confirmation"]
        return body, None

    def _analysis_folder(self, key):
        folder = self.server.jobs.folder(key)
        if self.server.jobs.status(key)["status"] != "completed":
            raise Busy("该任务尚无完整结果 / Wait for job completion")
        return folder

    def _analyses(self, key, action):
        jobs = self.server.jobs
        folder = self._analysis_folder(key)
        if self.command == "POST":
            body = self._body()
            if not isinstance(body, dict):
                raise ValueError("分析请求需要 JSON 对象 / Expected an analysis object")
        elif action == "analyses":
            body = None
        else:
            raise KeyError
        with jobs.render_lock:
            if available_mib() < 650:
                raise Busy("内存余量不足 / Insufficient memory to analyze")
            if action == "analyses":
                result = recipes(folder, body)
            else:
                if jobs.current is not None:
                    raise Busy("请等待仿真完成 / Wait for the current simulation to finish")
                result = {"optics": replay(folder, body, self.server)}
        return self._json(result)

    def _output(self, folder, action, params):
        query = {k: values[-1] for k, values in parse_qs(params, max_num_fields=16).items()}
        plot = action == "plot"
        fmt = query.get("format", "png" if plot else "npz")
        if fmt not in (("png", "svg", "pdf") if plot else ("npz", "csv")):
            raise ValueError("不支持该导出格式")
        path = folder / "result.npz"
        if fmt == "npz":
            return self._file(path, FORMATS[fmt], f"photfdtd-{folder.name}.npz")
        kind = query.get("kind", "field")
        if kind not in ("field", "trace", "spectrum", "optics"):
            raise ValueError("不支持该结果类型")
        options = dict(format=fmt, kind=kind, component=query.get("component"),
                       plane=query.get("plane", "xy"), detector=int(query.get("detector", 0)),
                       index=int(query["index"]) if "index" in query else None)
        if plot and kind == "field" and "ports" in query:
            if query["ports"] not in ("0", "1"):
                raise ValueError("端口标记必须为 0 或 1 / Invalid ports flag")
            options["ports"] = query["ports"] == "1"
        if plot and kind == "field":
            options["scale"] = query.get("scale", "linear")
        dpi = int(query.get("dpi", 150))
        if not 72 <= dpi <= 600 or options["detector"] < 0:
            raise ValueError("DPI 范围为 72–600，探测器序号不能为负")
        jobs = self.server.jobs
        with jobs.render_lock:
            if jobs.current is not None:
                raise Busy("求解期间暂不绘图，请等待任务结束")
            reserve = 650 + (dpi / 100) ** 2 * 8
            if fmt == "csv":
                reserve += 100
            if available_mib() < reserve:
                raise Busy("绘图内存余量不足，请降低 DPI 或稍后再试")
            from .plots import export_data, render_plot
            if kind == "optics" and "analysis" in query:
                request = {"id": query["analysis"]}
                if "revision" in query:
                    request["revision"] = int(query["revision"])
                options["optics"] = replay(self._analysis_folder(folder.name), request, self.server)
            data = (render_plot(path, dpi=dpi, lang=query.get("lang", "zh"), **options)
                    if plot else export_data(path, **options))
        name = f"photfdtd-{kind}.{fmt}" if not plot or query.get("download") == "1" else None
        self._headers(200, FORMATS[fmt], len(data), name)
        self.wfile.write(data)

    def _mode_request(self, path):
        """Modes share the memory guard, but never enqueue a time-domain job."""
        jobs = self.server.jobs
        request, token = self._launch() if path == "/api/modes" else (self._body(), None)
        if path == "/api/modes/cancel":
            self.server.mode_cancel.set()
            return self._json({"cancelled": True})
        if (not isinstance(request, dict) or set(request) != {"config", "params"}
                or not all(isinstance(value, dict) for value in request.values())):
            raise ValueError("请提供模型和截面参数 / Supply a model and section settings")
        if not jobs.render_lock.acquire(blocking=False):
            raise Busy("正在计算或绘图 / Another calculation or plot is running")
        try:
            with jobs.lock:
                if jobs.current is not None:
                    raise Busy("请等待时域仿真结束 / Wait for the FDTD run to finish")
                if path == "/api/modes":
                    self.server.mode_cancel.clear()
            if available_mib() < 700:
                raise Busy("模式计算内存余量不足 / Insufficient memory for mode analysis")
            if path == "/api/modes/preview":
                from .mode_solver import preview
                result = preview(request)
            else:
                from . import mode_results, mode_runner
                result = mode_runner.run(request, self.server.mode_cancel,
                    admission=lambda estimate, free: jobs.check_memory("modes", request, estimate, free, token))
                if self.server.mode_cancel.is_set():
                    raise Busy("模式计算已取消 / Mode solve cancelled")
                result = mode_results.store(jobs.root, request, result)
        finally:
            jobs.render_lock.release()
        return self._json(result)

    def _mode_output(self, url, route):
        from . import mode_results
        jobs = self.server.jobs
        roots = jobs.roots
        if not route:
            if available_mib() < 650:
                raise Busy("内存余量不足 / Insufficient memory")
            records = {}
            for root in roots:
                try:
                    if root.resolve() == root:
                        for row in mode_results.history(root):
                            records.setdefault(row["id"], row)
                except (KeyError, OSError):
                    continue
            return self._json({"jobs": sorted(records.values(), key=lambda j: j["created"], reverse=True)})
        key, action = route.groups()
        root = next((p for p in roots if p.resolve() == p and
                     (p / "modes" / key / "summary.json").is_file()), None)
        if root is None:
            raise KeyError
        query = {k: values[-1] for k, values in parse_qs(url.query, max_num_fields=10).items()}
        plot = action == "plot"
        fmt = query.get("format", "svg" if plot else "csv")
        dpi = int(query.get("dpi", 150))
        mode = int(query.get("mode", 0))
        component = query.get("component", "|E|")
        part = query.get("part", "auto")
        lang = query.get("lang", "zh")
        if (not 0 <= mode < 6 or not 72 <= dpi <= 600 or lang not in ("zh", "en")
                or fmt not in (("svg", "png", "pdf") if plot else ("csv", "npz"))
                or component not in ("index", "|E|", "|H|", "magnitude", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
                or part not in ("auto", "real", "imag", "abs", "phase")):
            raise ValueError("模式或导出设置无效 / Invalid mode or export settings")
        with jobs.render_lock:
            if jobs.current is not None or available_mib() < 650 + 8*(dpi/100)**2:
                raise Busy("请等待当前计算结束并检查可用内存 / Wait for the solver and check available RAM")
            if action == "config":
                return self._json(mode_results.load_input(root, key))
            if action == "result":
                return self._json(mode_results.load_result(root, key))
            opts = dict(mode=mode, component=component, part=part, format=fmt)
            data = (mode_results.render_plot(root, key, dpi=dpi, lang=lang, **opts) if plot else
                    mode_results.export_data(root, key, **opts))
        name = f"photfdtd-mode-{key[:8]}-{mode+1}.{fmt}" if not plot or query.get("download") == "1" else None
        self._headers(200, FORMATS[fmt], len(data), name)
        self.wfile.write(data)

    def _gds(self, operation):
        import base64
        from .. import gds
        jobs = self.server.jobs
        if not jobs.render_lock.acquire(blocking=False):
            raise Busy("请等待计算或绘图结束 / Wait until processing completes")
        try:
            with jobs.lock:
                if jobs.current is not None:
                    raise Busy("请等待时域仿真结束 / Wait for the FDTD run to finish")
            if available_mib() < 820:
                raise Busy("内存余量不足 / Not enough available memory to process GDS")
            body = self._body(gds=True)
            # Never accept paths, either for upload or for output. Restrict
            # file I/O to the separate in-process Python API.
            if not isinstance(body,dict) or "path" in body:
                raise ValueError("GDS 请求无效 / Supply a GDS payload without filesystem paths")
            if operation=="export":
                config = body.pop("config",None)
                if len(dumps(config).encode())>256*1024:
                    raise ValueError("工程超过 256 KiB / Project exceeds 256 KiB")
                data = gds.export_gds(config, **body)
                self._headers(200,"application/octet-stream",len(data),"layout.gds")
                return self.wfile.write(data)
            data = body.pop("data",None)
            if not isinstance(data,str):
                raise ValueError("缺少 GDS 文件 / Expected a base64 GDS file")
            raw = base64.b64decode(data,validate=True)
            function = gds.inspect_gds if operation=="inspect" else gds.import_gds
            return self._json(function(raw, **body))
        except (TypeError,RuntimeError,AttributeError,KeyError) as exc:
            if isinstance(exc,Busy):
                raise
            raise ValueError("GDS 文件或参数无效 / Invalid GDS data or settings: "+str(exc)[:180]) from exc
        finally:
            jobs.render_lock.release()

    def _smatrix(self, action):
        jobs = self.server.jobs
        body, token = self._launch() if action=="run" else (self._body(), None)
        if not isinstance(body,dict):
            raise ValueError("请提供工程 / Supply a project")
        with jobs.preview_lock:
            if available_mib()<760:
                raise Busy("可用内存过低 / Insufficient RAM to check the port sections")
            try:
                if action=="run":
                    return self._json(jobs.start_smatrix(body,token),202)
                if action=="suggest":
                    from .smatrix import suggest
                    return self._json(suggest(body))
                from .smatrix_job import prepare
                return self._json(prepare(body))
            except (TypeError,IndexError,KeyError,AttributeError) as exc:
                raise ValueError("请检查模型和端口设置 / Check the model and port settings") from exc

    def _smatrix_export(self, folder, key, query):
        params = parse_qs(query,max_num_fields=2)
        if set(params)!={"format"} or params["format"] not in (["csv"],["dat"]):
            raise ValueError("请选择 CSV 或 DAT / Choose CSV or DAT")
        fmt = params["format"][0]
        with self.server.jobs.render_lock:
            path = folder/"result.json"
            if available_mib()<700+12*path.stat().st_size/2**20:
                raise Busy("内存余量不足 / Insufficient available memory to export")
            data = load(path)
            if fmt=="dat":
                from ..interconnect import to_dat
                payload = to_dat(data,data["spec"]).encode("utf-8")
            else:
                from .smatrix_job import table
                payload = table(data).encode("utf-8")
        self._headers(200,FORMATS.get(fmt,"application/octet-stream"),len(payload),
                      f"photfdtd-S-{key}.{fmt}")
        self.wfile.write(payload)

    def _dispatch(self):
        host = self.headers.get("Host", "")
        port = self.server.server_address[1]
        if (host not in (f"127.0.0.1:{port}", f"localhost:{port}")
                or self.headers.get("Origin", "http://" + host) != "http://" + host
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            return self._json({"error": "仅允许本机同源访问"}, 403)
        jobs = self.server.jobs
        url = urlsplit(self.path)
        if url.path in ("/api/storage", "/api/storage/browse"):
            if self.command == "GET" and url.path == "/api/storage":
                return self._json(self.server.storage.state(jobs))
            if self.command != "POST":
                raise KeyError
            data = self._body()
            if not isinstance(data, dict) or not isinstance(data.get("path"), str):
                raise ValueError("请指定保存路径 / Specify a results path")
            if url.path.endswith("/browse"):
                return self._json(browse(data["path"]))
            state = self.server.storage.switch(jobs, data["path"], data.get("previous"))
            self.server.last_analysis = None
            return self._json(state)
        route = ROUTE.fullmatch(url.path)
        if route and route[2] in ("analyze", "analyses"):
            if jobs.status(route[1]).get("kind")=="smatrix":
                raise ValueError("矩阵任务无时域场记录 / No field traces in an S-matrix job")
            return self._analyses(*route.groups())
        if self.command == "GET" and (url.path == "/api/modes" or MODE_ROUTE.fullmatch(url.path)):
            return self._mode_output(url, MODE_ROUTE.fullmatch(url.path))
        if self.command == "POST":
            if url.path in ("/api/smatrix/suggest","/api/smatrix/validate","/api/smatrix/run"):
                return self._smatrix(url.path.rsplit("/",1)[1])
            if url.path in ("/api/gds/inspect","/api/gds/import","/api/gds/export"):
                return self._gds(url.path.rsplit("/",1)[1])
            if url.path in ("/api/modes", "/api/modes/preview", "/api/modes/cancel"):
                return self._mode_request(url.path)
            if url.path == "/api/pcf/preview":
                from .pcf import preview
                params = self._body()
                with jobs.preview_lock:
                    if available_mib() < 700:
                        raise Busy("内存余量不足 / Not enough available memory to preview")
                    return self._json(preview(params))
            if url.path == "/api/pcf/cancel":
                self._body()
                self.server.pcf_cancel.set()
                return self._json({"cancelled": True})
            if url.path == "/api/pcf":
                from .pcf_runner import run
                params, token = self._launch()
                # Mutual exclusion with renderers and FDTD job submission.
                # A fiber eigenproblem never creates a time-domain job.
                if not jobs.render_lock.acquire(blocking=False):
                    raise Busy("正在计算或绘图 / Another calculation or plot is running")
                try:
                    with jobs.lock:
                        if jobs.current is not None:
                            raise Busy("请等待时域仿真结束 / Wait for the FDTD run to finish")
                        self.server.pcf_cancel.clear()
                    return self._json(run(params, self.server.pcf_cancel,
                        admission=lambda estimate, free: jobs.check_memory("pcf", params, estimate, free, token)))
                finally:
                    jobs.render_lock.release()
            if url.path == "/api/preview":
                item = self._body()
                query = parse_qs(url.query, max_num_fields=2)
                mesh = query.get("mesh", ["0"])[0]
                if mesh not in ("0", "1"):
                    raise ValueError("网格选项应为 0 或 1 / Expected mesh=0 or mesh=1")
                with jobs.preview_lock:
                    if available_mib() < 700:
                        raise Busy("内存余量不足 / Not enough available memory to preview")
                    validate_object(item)
                    return self._json(devices.preview(item, outlines=mesh == "0"))
            if url.path == "/api/validate":
                from .remesh import report
                info = validate(self._body(),_allow_layout=True)
                info["report"] = report(info["config"])
                return self._json(info)
            if url.path == "/api/analysis/input":
                from .analysis import input_probe
                config = self._body()
                if not isinstance(config, dict):
                    raise ValueError("需要一个项目 / Expected a project")
                try:
                    detector = input_probe(config)
                except (KeyError, AttributeError, TypeError, IndexError) as exc:
                    raise ValueError("请先设置入射线源 / Set up the incident line source") from exc
                return self._json({"detector": detector})
            if url.path == "/api/analysis":
                from .analysis import suggest
                params = self._body()
                if (not isinstance(params, dict) or set(params) != {"config", "kind"}
                        or not isinstance(params["config"], dict)
                        or params["kind"] not in ("rt", "focus", "ports")):
                    raise ValueError("请选择项目及分析类型 / Expected a project and analysis type")
                # Suggestions may be requested before the necessary probes
                # exist. Full model validation still gates saving and running.
                try:
                    candidate = suggest(params["config"], params["kind"])
                except (KeyError, AttributeError, TypeError, IndexError) as exc:
                    raise ValueError("无法读取模型参数 / Invalid project parameters") from exc
                return self._json(candidate)
            if url.path == "/api/remesh":
                from .remesh import remesh
                params = self._body()
                if (not isinstance(params, dict) or not {"config", "spacing_nm"} <= params.keys()
                        or params.keys() - {"config", "spacing_nm", "pml_nm", "duration_fs","mesh_regions"}):
                    raise ValueError("请提供项目和网格步长 / Expected project and cell size")
                with jobs.preview_lock:
                    if available_mib() < 700:
                        raise Busy("内存余量不足 / Not enough available memory to remesh")
                    # Remeshing is an edit, not a launch. Validation and all
                    # rounding happen on the server in a single transaction.
                    return self._json(remesh(**params))
            if url.path == "/api/run":
                config, token = self._launch()
                return self._json(jobs.start(config, memory_confirmation=token), 202)
            if route and route[2] == "cancel":
                self._body()
                return self._json(jobs.cancel(route[1]), 202)
            raise KeyError
        if url.path == "/api/config":
            from ..gds_presets import PRESETS
            from ..gds import MAX_BYTES
            from ._gds_design import CATALOG
            from .examples import CONTROLS, QUALIFIED, SOI, dimensions
            from .pcf import DEFAULT as PCF_DEFAULT
            backends = BACKENDS if importlib.util.find_spec("torch") else BACKENDS[:1]
            return self._json(dict(config=DEFAULT, backends=backends, mode3d=MODE3D, symmetry=True,
                                   smatrix=True,conformal=True,mesh_regions=True,phase_fit=True,
                                   examples=sorted(QUALIFIED), controls=sorted(CONTROLS), pcf=PCF_DEFAULT,
                                   soi=sorted(SOI),gds=dict(presets=PRESETS,max_bytes=MAX_BYTES,catalog=CATALOG,
                                       available=importlib.util.find_spec("klayout") is not None),
                                   dimensions={k: dimensions(k) for k in sorted(QUALIFIED | CONTROLS | SOI)},
                                   devices=devices.DEVICES, available_mib=available_mib(),
                                   **self.server.limits))
        if url.path.startswith(("/api/examples/", "/api/controls/")):
            from .examples import CONTROLS, QUALIFIED, SOI, control, example, dimensions
            _, _, group, kind = url.path.split("/", 3)
            allowed, factory = (CONTROLS, control) if group == "controls" else (QUALIFIED | SOI, example)
            if kind not in allowed:
                raise KeyError
            query = parse_qs(url.query, keep_blank_values=True, max_num_fields=2)
            dimension = None
            options = {}
            if "spacing_nm" in query:
                spacing = query["spacing_nm"]
                if kind not in SOI or len(spacing) != 1 or spacing[0] not in ("10", "20"):
                    raise ValueError("仅 SOI 示例可选择 10 或 20 nm 网格 / Select 10 or 20 nm for SOI only")
                options["spacing_nm"] = int(spacing[0])
            if "dimension" in query:
                values = query["dimension"]
                if len(values) != 1 or values[0] not in ("2", "3") or int(values[0]) not in dimensions(kind):
                    raise ValueError("此示例不支持所选维度 / The selected dimension is unavailable for this example")
                dimension = int(values[0])
            # Examples are complete, independently editable models. Do not
            # allocate a field grid, enqueue a job or modify the current run.
            with jobs.preview_lock:
                if available_mib() < 700:
                    raise Busy("内存余量不足 / Not enough available memory to load an example")
                config = validate(factory(kind, capture=True, dimension=dimension, **options))["config"]
                if dimension and sum(n > 1 for n in config["shape"]) != dimension:
                    raise ValueError("示例网格维度不符 / Example grid dimensionality mismatch")
                return self._json(config)
        if url.path == "/api/materials":
            query = parse_qs(url.query, max_num_fields=4)
            if not query:
                return self._json(materials.catalog())
            if "id" not in query or "wavelength_nm" not in query:
                raise ValueError("需要材料和波长 / Specify material ID and wavelength_nm")
            return self._json(materials.lookup(query["id"][0], float(query["wavelength_nm"][0])))
        if url.path == "/api/jobs":
            return self._json({"jobs": jobs.list()})
        if route:
            key, action = route.groups()
            job = jobs.status(key)
            folder = jobs.folder(key)
            if not action:
                return self._json(job)
            if action == "config":
                return self._file(folder / "config.json", JSON)
            if action == "ports":
                if job.get("kind")!="smatrix":
                    raise KeyError
                return self._file(folder/"ports.json",JSON)
            if action == "cancel":
                raise KeyError
            if job["status"] != "completed":
                raise Busy("该任务尚无完整结果")
            if job.get("kind")=="smatrix":
                if action=="export":
                    return self._smatrix_export(folder,key,url.query)
                if action=="result" and not url.query:
                    return self._file(folder/"result.json",JSON)
                if action!="download":
                    raise KeyError
            if action == "result":
                query = parse_qs(url.query, max_num_fields=8)
                if "component" in query:
                    with jobs.render_lock:
                        path = folder / "result.json"
                        if available_mib() < 680 + 6*path.stat().st_size/2**20:
                            raise Busy("内存余量不足 / Not enough memory for this trace")
                        from .plots import select_channel
                        manifest = select_channel(folder / "result.npz", load(path),
                                                  query.get("detector", ["0"])[-1],
                                                  query["component"][-1])
                        return self._json(manifest)
                return self._file(folder / "result.json", JSON)
            if action == "download":
                return self._file(folder / "result.npz", FORMATS["npz"], f"photfdtd-{key}.npz")
            return self._output(folder, action, url.query)
        if self.path == "/" or url.path == "/":
            name = "index.html"
        else:
            match = re.fullmatch(r"/(?:static/)?([A-Za-z0-9_-]+\.(?:js|css|html|svg|png|ico))", url.path)
            if not match:
                raise KeyError
            name = match[1]
        path = STATIC / name
        if path.is_symlink():
            raise KeyError
        mime = "text/javascript" if name.endswith(".js") else mimetypes.guess_type(name)[0]
        return self._file(path, mime or "application/octet-stream")

    def do_GET(self):
        try:
            self._dispatch()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except MemoryConfirmation as exc:
            data = {"error": str(exc), "code": exc.code}
            if exc.details is not None:
                data["confirmation"] = exc.details
            self._json(data, 409)
        except Busy as exc:
            self._json({"error": str(exc)}, 409)
        except (KeyError, FileNotFoundError):
            self._json({"error": "项目或文件不存在"}, 404)
        except IncompleteRecording as exc:
            self._json({"error": str(exc)[:500], "missing": True}, 422)
        except (ValueError, IndexError, RecursionError, OverflowError) as exc:
            self._json({"error": str(exc)[:300]}, 400)
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {str(exc)[:300]}"}, 500)

    do_POST = do_GET


def create_server(root=None, port=8765, *, settings_path=None):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        server.storage = Storage(root, settings_path)
        server.jobs = Jobs(server.storage.roots[0], server.storage.roots[1:])
        server.last_analysis = None
        server.pcf_cancel = threading.Event()
        server.mode_cancel = threading.Event()
        server.limits = {"max_cells": 32_000_000}
    except Exception:
        server.server_close()
        raise
    return server


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, help="Use this directory for this session only")
    args = parser.parse_args()
    if not importlib.util.find_spec("psutil"):
        sys.exit("内存保护需要 psutil，请先运行 python -m pip install psutil")
    with create_server(args.data_dir, args.port) as server:
        print(f"Result directory: {server.jobs.root}", flush=True)
        print(f"PhotFDTD: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.pcf_cancel.set()
            server.mode_cancel.set()
            server.jobs.close()
