"""Loopback-only HTTP API and static assets for the desktop window."""

import hmac
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
from subprocess import SubprocessError
import threading
import time
from urllib.parse import parse_qs, quote, urlsplit
import uuid

from app import dialogs, jobs, lrclib, models, pmx
from lyrics_lipsync import load_json

WEB = Path(__file__).with_name("web")
LOCALES = {"zh", "ja", "en"}
MAX_UPLOAD = 512 * 1024**2
MAX_JSON = 4 * 1024**2
COOKIE = "LyricVMDSession"
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8"),
          "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
          "/favicon.ico": ("../assets/lyricvmd.ico", "image/vnd.microsoft.icon")}


def configure_environment(root):
    cache = root / "cache"
    values = {"TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp", "PIP_CACHE_DIR": "pip",
              "TORCH_HOME": "torch", "HF_HOME": "huggingface", "NLTK_DATA": "nltk",
              "XDG_CACHE_HOME": "xdg", "NUMBA_CACHE_DIR": "numba", "MPLCONFIGDIR": "matplotlib",
              "PYTHONPYCACHEPREFIX": "pycache", "JOBLIB_TEMP_FOLDER": "joblib",
              "CUDA_CACHE_PATH": "cuda", "PYTORCH_KERNEL_CACHE_PATH": "torch-kernels",
              "TORCHINDUCTOR_CACHE_DIR": "torchinductor", "HF_HUB_CACHE": "huggingface/hub"}
    for name, folder in values.items():
        directory = cache / folder
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)
    os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")


def atomic_json(path, data):
    tmp = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Studio(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, root, port=0):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.token = secrets.token_urlsafe(32)
        self.last_heartbeat = time.monotonic()
        self.beats = 0
        self.exit_requested = threading.Event()
        self.tasks = {}
        self.uploads = {}
        self.config_path = self.root / "config.json"
        self.config = {"language": "zh", "output_dir": str(self.root / "output"),
                       "work_dir": str(self.root / "cache/jobs"), "models": {}, "cuda_python": ""}
        if self.config_path.is_file():
            stored = load_json(self.config_path)
            self.config.update(self.config_paths(stored, lambda path: str(self.root / path)))
        configure_environment(self.root)
        super().__init__(("127.0.0.1", port), Handler)
        self.address = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.address}"

    def save(self, data):
        with self.lock:
            next_config = {**self.config, **data}
            def relative(path):
                path = Path(path)
                return path.relative_to(self.root).as_posix() if path.is_relative_to(self.root) else str(path)

            atomic_json(self.config_path, self.config_paths(next_config, relative))
            self.config = next_config
            return self.config

    @staticmethod
    def config_paths(config, convert):
        values = {key: convert(config[key]) for key in ("output_dir", "work_dir", "cuda_python") if config.get(key)}
        values["models"] = {key: convert(path) for key, path in config.get("models", {}).items()}
        return {**config, **values}

    def save_model(self, key, path):
        with self.lock:
            return self.save({"models": {**self.config["models"], key: str(path)}})

    def get_upload(self, key, suffixes):
        path = self.uploads.get(key)
        if path is None or path.suffix.lower() not in suffixes:
            raise ValueError("Choose a supported input file")
        return path

    def begin(self, kind, action):
        with self.lock:
            if any(task.kind != "model" and task.state == "running" for task in self.tasks.values()) and kind != "model":
                raise ValueError("Wait for or cancel the active generation job")
            folder = Path(self.config["work_dir"]) / uuid.uuid4().hex
            task = jobs.Task(kind, folder)
            self.tasks[task.id] = task
            task.start(lambda: action(task))
            return task.snapshot()

    def cleanup(self):
        with self.lock:
            active = list(self.tasks.values())
        for task in active:
            task.cancel()
        for task in active:
            if task.thread:
                task.thread.join(timeout=3)


class Handler(BaseHTTPRequestHandler):
    server_version = "LyricVMD/1.0"

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def log_message(self, *_):
        pass

    def send_headers(self, status, content_type, length, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        self.close_connection = True

    def json_response(self, data, status=200, extra=()):
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_headers(status, "application/json; charset=utf-8", len(encoded), extra)
        self.wfile.write(encoded)

    def validate_request(self):
        if self.headers_in("Host") != self.server.address:
            return False
        origin = self.headers_in("Origin")
        return (not origin or origin == self.server.origin) and self.headers_in("Sec-Fetch-Site") not in ("cross-site", "same-site")

    def headers_in(self, name):
        return self.headers.get(name)

    def authorized(self, media=False):
        token = self.headers_in("X-LyricVMD-Token") or ""
        if media and not token:
            cookie = SimpleCookie(self.headers_in("Cookie") or "")
            token = cookie[COOKIE].value if COOKIE in cookie else ""
        return hmac.compare_digest(token.encode("utf-8"), self.server.token.encode("ascii"))

    def file(self, path, content_type, attachment=None, ranged=False):
        with path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            start, end = 0, size-1
            extra = [("Accept-Ranges", "bytes")] if ranged else []
            if attachment:
                extra += [("Content-Disposition", f"attachment; filename*=UTF-8''{quote(attachment)}")]
            requested = self.headers_in("Range") if ranged else None
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if match and any(match.groups()) and size:
                    first, last = match.groups()
                    if first:
                        start, end = int(first), min(end, int(last)) if last else end
                    else:
                        start = max(0, size-int(last))
                else:
                    start = size
                if not 0 <= start <= end < size:
                    self.send_headers(416, content_type, 0, [("Content-Range", f"bytes */{size}")])
                    return
                extra += [("Content-Range", f"bytes {start}-{end}/{size}")]
            remaining = end-start+1
            self.send_headers(206 if requested else 200, content_type, remaining, extra)
            file.seek(start)
            while remaining:
                block = file.read(min(remaining, 2**20))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def read_length(self, limit):
        value = self.headers_in("Content-Length")
        if self.headers_in("Transfer-Encoding") or not value or not value.isdecimal():
            raise ValueError("A fixed Content-Length is required")
        length = int(value)
        if not 0 <= length <= limit:
            raise ValueError("Input exceeds the allowed size")
        return length

    def body(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Expected JSON")
        obj = json.loads(self.rfile.read(self.read_length(MAX_JSON)))
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object")
        return obj

    def upload(self, query):
        name = parse_qs(query).get("name", [""])[0]
        path = Path(name)
        suffix = path.suffix.lower()
        if suffix not in jobs.AUDIO | jobs.LYRICS | {".pmx"}:
            raise ValueError("Unsupported input extension")
        remaining = self.read_length(MAX_UPLOAD if suffix not in jobs.LYRICS else MAX_JSON)
        if remaining == 0:
            raise ValueError("Empty input")
        key = uuid.uuid4().hex
        folder = Path(self.server.config["work_dir"]) / "_uploads" / key
        folder.mkdir(parents=True)
        dest = folder / (jobs.safe_name(path.stem) + suffix)
        try:
            with dest.open("xb") as output:
                while remaining:
                    block = self.rfile.read(min(remaining, 2**20))
                    if not block:
                        raise ValueError("Incomplete upload")
                    remaining -= len(block)
                    output.write(block)
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        with self.server.lock:
            self.server.uploads[key] = dest
        return {"id": key, "name": path.name}

    def task(self, key):
        try:
            return self.server.tasks[key]
        except KeyError:
            raise FileNotFoundError("Unknown job") from None

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def dispatch(self, method):
        try:
            path, query = urlsplit(self.path).path, urlsplit(self.path).query
            if not self.validate_request():
                self.json_response({"error": "Untrusted origin or host"}, 403)
                return
            if asset := ASSETS.get(path):
                if method != "GET":
                    raise FileNotFoundError()
                self.file(WEB / asset[0], asset[1])
                return
            media = bool(re.fullmatch(r"/api/jobs/[0-9a-f]{32}/(?:audio|vmd)", path)) and method == "GET"
            if not self.authorized(media):
                self.json_response({"error": "Session token required"}, 401)
                return
            if media:
                task = self.task(path.split("/")[3])
                if task.state != "done" or not task.result.get("output"):
                    raise FileNotFoundError("No completed export")
                if path.endswith("/audio"):
                    self.file(Path(task.result["audio"]), "audio/wav", ranged=True)
                else:
                    output = Path(task.result["output"])
                    self.file(output, "application/octet-stream", attachment=output.name)
                return
            if method == "GET":
                self.json_response(self.get(path, query))
            elif path == "/api/upload":
                self.json_response(self.upload(query), 201)
            elif path == "/api/session":
                cookie = f"{COOKIE}={self.server.token}; HttpOnly; SameSite=Strict; Path=/api/jobs"
                self.json_response({"status": "ok"}, extra=[("Set-Cookie", cookie)])
            else:
                self.json_response(self.post(path, self.body()))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except lrclib.SearchError as exc:
            extra = [("Retry-After", str(exc.retry_after))] if exc.retry_after else []
            self.json_response({"error": str(exc), "code": exc.code, "retry_after": exc.retry_after},
                               exc.status, extra)
        except FileNotFoundError as exc:
            self.json_response({"error": str(exc) or "Not found"}, 404)
        except (ValueError, TypeError, KeyError, OSError, SubprocessError) as exc:
            self.json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def get(self, path, query):
        if path == "/api/health":
            return {"status": "ok", "version": "1.0.0", "stages": jobs.STAGES}
        if path == "/api/config":
            return self.server.config
        if path == "/api/models":
            return models.status(self.server.root, self.server.config)
        if path == "/api/lyrics/search":
            fields = parse_qs(query)
            title = fields.get("title", [""])[0]
            artist = fields.get("artist", [""])[0]
            return {"results": lrclib.search(title, artist)}
        if path.startswith("/api/i18n/") and (locale := path.rsplit("/", 1)[-1]) in LOCALES:
            return load_json(WEB / f"{locale}.json")
        if match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})(/preview)?", path):
            task = self.task(match[1])
            return jobs.preview(task) if match[2] else task.snapshot()
        raise FileNotFoundError()

    def post(self, path, data):
        server = self.server
        if path == "/api/heartbeat":
            server.last_heartbeat = time.monotonic()
            server.beats += 1
            return {"ok": True}
        if path == "/api/shutdown":
            server.exit_requested.set()
            return {"ok": True}
        if path == "/api/config":
            update = {}
            if "language" in data:
                if data["language"] not in LOCALES:
                    raise ValueError("Unsupported UI language")
                update["language"] = data["language"]
            for key in ("work_dir", "output_dir", "cuda_python"):
                if key not in data:
                    continue
                value = data[key].strip()
                if not value and key == "cuda_python":
                    update[key] = ""
                    continue
                p = Path(value)
                if not p.is_absolute() or (key == "cuda_python" and not p.is_file()):
                    raise ValueError("Enter an existing executable or an absolute directory")
                if key != "cuda_python":
                    p.mkdir(parents=True, exist_ok=True)
                update[key] = str(p.resolve())
            return server.save(update)
        if path == "/api/dialog":
            kind = data.get("kind")
            if kind not in {"folder", "file"}:
                raise ValueError("Unknown picker")
            return {"path": dialogs.pick(kind, data.get("initial", ""))}
        if path == "/api/pmx":
            return pmx.inspect(server.get_upload(data.get("upload"), {".pmx"}))
        if path == "/api/jobs":
            return self.generate(data)
        if match := re.fullmatch(r"/api/models/([a-z-]+)/(download|import)", path):
            key, action = match.groups()
            if key not in models.CATALOG:
                raise FileNotFoundError("Unknown model")
            if action == "import":
                return {"path": str(server.save_model(key, models.offline(key, Path(data["path"])))["models"][key])}
            mirror = data.get("mirror", "direct")
            if mirror not in {"direct", "cn"}:
                raise ValueError("Unknown mirror")
            return server.begin("model", lambda task: self.download(task, key, mirror))
        if match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})/(cancel|edit|open|save)", path):
            return self.job_action(self.task(match[1]), match[2], data)
        raise FileNotFoundError()

    def generate(self, data):
        server = self.server
        settings = jobs.options(data)
        stem = data.get("stem") is True
        media = server.get_upload(data.get("audio"), {".wav"} if stem else jobs.AUDIO)
        config = server.config
        draft = data.get("draft") is True
        no_lyrics = data.get("no_lyrics") is True and not draft
        lyric = None
        if no_lyrics:
            settings.update(no_lyrics=True, preset="simplified", color_strength=0, diphthongs=False)
        elif not draft:
            if data.get("lyric_file"):
                lyric = server.get_upload(data["lyric_file"], jobs.LYRICS)
            else:
                text = data.get("lyrics", "").strip()
                if not text:
                    raise ValueError("Enter lyrics, make a Whisper draft, or use energy-only mode")
                ext = ".json" if text.startswith("{") else ".txt"
                folder = Path(config["work_dir"]) / "_uploads"
                folder.mkdir(parents=True, exist_ok=True)
                lyric = folder / (uuid.uuid4().hex + ext)
                lyric.write_text(text, encoding="utf-8")
        kind = "draft" if draft else "energy" if no_lyrics else "generate"
        return server.begin(kind,
                            lambda task: jobs.pipeline(task, config, media, stem, lyric, draft, settings, server.root))

    def download(self, task, key, mirror):
        def progress(index, files, done, size):
            with task.lock:
                task.progress = {"file": index, "files": files, "done": done, "size": size}
        server = self.server
        path = models.install(server.root, key, mirror, progress, task.check)
        server.save_model(key, path)
        return {"model": key}

    def job_action(self, task, action, data):
        if action == "cancel":
            task.cancel()
            return task.snapshot()
        if task.state != "done" or not task.result.get("output"):
            raise ValueError("No completed export")
        if action == "edit":
            config = self.server.config
            return self.server.begin("edit", lambda job: jobs.edit_export(job, config, task, data.get("events")))
        output = Path(task.result["output"])
        if action == "open":
            os.startfile(output.parent)
            return {"ok": True}
        chosen = dialogs.pick("save", str(output))
        if chosen:
            dest = Path(chosen)
            if dest.suffix.lower() != ".vmd":
                raise ValueError("Save with a .vmd extension")
            jobs.save_file(output, dest)
        return {"path": chosen}
