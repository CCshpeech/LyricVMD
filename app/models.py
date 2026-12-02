"""Model discovery and verified, transactional downloads."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import urllib.request
import uuid
import zipfile


CATALOG = json.loads(Path(__file__).with_name("model_catalog.json").read_text(encoding="utf-8"))
SOFA_MARKERS = ("modules/task/forced_alignment.py", "dictionary/opencpop-extension.txt")
WHISPER_MARKERS = ("config.json", "model.bin", "tokenizer.json")
GITHUB_PROXY = "https://ghfast.top/"
LIMIT = 2 * 1024**3


def locate(key, path):
    """Resolve a supplied file or the standard layout inside a supplied directory."""
    path = Path(path)
    if key == "sofa":
        return path if all((path / marker).is_file() for marker in SOFA_MARKERS) else None
    if key == "whisper":
        has_vocabulary = any((path / ("vocabulary" + ext)).is_file() for ext in (".txt", ".json"))
        return path if has_vocabulary and all((path / marker).is_file() for marker in WHISPER_MARKERS) else None
    name = CATALOG[key]["filename"]
    if path.is_dir():
        candidates = [path / name, path / "bin" / name, path / "corpora" / name,
                      path / "hub/checkpoints" / name]
        direct = next((p for p in candidates if p.is_file()), None)
        if direct is None and key in ("sofa-cmn", "sofa-jpn"):
            candidates = list(path.glob("*/*.ckpt")) + list(path.glob("*.ckpt"))
            direct = candidates[0] if len(candidates) == 1 else None
        return direct
    if path.is_file() and path.suffix.lower() == Path(name).suffix:
        return path
    return None


def available(root, config, key):
    configured = config.get("models", {}).get(key)
    if configured and (path := locate(key, configured)):
        return path
    default = root / "models" / key
    if path := locate(key, default):
        return path
    if key == "ffmpeg":
        bundled = root / "tools" / "ffmpeg.exe"
        system = shutil.which("ffmpeg", path=os.pathsep.join(
            item for item in os.environ.get("PATH", "").split(os.pathsep) if item and Path(item).is_absolute()))
        return bundled if bundled.is_file() else Path(system) if system else None
    if key == "cmudict" and os.environ.get("NLTK_DATA"):
        return locate(key, os.environ["NLTK_DATA"])
    return None


def status(root, config):
    rows = []
    for key, spec in CATALOG.items():
        path = available(root, config, key)
        rows.append({**{field: spec[field] for field in ("name", "license", "reference")}, "id": key,
                     "directory": key in {"sofa", "whisper"}, "ready": bool(path),
                     "path": str(path) if path else None})
    return rows


def route(url, mirror):
    if mirror == "cn":
        if url.startswith("https://huggingface.co/"):
            return url.replace("https://huggingface.co/", "https://hf-mirror.com/", 1)
        if url.startswith(("https://github.com/", "https://raw.githubusercontent.com/")):
            return GITHUB_PROXY + url
    return url


def fetch(download, target, mirror, progress, stop):
    url = route(download["url"], mirror)
    expected = download.get("sha256")
    if expected is None:
        with urllib.request.urlopen(download["checksum"], timeout=30) as response:
            match = re.search(rb"\b[0-9a-fA-F]{64}\b", response.read(4096))
            if not match:
                raise ValueError("Missing publisher SHA-256")
            expected = match.group().decode().lower()
    request = urllib.request.Request(url, headers={"User-Agent": "LyricVMD/1.0.0"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=30) as response, target.open("xb") as output:
        length = int(response.headers.get("Content-Length", 0))
        if length > LIMIT:
            raise ValueError("Download exceeds the permitted size")
        size = 0
        for block in iter(lambda: response.read(2**20), b""):
            stop()
            size += len(block)
            if size > LIMIT:
                raise ValueError("Download exceeds the permitted size")
            digest.update(block)
            output.write(block)
            progress(size, length)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 verification failed for {target.name}")
    return digest.hexdigest()


def unpack(source, target, archive, filename, stop):
    with zipfile.ZipFile(source) as bundle:
        total = 0
        for item in bundle.infolist():
            stop()
            path = PurePosixPath(item.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in item.filename
                    or ":" in item.filename or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError("Unsafe archive member")
            if item.is_dir():
                continue
            if archive == "checkpoint":
                if path.name != filename:
                    continue
                output = target / filename
            elif archive == "ffmpeg":
                if path.name.lower() not in ("ffmpeg.exe", "license", "license.txt", "readme.txt"):
                    continue
                output = target / path.name
            else:
                output = target.joinpath(*path.parts[1:])
            total += item.file_size
            if total > LIMIT:
                raise ValueError("Expanded model exceeds the permitted size")
            output.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(item) as stream, output.open("xb") as sink:
                for block in iter(lambda: stream.read(2**20), b""):
                    stop()
                    sink.write(block)


def install(root, key, mirror, progress, stop):
    spec = CATALOG[key]
    base = root / "models"
    base.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex
    staging = base / (".download-" + tag)
    staging.mkdir()
    try:
        payload = staging / "payload"
        payload.mkdir()
        hashes = {}
        for i, item in enumerate(spec["downloads"], 1):
            archive = item.get("archive")
            filename = item.get("filename") or spec.get("filename")
            target = staging / "model.zip" if archive else payload / filename
            hashes[target.name] = fetch(item, target, mirror,
                                        lambda done, size: progress(i, len(spec["downloads"]), done, size), stop)
            if archive:
                unpack(target, payload, archive, filename, stop)
        stop()
        if not locate(key, payload):
            raise ValueError(f"Incomplete {spec['name']} download")
        (payload / "verified-download.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        final = base / (key + "-" + tag[:10])
        payload.rename(final)
        return locate(key, final)
    finally:
        shutil.rmtree(staging)


def offline(key, path):
    found = locate(key, path)
    if not found:
        raise ValueError(f"The selected location does not contain {CATALOG[key]['name']}")
    if key in {"demucs", "mms", "cmudict"}:
        with found.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != CATALOG[key]["downloads"][0]["sha256"]:
            raise ValueError(f"The selected {CATALOG[key]['name']} does not match the supported SHA-256")
    if key.startswith("sofa-") and not zipfile.is_zipfile(found):
        raise ValueError("The selected SOFA checkpoint is not a supported Torch ZIP checkpoint")
    if key == "ffmpeg":
        with found.open("rb") as stream:
            if stream.read(2) != b"MZ":
                raise ValueError("Choose a Windows FFmpeg executable")
    return found.resolve()
