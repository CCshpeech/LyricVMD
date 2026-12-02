"""Run pipeline subprocesses and publish each successful export atomically."""

from collections import deque
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import uuid

from app import models
from lyrics_lipsync import load_json, write_json
from run_pipeline import STAGES

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
STAGE_LINE = re.compile(r"^\[([a-z]+)\]$")
AUDIO = {".wav", ".mp3", ".flac", ".m4a", ".mp4"}
LYRICS = {".txt", ".lrc", ".yrc", ".json"}
PRIOR = {"cmn": "zh", "jpn": "ja", "eng": "en", "kor": "ko"}
MORPHS = "あいうえお"


class Cancelled(Exception):
    pass


class Task:
    def __init__(self, kind, folder):
        self.id = uuid.uuid4().hex
        self.kind = kind
        self.folder = folder
        self.state = "running"
        self.stage = None
        self.result = None
        self.error = None
        self.progress = None
        self.log = deque(maxlen=450)
        self.stopping = threading.Event()
        self.lock = threading.RLock()
        self.process = None
        self.thread = None

    def snapshot(self):
        with self.lock:
            return {"id": self.id, "kind": self.kind, "state": self.state, "stage": self.stage,
                    "progress": self.progress, "log": list(self.log), "error": self.error,
                    "result": self.result}

    def check(self):
        if self.stopping.is_set():
            raise Cancelled()

    def record(self, line):
        with self.lock:
            if match := STAGE_LINE.match(line):
                if match[1] in STAGES:
                    self.stage = match[1]
            self.log.append(line[-3000:])

    def start_process(self, command, env=None):
        with self.lock:
            self.check()
            self.process = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env,
                                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                            errors="replace", creationflags=HIDDEN)
            return self.process

    def run(self, command, env=None):
        process = self.start_process(command, env)
        try:
            with process.stdout:
                for line in process.stdout:
                    self.record(line.rstrip())
            code = process.wait()
            self.check()
            if code:
                raise RuntimeError(f"Process exited with status {code}. See the log.")
        finally:
            with self.lock:
                self.process = None

    def probe(self, command):
        process = self.start_process(command)
        try:
            output, _ = process.communicate(timeout=60)
            self.check()
            return process.returncode == 0 and output.splitlines()[-1:] == ["cuda"]
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return False
        finally:
            with self.lock:
                self.process = None

    def cancel(self):
        with self.lock:
            if self.state != "running":
                return
            self.stopping.set()
            process = self.process
            if process and process.poll() is None:
                if os.name == "nt":
                    subprocess.run([Path(os.environ["SystemRoot"]) / "System32/taskkill.exe",
                                    "/PID", str(process.pid), "/T", "/F"], capture_output=True,
                                   timeout=10, creationflags=HIDDEN)
                if process.poll() is None:
                    process.kill()

    def start(self, action):
        def work():
            try:
                result = action()
                with self.lock:
                    self.result = result
                    self.state = "done"
            except Cancelled:
                with self.lock:
                    self.state = "cancelled"
            except Exception as exc:
                with self.lock:
                    self.error = str(exc) or type(exc).__name__
                    self.state = "cancelled" if self.stopping.is_set() else "failed"
                    self.record(f"{type(exc).__name__}: {exc}")

        self.thread = threading.Thread(target=work, name=f"{self.kind}-{self.id[:6]}", daemon=True)
        self.thread.start()


def options(data):
    def selection(name, default, values):
        value = data.get(name, default)
        if value not in values:
            raise ValueError(f"Invalid {name}")
        return value

    def slider(name, default, maximum):
        value = float(data.get(name, default))
        if not 0 <= value <= maximum:
            raise ValueError(f"Invalid {name}")
        return value

    bounds = data.get("range")
    if bounds is not None:
        if (not isinstance(bounds, list) or len(bounds) != 2
                or not all(type(n) is int for n in bounds) or not 0 <= bounds[0] <= bounds[1]):
            raise ValueError("Use an inclusive first and last frame")
    return {"language": selection("language", "cmn", PRIOR),
            "backend": selection("backend", "auto", ("auto", "sofa", "mms")),
            "device": selection("device", "auto", ("auto", "cpu")),
            "preset": selection("preset", "simplified", ("simplified", "detailed")),
            "strength": selection("strength", "80", ("80", "100", "120")),
            "color_strength": slider("color_strength", .35, 1),
            "opening_deadband": slider("opening_deadband", .12, .30),
            "range": bounds, "diphthongs": data.get("diphthongs") is True}


def safe_name(name):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])", stem.split(".")[0]):
        stem = "_" + stem
    return stem[:96] or "LyricVMD"


def runtime(task, config, choice):
    if choice == "cpu":
        return sys.executable, "cpu"
    configured = config.get("cuda_python")
    search_path = os.pathsep.join(item for item in os.environ.get("PATH", "").split(os.pathsep)
                                 if item and Path(item).is_absolute())
    external = shutil.which("python.exe", path=search_path)
    candidates = [configured, ROOT / "runtime-cuda/python.exe", external, sys.executable]
    for candidate in dict.fromkeys(str(path) for path in candidates if path):
        task.check()
        if not Path(candidate).is_file():
            continue
        probe = ("import torch; "
                 "assert torch.cuda.is_available() and torch.ones(1, device='cuda').item() == 1; "
                 "import torchaudio, demucs, pypinyin, pyopenjtalk, g2pk2, lightning; print('cuda')")
        try:
            if task.probe([candidate, "-B", "-X", "utf8", "-c", probe]):
                return candidate, "cuda"
        except OSError:
            pass
    return sys.executable, "cpu"


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def model_environment(task, names):
    env = os.environ.copy()
    for key in ("LYRICVMD_DEMUCS_DIR", "LYRICVMD_MMS_DIR"):
        env.pop(key, None)
    for key, path in names.items():
        if key in {"demucs", "mms", "cmudict"} and path:
            name = models.CATALOG[key]["filename"]
            if key == "mms" and path.name == name:
                env["LYRICVMD_MMS_DIR"] = str(path.parent)
                continue
            if key == "cmudict" and path.name == name and path.parent.name == "corpora":
                env["NLTK_DATA"] = str(path.parent.parent)
                continue
            directory = task.folder / "dependencies" / key
            target = directory / "corpora" if key == "cmudict" else directory
            target.mkdir(parents=True)
            link_or_copy(path, target / name)
            if key == "demucs":
                (directory / "htdemucs.yaml").write_text("models: ['955717e8']\n", encoding="utf-8")
            key_env = {"demucs": "LYRICVMD_DEMUCS_DIR", "mms": "LYRICVMD_MMS_DIR", "cmudict": "NLTK_DATA"}
            env[key_env[key]] = str(directory)
    return env


def pipeline(task, config, media, stem, lyric, draft, settings, root):
    task.folder.mkdir(parents=True, exist_ok=False)
    task.record("[separate]")
    audio = task.folder / "source.wav"
    ffmpeg = models.available(root, config, "ffmpeg")
    if media.suffix.lower() == ".wav":
        # Copy losslessly for the alignment time base.
        link_or_copy(media, audio)
    elif ffmpeg:
        task.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", media,
                  "-map", "0:a:0", "-vn", "-af", "asetpts=PTS-STARTPTS", "-c:a", "pcm_s16le", audio])
    else:
        raise ValueError("FFmpeg is required to convert this input. See Models.")
    import soundfile as sf
    if sf.info(audio).duration < .05:
        raise ValueError("The audio is empty or too short")
    if draft:
        whisper = models.available(root, config, "whisper")
        if not whisper:
            raise ValueError("Install or import a local Whisper model first")
        task.record("Device: cpu")
        task.record("[prepare]")
        final = task.folder / "draft.json"
        # Whisper small runs independently from the optional PyTorch CUDA runtime.
        task.run([sys.executable, "-B", "-X", "utf8", ROOT / "lyrics_lipsync.py", "draft", "--audio", audio,
                  "--output", final, "--whisper-model", whisper, "--device", "cpu", "--waveform",
                  "--language", settings["language"], "--whisper-language", PRIOR[settings["language"]]])
        return {"draft": load_json(final)}

    no_lyrics = settings.get("no_lyrics", False)
    demucs = None if stem else models.available(root, config, "demucs")
    if not stem and not demucs:
        raise ValueError("Install htdemucs or supply a separated vocal WAV")
    python, device = runtime(task, config, "cpu" if no_lyrics and stem else settings["device"])
    task.record(f"Device: {device}")
    names = {"demucs": demucs}
    if no_lyrics:
        lyric_args = ["--no-lyrics"]
    else:
        lyric_args, alignment_models = alignment_options(root, config, settings, lyric)
        names.update(alignment_models)
    env = model_environment(task, names)
    env["LYRICVMD_OFFLINE"] = "1"
    if no_lyrics:
        env["LYRICVMD_FAST_EXPORT"] = "1"
    args = ["--vocals" if stem else "--audio", audio, "--language", settings["language"],
            "--device", device, *lyric_args]
    run_export(task, python, env, settings, args)
    return publish(task, config, media, audio, settings)


def alignment_options(root, config, settings, lyric):
    language = settings["language"]
    sofa = models.available(root, config, "sofa")
    checkpoint = models.available(root, config, f"sofa-{language}") if language in ("cmn", "jpn") else None
    backend = settings["backend"]
    if backend == "sofa" and not (sofa and checkpoint):
        raise ValueError("SOFA requires its source and a checkpoint for Mandarin or Japanese")
    use_sofa = backend != "mms" and sofa and checkpoint
    mms = models.available(root, config, "mms")
    if not use_sofa and not mms:
        raise ValueError("Install MMS_FA or the corresponding SOFA model first")
    args = ["--lyrics", lyric, "--backend", f"sofa-{language}" if use_sofa else "mms"]
    if use_sofa:
        args += ["--sofa-source", sofa, "--checkpoint", checkpoint]
    return args, {"mms": mms, "cmudict": models.available(root, config, "cmudict")}


def run_export(task, python, env, settings, arguments):
    args = [python, "-B", "-X", "utf8", ROOT / "lyrics_lipsync.py", "run", "--work-dir", task.folder,
            "--fps", "30", "--lead", "0", "--preset", settings["preset"], "--strength", settings["strength"],
            "--color-strength", settings["color_strength"], "--opening-deadband", settings["opening_deadband"]]
    args += ["--diphthongs" if settings["diphthongs"] else "--no-diphthongs"]
    if settings["range"] is not None:
        args += ["--range", *settings["range"]]
    task.run([*args, *arguments], env)


def edited(document, updates):
    if not isinstance(updates, list) or not updates:
        raise ValueError("Select at least one change")
    rows = {row["id"]: row for row in document["events"] if row["kind"] == "viseme"}
    maximum = (document["last_frame"] + 1) / document["fps"]
    for edit in updates:
        row = rows.get(edit.get("id"))
        if row is None:
            raise ValueError("Unknown event")
        start = float(edit.get("start_sec", row["start_sec"]))
        end = float(edit.get("end_sec", row["end_sec"]))
        if not 0 <= start < end <= maximum + 1e-6:
            raise ValueError(f"Invalid time range for {row['text']}")
        family = edit.get("color_family", row.get("color_family"))
        if family is not None and family not in ("a", "i", "u", "e", "o"):
            raise ValueError("Unknown vowel")
        disabled = edit.get("disabled", row.get("disabled", False))
        if not isinstance(disabled, bool):
            raise ValueError("Invalid disabled state")
        if family is not None:
            row["color_family"] = family
            row["nasal_hold"] = False
        row.update(source="manual", timing="manual", start_sec=start, end_sec=end, disabled=disabled,
                   vowel_delay_sec=min(row.get("vowel_delay_sec", 0), end-start))
        for child in document["events"]:
            if child["kind"] == "closure" and (child.get("parent_id") == row["id"]
                                                  or child["id"].startswith(row["id"] + "/")):
                child["disabled"] = True
    document["events"].sort(key=lambda row: (row["start_sec"], row["id"]))
    return document


def edit_export(task, config, previous, updates):
    task.folder.mkdir(parents=True)
    events = task.folder / "events.json"
    parent_manifest = load_json(previous.folder / "job_inputs.json")
    write_json(events, edited(load_json(Path(parent_manifest["events"])), updates))
    settings = previous.result["settings"]
    env = {**os.environ, "LYRICVMD_FAST_EXPORT": "1"}
    run_export(task, sys.executable, env, settings,
               ["--resume-from", "curves", "--previous-job", previous.folder, "--events", events])
    audio = Path(previous.result["audio"])
    return publish(task, config, Path(previous.result["source"]), audio, settings)


def publish(task, config, source, audio, settings):
    task.check()
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    stem = safe_name(source.stem)
    vmd = output / f"{stem}-{task.id[:8]}.vmd"
    save_file(task.folder / "mouth.vmd", vmd)
    return {"output": str(vmd), "audio": str(audio), "source": str(source), "settings": settings}


def save_file(source, destination):
    staged = destination.with_name(f".lyricvmd-{uuid.uuid4().hex}.part")
    try:
        shutil.copyfile(source, staged)
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def preview(task):
    import numpy as np
    import soundfile as sf
    from languages import rules
    from mouth import interpolate, read_vmd

    if task.state != "done" or not task.result.get("output"):
        raise ValueError("The job has no finished export")
    event_path = Path(load_json(task.folder / "job_inputs.json")["events"])
    doc = load_json(event_path)
    report = load_json(task.folder / "report.json")
    tracks = read_vmd(task.folder / "mouth.vmd")
    count = doc["last_frame"] + 1
    weights = interpolate(tracks, MORPHS, count)
    audio = Path(task.result["audio"])
    info = sf.info(audio)
    stride = max(1, math.ceil(info.frames/1800))
    peaks = [float(np.abs(chunk).max()) for chunk in sf.blocks(audio, blocksize=stride, dtype="float32")]
    events = []
    for row in doc["events"]:
        if row["kind"] != "viseme":
            continue
        family = rules(row.get("language", doc["language"]))["simplified"]["finals"].get(row.get("final"), "a")
        review = bool(row.get("alignment_issues") or row.get("spectral_review") or row.get("phone_review")
                      or row.get("confidence", 0) < .55 or row.get("source") == "estimated")
        events.append({**{key: row.get(key) for key in ("id", "text", "confidence", "start_sec", "end_sec")},
                       "disabled": bool(row.get("disabled")), "color_family": row.get("color_family", family),
                       "review": review})
    unresolved = doc.get("qa", {}).get("unresolved", [])
    start, end = report["frame_range_inclusive"]
    total = weights.sum(axis=1)[start:end+1]
    pairs = (total[1:] > .05) & (total[:-1] > .05)
    hold = float(np.count_nonzero(pairs & (np.abs(np.diff(total)) < .005)) / max(1, pairs.sum()))
    best = report["energy_sync"]["adaptive"]["best"]
    review_segments = doc.get("qa", {}).get("review_segments", {})
    review_count = (sum(row["review"] for row in events) + len(unresolved)
                    + sum(len(review_segments.get(k, [])) for k in ("fast_lines", "harmony_lines", "breath_candidates")))
    return {"fps": doc["fps"], "duration": info.duration, "peaks": peaks, "events": events, "unresolved": unresolved,
            "weights": weights.round(5).tolist(), "opening": weights.sum(axis=1).round(5).tolist(),
            "qa": {"keys": sum(map(len, tracks.values())), "hold": hold, "energy": best,
                   "lead_frames": report["lead_frames"],
                   "false_open": len(report["no_vocal_open_frames"]), "review": review_count,
                   "readback": report["vmd_readback_ok"]}}
