"""Run and resume the file-based lyric alignment pipeline."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

from lyrics_lipsync import load_json, write_json


STAGES = ("separate", "prepare", "align", "evidence", "events", "curves", "keys", "vmd")
ENTRY = Path(__file__).with_name("lyrics_lipsync.py")


def execute(stage, *arguments):
    print(f"[{stage}]", flush=True)
    arguments = [stage, *map(str, arguments)]
    if os.environ.get("LYRICVMD_FAST_EXPORT") == "1" and stage in STAGES[5:]:
        from lyrics_lipsync import main
        main(arguments)
        return
    command = [sys.executable, "-B", "-X", "utf8", str(ENTRY), *arguments]
    subprocess.run(command, check=True)


def empty_events(vocals, output, fps, last, language):
    import soundfile as sf
    from event_timeline import digest

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive animation FPS")
    last = round(sf.info(vocals).duration * fps) - 1 if last is None else last
    if last < 0:
        raise ValueError("Audio is too short for the selected frame rate")
    print("[events]\nEnergy-only mode: lyric preparation, alignment and phone evidence skipped.", flush=True)
    write_json(output, {"schema_version": 1, "language": language, "fps": fps, "last_frame": last,
                        "audio_sha256": digest(vocals), "audio_offset_frames": 0,
                        "events": [], "qa": {"mode": "energy-only"}})


def run(args):
    job = args.work_dir.resolve()
    previous = args.previous_job.resolve() if args.previous_job else job
    index = STAGES.index(args.resume_from)
    if job == previous and index and args.previous_job:
        raise ValueError("Use a new output directory when passing --previous-job")
    job.mkdir(parents=True, exist_ok=True)
    prior_manifest = previous/"job_inputs.json"
    upstream = load_json(prior_manifest) if index and prior_manifest.exists() else {}

    def artifact(stage, name):
        if STAGES.index(stage) >= index:
            return job / name
        direct = previous / name
        return direct if direct.exists() else Path(upstream.get(stage,direct))

    if args.vocals:
        vocals = args.vocals.resolve(strict=True)
        if not index:
            write_json(job/"separation.json", {"engine":"provided stem","vocals":str(vocals),
                                               "audio_offset_samples":0})
    else:
        if not index:
            if not args.audio:
                raise ValueError("Supply --audio or a sample-zero-matched --vocals")
            execute("separate","--audio",args.audio,"--work-dir",job,"--device",args.device)
        vocals = Path(load_json(artifact("separate","separation.json"))["vocals"])

    prepared = (args.pronunciations or artifact("prepare","pronunciations.json")).resolve()
    alignment = artifact("align","alignment.json")
    evidence = artifact("evidence","evidence.npz")
    events = (args.events or artifact("events","events.json")).resolve()
    curves = artifact("curves","curves.npz")
    keys = artifact("keys","keys.json")
    sofa = []
    if args.checkpoint or args.sofa_source:
        if not (args.checkpoint and args.sofa_source):
            raise ValueError("Pass both --checkpoint and --sofa-source")
        sofa = ["--sofa-source",args.sofa_source,"--checkpoint",args.checkpoint]
    if not args.no_lyrics and index <= STAGES.index("prepare") and not args.pronunciations:
        if not args.lyrics:
            raise ValueError("Supply --lyrics or an existing --pronunciations table")
        execute("prepare","--lyrics",args.lyrics,"--language",args.language,"--output",prepared)
    if not args.no_lyrics and index <= STAGES.index("align"):
        bounds = [] if args.last_frame is None else ["--last-frame",args.last_frame]
        limit = [] if args.min_confidence is None else ["--min-confidence",args.min_confidence]
        execute("align","--audio",vocals,"--lyrics",prepared,"--output",alignment,
                "--fps",args.fps,"--device",args.device,"--threads",args.threads,
                "--backend",args.backend,*sofa,*bounds,*limit)
    if not args.no_lyrics and index <= STAGES.index("evidence") and sofa and args.backend != "mms":
        primary = load_json(alignment).get("language", args.language)
        execute("evidence","--audio",vocals,"--output",evidence,"--language",primary,
                "--device",args.device,"--threads",args.threads,*sofa)
    elif not args.no_lyrics and index <= STAGES.index("evidence") and os.environ.get("LYRICVMD_OFFLINE"):
        print("[evidence]\nSOFA phone evidence is unavailable for this backend.", flush=True)
    if args.no_lyrics and index <= STAGES.index("events"):
        empty_events(vocals, events, args.fps, args.last_frame, args.language)
    elif index <= STAGES.index("events") and not args.events:
        extra = ["--evidence",evidence] if evidence.is_file() else []
        manual = args.keep_manual
        if manual is None and args.previous_job:
            existing = previous/"events.json"
            candidate = existing if existing.is_file() else Path(upstream.get("events",existing))
            manual = candidate if candidate.is_file() else None
        if manual:
            extra.extend(["--keep-manual",manual])
        if not args.estimate_unwritten:
            extra.append("--no-estimates")
        if args.extend_voiced_tails:
            extra.append("--extend-voiced-tails")
        execute("events","--audio",vocals,"--alignment",alignment,"--output",events,*extra)
    if index <= STAGES.index("curves"):
        bounds = [] if args.range is None else ["--range",*args.range]
        lead = [] if args.lead is None else ["--lead",args.lead]
        color = [] if args.color_strength is None else ["--color-strength",args.color_strength]
        deadband = [] if args.opening_deadband is None else ["--opening-deadband",args.opening_deadband]
        glides = [] if args.diphthongs is None else ["--diphthongs" if args.diphthongs else "--no-diphthongs"]
        strength = [] if args.strength is None else ["--strength", args.strength]
        preset = args.preset
        if args.no_lyrics:
            preset = "simplified"
            lead, color, glides = ["--lead", 0], ["--color-strength", 0], ["--no-diphthongs"]
        execute("curves","--audio",vocals,"--events",events,"--model",args.model,
                "--output",curves,"--preset",preset,*bounds,*lead,*color,*deadband,*glides,*strength)
    if index <= STAGES.index("keys"):
        tolerance = [] if args.tolerance is None else ["--tolerance",args.tolerance]
        execute("keys","--curves",curves,"--output",keys,*tolerance)
    execute("vmd","--keys",keys,"--output",job/"mouth.vmd","--report",job/"report.json")
    if not (job/"separation.json").exists():
        write_json(job/"separation.json", {"engine":"resumed job","vocals":str(vocals),
                                           "audio_offset_samples":0})
    manifest = job/"job_inputs.json"
    if not manifest.exists():
        write_json(manifest, {k:str(p) for k,p in dict(prepare=prepared, align=alignment,
                   evidence=evidence, events=events, curves=curves, keys=keys).items()})


def draft(args):
    from faster_whisper import WhisperModel

    model = WhisperModel(str(args.whisper_model.resolve(strict=True)), device=args.device,
                         compute_type="int8" if args.device == "cpu" else "float16", local_files_only=True)
    audio = str(args.audio)
    if args.waveform:
        from lyrics_lipsync import vocal_samples
        audio, _ = vocal_samples(args.audio, 16000)
    segments, _ = model.transcribe(audio, language=args.whisper_language,
                                   vad_filter=True, condition_on_previous_text=False)
    write_json(args.output, {"review_status":"unreviewed","language":args.language,
               "lines":[{"text":r.text.strip(),"start_sec":r.start,"end_sec":r.end}
                        for r in segments if r.text.strip()]})


def configure_run(subs):
    p = subs.add_parser("run", help="Run or resume a job without overwriting source-stage files")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--previous-job", type=Path)
    p.add_argument("--resume-from", choices=STAGES, default="separate")
    p.add_argument("--no-lyrics", action="store_true", help="Export a neutral mouth from vocal energy alone")
    for name in ("audio","vocals","lyrics","pronunciations","events","keep-manual","checkpoint","sofa-source"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--model", type=Path, default=ENTRY.with_name("model_sees.json"))
    p.add_argument("--language", default="cmn")
    p.add_argument("--backend", default="auto")
    p.add_argument("--device", default="cpu")
    p.add_argument("--fps", type=float, default=30.)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--last-frame", type=int)
    p.add_argument("--min-confidence", type=float)
    p.add_argument("--lead", type=int)
    p.add_argument("--preset", choices=("simplified","detailed"), default="simplified")
    p.add_argument("--color-strength", type=float)
    p.add_argument("--opening-deadband", type=float)
    p.add_argument("--diphthongs", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--strength", choices=("80","100","120"))
    p.add_argument("--tolerance", type=float)
    p.add_argument("--range", type=int, nargs=2)
    p.add_argument("--estimate-unwritten", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--extend-voiced-tails", action="store_true")
    p.set_defaults(run=run)
    p = subs.add_parser("draft", help="Transcribe a local model to explicitly unreviewed lyrics")
    for name in ("audio","whisper-model","output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--language", required=True)
    p.add_argument("--whisper-language")
    p.add_argument("--waveform", action="store_true", help="Decode a WAV with SoundFile before transcribing")
    p.add_argument("--device", default="cpu")
    p.set_defaults(run=draft)
