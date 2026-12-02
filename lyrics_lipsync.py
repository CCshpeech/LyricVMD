"""Prepare editable pinyin, force-align a vocal stem, then export sparse MMD morphs."""

import argparse
import json
import math
from pathlib import Path

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def prepare(args):
    from lyrics_input import load_text, prepare_document
    if args.lyrics.suffix.lower() == ".json":
        document = load_json(args.lyrics)
    else:
        document = load_text(args.lyrics.read_text(encoding="utf-8-sig"))
    if document.get("review_status") == "unreviewed":
        raise ValueError("Review the transcription and mark it reviewed before alignment")
    write_json(args.output, prepare_document(document, args.language))


def vocal_samples(path, rate=None):
    import soundfile as sf
    from scipy.signal import resample_poly

    samples, source_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if rate is not None and source_rate != rate:
        divisor = math.gcd(source_rate, rate)
        mono = resample_poly(mono, rate // divisor, source_rate // divisor)
        return mono, rate
    return mono, source_rate


def time_windows(lines, duration):
    timed = ["start_sec" in line for line in lines]
    if not any(timed):
        return [(0.0, duration, lines)]
    if not all(timed):
        raise ValueError("Provide either a start for every line or a fully untimed transcript")
    starts = [float(line["start_sec"]) for line in lines]
    windows = []
    for index, line in enumerate(lines):
        lo = starts[index]
        limit = starts[index + 1] if index + 1 < len(starts) else duration
        hi = float(line.get("end_sec", limit))
        if not 0 <= lo < hi <= limit or hi > duration:
            raise ValueError(f"Invalid or overlapping window for {line['id']}: {lo}–{hi}")
        windows.append((lo, hi, [line]))
    return windows


def align_legacy(args):
    from sofa_backend import Sofa

    if args.fps <= 0 or not 0 <= args.min_confidence <= 1:
        raise ValueError("Invalid FPS or confidence threshold")
    lyrics = load_json(args.lyrics)
    lines = lyrics["lines"]
    if not lines or any(not line["tokens"] for line in lines):
        raise ValueError("Each lyric line must contain at least one pronunciation token")
    if len({line["id"] for line in lines}) != len(lines):
        raise ValueError("Duplicate lyric line ID")
    model = Sofa(args.sofa_source, args.checkpoint, args.device, args.threads)
    samples, rate = vocal_samples(args.audio, model.rate)
    duration = len(samples) / rate
    last_frame = args.last_frame if args.last_frame is not None else int(duration * args.fps + 0.5) - 1
    if last_frame < 0:
        raise ValueError("Invalid motion duration")
    words = []
    line_results = []
    windows = time_windows(lines, duration)
    if args.mms and not all(len(group) == 1 and hi - lo <= 30 for lo, hi, group in windows):
        raise ValueError("MMS cross-check expects explicit lyric-line windows no longer than 30 seconds")
    mms_results = []
    if args.mms:
        from mms_backend import Mms
        mms = Mms(args.device)
        mms_audio, _ = vocal_samples(args.audio, mms.rate)
    for lo, hi, group in windows:
        selection = [token for line in group for token in line["tokens"]]
        print(f"SOFA {group[0]['id']}–{group[-1]['id']}: {lo:.2f}–{hi:.2f}s, {len(selection)} tokens", flush=True)
        first, past = round(lo * rate), round(hi * rate)
        try:
            aligned, overall = model.align(samples[first:past], first / rate, selection)
            error = None
        except (AssertionError, ValueError) as exc:
            error = str(exc) or type(exc).__name__
            aligned = [None] * len(selection)
            overall = None
        if args.mms:
            mms_results.append({"id": group[0]["id"], "words": mms.align(mms_audio, lo, hi, selection)})
        pos = 0
        for line in group:
            line_words = []
            for token_index, token in enumerate(line["tokens"]):
                match = aligned[pos]
                pos += 1
                row = dict(token, line_id=line["id"], token_index=token_index,
                           singer=line.get("singer", "未标注"))
                if match is None:
                    row.update(start_sec=None, end_sec=None, start_frame=None, end_frame=None,
                               confidence=None, phones=[], low_confidence=True, issues=[error])
                else:
                    row.update(match)
                    row["end_sec"] = min(row["end_sec"], duration)
                    row["start_frame"] = max(0, min(last_frame, round(row["start_sec"] * args.fps)))
                    row["end_frame"] = max(0, min(last_frame, math.ceil(row["end_sec"] * args.fps) - 1))
                    issues = []
                    if row["confidence"] < args.min_confidence:
                        issues.append("weak_phone_posterior")
                    if row["end_sec"] - row["start_sec"] < 0.045:
                        issues.append("syllable_under_45ms")
                    if row["end_sec"] - row["start_sec"] > 3.0:
                        issues.append("syllable_over_3s")
                    row.update(low_confidence=bool(issues), issues=issues)
                line_words.append(row)
            words.extend(line_words)
            line_results.append({
                "id": line["id"], "text": line["text"], "singer": line.get("singer", "未标注"),
                "start_sec": line_words[0]["start_sec"], "end_sec": line_words[-1]["end_sec"],
                "window_sec": [lo, hi], "sofa_window_confidence": overall,
                "low_confidence_tokens": [r["token_index"] for r in line_words if r["low_confidence"]],
                "audit": line.get("audit"),
            })
    result = {
        "aligner": "SOFA v1.0.3 / Mandarin singing v1.0.0",
        "confidence_method": "geometric mean of per-phone peak unmasked posteriors; boundary accuracy is uncalibrated",
        "low_confidence_threshold": args.min_confidence,
        "audio_offset_frames": 0, "fps": args.fps, "last_frame": last_frame,
        "vocal_duration_sec": duration, "lines": line_results, "tokens": words
    }
    if args.mms:
        from alignment_review import refine
        result = refine(result, mms_results)
    write_json(args.output, result)


def input_file(parser, name):
    parser.add_argument(name, required=True, type=Path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    prep = subs.add_parser("prepare", help="Convert text/LRC/enhanced LRC/YRC or JSON to editable pronunciations")
    for name in ("--lyrics", "--output"):
        input_file(prep, name)
    prep.add_argument("--language", default="cmn")
    prep.set_defaults(run=prepare)
    fit = subs.add_parser("align", help="Align reviewed pronunciations against a vocal WAV")
    for name in ("--audio", "--lyrics", "--output"):
        input_file(fit, name)
    fit.add_argument("--sofa-source", type=Path)
    fit.add_argument("--checkpoint", type=Path)
    fit.add_argument("--backend", default="auto")
    fit.add_argument("--fps", type=float, default=30)
    fit.add_argument("--last-frame", type=int)
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--threads", type=int, default=6)
    fit.add_argument("--min-confidence", type=float)
    fit.add_argument("--mms", action="store_true", help="Cross-check timed lyric lines with MMS_FA")
    from multilingual_align import align
    fit.set_defaults(run=align)
    from mouth import configure_export
    configure_export(subs)
    from acoustic_evidence import configure_acoustic
    configure_acoustic(subs)
    from event_timeline import configure_events
    from timeline_curves import configure_curves
    from pipeline_stages import configure_stages
    from run_pipeline import configure_run
    configure_events(subs)
    configure_curves(subs)
    configure_stages(subs)
    configure_run(subs)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
