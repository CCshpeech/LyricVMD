"""Select a declared acoustic backend and retain supplied word-time priors."""

import math

from languages import rules
from lyrics_input import refresh_reading
from lyrics_lipsync import align_legacy, load_json, time_windows, vocal_samples, write_json


def candidates(args, packs, language):
    if bool(args.sofa_source) != bool(args.checkpoint):
        raise ValueError("Pass both --sofa-source and --checkpoint")
    declared = packs[language].get("backends", ["mms"])
    if args.backend == "auto":
        primary = next((name for name in declared if name.startswith("sofa-") and args.checkpoint), "mms")
    else:
        primary = args.backend
    if primary not in declared:
        raise ValueError(f"{primary} is not declared for {language}")
    if primary.startswith("sofa-") and not args.checkpoint:
        raise ValueError(f"{primary} requires a published checkpoint and matching SOFA source")
    return primary


def letter_result(match, token):
    letters = match["letters"]
    onset = min(int(token.get("onset_letters", 0)), len(letters)-1)
    return {"start_sec": match["start"], "end_sec": match["end"],
            "vowel_start_sec": letters[onset]["start_sec"],
            "confidence": match["mean_score"], "phones": [], "grapheme_spans": letters}


def phone_result(match, token):
    positional = token.get("vowel_phone_index")
    phones = match["phones"]
    if positional is not None and 0 <= positional < len(phones):
        phones[positional]["is_vowel"] = True
        match["vowel_start_sec"] = phones[positional]["start_sec"]
    return match


def priors(group, right):
    tokens = [row for line in group for row in line["tokens"]]
    spans = []
    for i, row in enumerate(tokens):
        marker = row.get("prior")
        if marker is None:
            spans.append(None)
            continue
        lo = float(marker["group_start_sec"])
        index, size = marker["index"], marker["size"]
        end = marker.get("group_end_sec")
        if end is None:
            end = next((r["prior"]["group_start_sec"] for r in tokens[i+1:]
                        if "prior" in r and r["prior"]["index"] == 0), right)
        if not 0 <= lo < end <= right + 1e-5 or not 0 <= index < size:
            raise ValueError(f"Invalid supplied word-time prior for {row['text']!r}")
        spans.append((lo+(end-lo)*index/size, lo+(end-lo)*(index+1)/size))
    for left, right in zip(spans, spans[1:]):
        if left and right and left[1] > right[0]+1e-6:
            raise ValueError("Overlapping sequential word-time priors")
    return spans


def use_prior(match, prior, threshold):
    lo, hi = prior
    duration = hi-lo
    slack = min(.065, duration*.25)
    if match and match["confidence"] >= threshold:
        offset = match["start_sec"] - lo
        ending = match["end_sec"] - hi
        if abs(offset) <= slack and abs(ending) <= slack:
            # Keep the supplied segment ordered even if adjacent acoustic
            # intervals briefly disagree. Refine the vowel attack inside it.
            result = {**match, "start_sec": lo, "end_sec": hi,
                      "vowel_start_sec": min(hi, max(lo, match.get("vowel_start_sec", match["start_sec"]))),
                      "timing": "source_prior", "alignment_offsets_sec": [offset, ending]}
            return result, []
    confidence = match["confidence"] if match else 0.
    result = {"start_sec": lo, "end_sec": hi, "confidence": confidence, "phones": [],
              "timing": "source_prior", "vowel_start_sec": lo}
    return result, ["acoustics_do_not_confirm_word_time"]


def align(args):
    lyrics = load_json(args.lyrics)
    if lyrics.get("review_status") == "unreviewed":
        raise ValueError("Review the transcript before aligning")
    lines = lyrics["lines"]
    if not lines or any(not line.get("tokens") for line in lines):
        raise ValueError("Every line must contain a prepared pronunciation")
    if len({line["id"] for line in lines}) != len(lines) or args.fps <= 0:
        raise ValueError("Duplicate line ID or invalid FPS")
    language = lyrics.get("language", "cmn")
    for line in lines:
        line["tokens"] = [refresh_reading(row,language) for row in line["tokens"]]
    packs = {lang: rules(lang) for lang in {language, *(row.get("language",language)
             for line in lines for row in line["tokens"])}}
    primary = candidates(args, packs, language)
    thresholds = packs[language].get("alignment_thresholds", {})
    if args.min_confidence is not None and not 0 <= args.min_confidence <= 1:
        raise ValueError("Invalid confidence threshold")

    def confidence_floor(backend):
        return thresholds.get(backend, .28) if args.min_confidence is None else args.min_confidence

    has_priors = any("prior" in row for line in lines for row in line["tokens"])
    if args.mms:
        if len(packs) != 1 or has_priors or not packs[language].get("legacy_mms_review"):
            raise ValueError("Legacy scored MMS cross-check requires a declared single-language pack and line timing")
        args.min_confidence = confidence_floor(primary)
        return align_legacy(args)

    source, rate = vocal_samples(args.audio)
    duration = len(source)/rate
    last = args.last_frame if args.last_frame is not None else round(duration*args.fps)-1
    if last < 0:
        raise ValueError("Invalid motion duration")
    backends = {}
    resampled = {}

    def inference(name, lo, hi, tokens):
        if name not in backends:
            if name == "mms":
                import torch
                from mms_backend import Mms
                torch.set_num_threads(args.threads)
                engine = Mms(args.device)
            else:
                from sofa_backend import Sofa
                engine = Sofa(args.sofa_source, args.checkpoint, args.device, args.threads)
            backends[name] = engine
            if engine.rate not in resampled:
                resampled[engine.rate] = vocal_samples(args.audio, engine.rate)[0]
        engine = backends[name]
        wav = resampled[engine.rate]
        if name == "mms":
            output = engine.align(wav, lo, hi, tokens)
            return [letter_result(match, token) for match, token in zip(output,tokens,strict=True)], None
        first, past = round(lo*engine.rate), round(hi*engine.rate)
        output, score = engine.align(wav[first:past], first/engine.rate, tokens)
        return [phone_result(match, token) for match, token in zip(output,tokens,strict=True)], score

    units, line_results = [], []
    for lo, hi, group in time_windows(lines, duration):
        tokens = [row for line in group for row in line["tokens"]]
        mixed = len({row.get("language",language) for row in tokens} | {language}) > 1
        backend = "mms" if mixed else primary
        threshold = confidence_floor(backend)
        print(f"{backend} {group[0]['id']}–{group[-1]['id']}: {lo:.2f}–{hi:.2f}s, {len(tokens)} units", flush=True)
        error = None
        try:
            results, score = inference(backend, lo, hi, tokens)
        except (AssertionError, ValueError, RuntimeError) as exc:
            if backend not in backends:
                raise
            error = f"{type(exc).__name__}: {exc}"
            print(error, flush=True)
            results, score = [None]*len(tokens), None
        limits = priors(group, hi)
        pos = 0
        for line in group:
            words = []
            for index, token in enumerate(line["tokens"]):
                result, bound = results[pos], limits[pos]
                pos += 1
                issues = []
                row = dict(token, line_id=line["id"], token_index=index, singer=line.get("singer","未标注"),
                           method="MMS_FA" if backend == "mms" else backend.upper())
                if bound is not None:
                    result, issues = use_prior(result, bound, threshold)
                elif result:
                    if result["confidence"] < threshold:
                        issues.append("weak_alignment_evidence")
                    if result["end_sec"] - result["start_sec"] < .040:
                        issues.append("unit_under_40ms")
                if result:
                    row.update(result, low_confidence=bool(issues and bound is None), issues=issues)
                    row["end_sec"] = min(row["end_sec"], duration)
                    row["start_frame"] = min(last,max(0,round(row["start_sec"]*args.fps)))
                    row["end_frame"] = min(last,max(0,math.ceil(row["end_sec"]*args.fps)-1))
                else:
                    row.update(start_sec=None,end_sec=None,start_frame=None,end_frame=None,
                               confidence=None,phones=[],low_confidence=True,issues=[error])
                words.append(row)
            units.extend(words)
            timed = [row for row in words if row["start_sec"] is not None]
            line_results.append({**{k:v for k,v in line.items() if k not in {"tokens","segments"}},
                "start_sec": timed[0]["start_sec"] if timed else None,
                "end_sec": timed[-1]["end_sec"] if timed else None,
                "window_sec": [lo,hi], "backend":backend, "window_confidence":score,
                "low_confidence_threshold":threshold,
                "low_confidence_tokens": [row["token_index"] for row in words if row["low_confidence"]],
                "prior_review_indices": [row["token_index"] for row in words
                                         if row.get("timing") == "source_prior" and row["issues"]]})
    write_json(args.output, {"language":language,"aligner":"/".join(sorted(backends)),
        "confidence_method":"Acoustic score; supplied priors have independent provenance.",
        "low_confidence_threshold":confidence_floor(primary), "audio_offset_frames":0, "fps":args.fps,
        "last_frame":last,"vocal_duration_sec":duration,"lines":line_results,"tokens":units})
