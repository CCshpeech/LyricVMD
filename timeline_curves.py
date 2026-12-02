"""Evaluate editable mouth events at the model's motion frame rate."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from event_timeline import digest
from lyrics_lipsync import load_json, vocal_samples
from mouth import energy_level, interpolate, note_pitch, read_vmd
from mouth_clarity import dominant_hold, match_opening, opening_metrics


SOURCE = {"estimated": 1, "lyrics": 2, "manual": 3}


def smoothstep(x):
    clipped = np.clip(x, 0, 1)
    return clipped * clipped * (3 - 2 * clipped)


def motion_range(first, last, count):
    if not 0 <= first <= last < count:
        raise ValueError("Motion range must be inside the source frame clock")
    return slice(first, last + 1)


def frames_of(event, fps, count):
    lo = min(count, max(0, round(event["start_sec"] * fps)))
    hi = min(count, max(lo + 1, round(event["end_sec"] * fps)))
    return lo, hi


def active_events(document):
    events = document["events"]
    if len({row["id"] for row in events}) != len(events):
        raise ValueError("Duplicate event IDs")
    if document["schema_version"] != 1:
        raise ValueError("Unsupported timeline version")
    duration = (document["last_frame"]+1)/document["fps"]
    enabled = [row for row in events if not row.get("disabled",False)]
    for row in enabled:
        if (row["source"] not in SOURCE or row["kind"] not in {"viseme","closure"}
                or not 0 <= row["start_sec"] < row["end_sec"] <= duration+1e-6
                or not 0 <= row["confidence"] <= 1):
            raise ValueError(f"Invalid timeline event: {row['id']}")
    return enabled


def hold_pose(event, model, poses, holds):
    if event.get("nasal_hold") and "color_family" not in event and model.get("nasal_channel"):
        return poses["nasal"]
    return holds[event.get("color_family", event["hold"])]


def sample_poses(event, model, poses, holds, lo, hi, vowel_frame, fps, diphthongs=True):
    elapsed = np.arange(hi - lo) / fps
    length = (hi - lo) / fps
    nasal_hold = event.get("nasal_hold") and "color_family" not in event
    target = hold_pose(event, model, poses, holds)
    if nasal_hold and not model.get("nasal_channel"):
        target = target * model["nasal_end_amplitude"]
    delay = (vowel_frame - lo) / fps
    start_shape = event.get("entry") or event.get("onset_pose")
    plateau_begin = delay
    plateau_end = length
    vectors = np.tile(target, (len(elapsed), 1))
    if start_shape and len(elapsed) >= 3:
        entry = min(length * .26, max(1/fps, delay + (.035 if event.get("entry") else 0)))
        plateau_begin = max(plateau_begin, math.ceil(entry*fps - 1e-8) / fps)
        weight = smoothstep(elapsed / entry)[:, None]
        vectors = (1 - weight) * poses[start_shape] + weight * target
        if event.get("entry") and event.get("onset_pose") and delay >= 1/fps:
            onset = (1 - smoothstep(elapsed / delay))[:, None] * .72
            vectors = (1 - onset) * vectors + onset * poses[event["onset_pose"]]
    exit_shapes = [poses[name] for name in event.get("exit", [])] if diphthongs else []
    nasal = event.get("nasal", False)
    if nasal:
        exit_shapes.append(poses["nasal"] if model.get("nasal_channel")
                           else target * model["nasal_end_amplitude"])
    slide = min(event.get("tail_duration_sec", 0), length * .45)
    tip = length - 1/fps
    # Quantize the hold/tail boundary to a frame so a short fractional
    # interval cannot lose its only expected vowel sample.
    tail_begin = max(plateau_begin, math.ceil((tip - slide)*fps - 1e-8) / fps)
    if exit_shapes and slide > 0 and len(elapsed) >= 4 and tail_begin < tip:
        plateau_end = tail_begin
        segment = (tip - tail_begin) / len(exit_shapes)
        for i, shape in enumerate(exit_shapes):
            begin = tail_begin + segment * i
            goal = target if not i else exit_shapes[i - 1]
            selected = elapsed >= begin
            ratio = smoothstep((elapsed[selected] - begin) / segment)[:, None]
            vectors[selected] = (1 - ratio) * goal + ratio * shape
    stable = (elapsed + 1e-9 >= plateau_begin) & (elapsed <= plateau_end + 1e-9)
    return vectors, stable


def effective_channels(model, language):
    channels = model["channels"]
    names = [row["morph"] for row in channels.values()]
    scales = np.array([row["scale"] for row in channels.values()], dtype=float)
    if (not names or len(set(names)) != len(names) or not np.isfinite(scales).all()
            or np.any(scales < 0)):
        raise ValueError("Invalid PMX channels or scales")
    if model["max_shapes"] < 1 or model["max_shapes"] > len(names):
        raise ValueError("Invalid maximum simultaneous shapes")
    nas = model.get("nasal_channel")
    if nas is not None and nas not in channels:
        raise ValueError("nasal_channel must name a channel in the model")
    if not nas and not 0 < model["nasal_end_amplitude"] < 1:
        raise ValueError("Expected nasal fallback opening between 0 and 1")
    poses = {}
    for label, shape in language["poses"].items():
        weights = shape if label != "nasal" or not nas else {nas: next(iter(shape.values()))}
        weights = np.array([weights.get(channel, 0) for channel in channels], dtype=float)
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() > 1 + 1e-8:
            raise ValueError(f"Invalid viseme pose {label}")
        poses[label] = weights
    return names, scales, poses


def correlation_profile(level, value, radius=15):
    correlations = []
    for lag in range(-radius, radius + 1):
        n = len(level)
        x = level[max(0, -lag):n - max(0, lag)]
        y = value[max(0, lag):n + min(0, lag)]
        r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else None
        correlations.append({"lag_frames": lag, "correlation": r})
    candidates = [r for r in correlations if r["correlation"] is not None]
    best = max(candidates, key=lambda row: row["correlation"]) if candidates else None
    return {"best": best, "zero": correlations[radius]["correlation"], "curve": correlations}


def legacy_energy(samples, rate, fps, count):
    from scipy.ndimage import gaussian_filter1d

    hop = round(rate * .01)
    padded = np.pad(samples, (0, (-len(samples)) % hop))
    rms = np.sqrt(np.mean(padded.reshape(-1, hop)**2, axis=1))
    envelope = np.interp(np.arange(count)/fps, (np.arange(len(rms)) + .5)*hop/rate,
                         gaussian_filter1d(rms, 1.0))
    gate = smoothstep((20 * np.log10(np.maximum(envelope, 1e-6)) + 39) / 14)
    return np.clip((envelope / .21)**.60, 0, 1) * gate


def coverage(activity, masks, weights, zone):
    n = int(activity[zone].sum())
    with_activity = {name: int(np.count_nonzero(activity[zone] & mask[zone])) for name, mask in masks.items()}
    included = with_activity["lyrics"]
    return {"active_frames": n, "lyrics_frames": included,
            "lyrics_fraction": included / n if n else None,
            "estimated_frames": with_activity["estimated"], "manual_frames": with_activity["manual"],
            "lyric_animated_frames": int(np.count_nonzero(activity[zone] & masks["lyrics"][zone] &
                                                          (weights[zone] > .025)))}


def evaluate_timeline(document, language, model, samples, rate, first, last, strength, lead,
                      reference=None, fit_range=None, diphthongs=True):
    if document["schema_version"] != 1 or document["language"] != language["language"]:
        raise ValueError("Timeline version or language does not match the selected rules")
    fps, count = document["fps"], document["last_frame"] + 1
    if not len(samples) or not math.isfinite(strength) or strength <= 0:
        raise ValueError("Empty audio or invalid amplitude")
    zone = motion_range(first, last, count)
    names, scales, poses = effective_channels(model, language)
    minimum_share = float(model.get("minimum_dominant_share", .8))
    if not 0 <= minimum_share <= 1:
        raise ValueError("Detailed hold share must be between zero and one")
    poses = {shape: weights * scales for shape, weights in poses.items()}
    holds = {shape: dominant_hold(weights, min(1., minimum_share + .025))
             for shape, weights in poses.items()}
    level, threshold = energy_level(samples, rate, fps, count)
    active = level > model["energy_gate"]
    slow = gaussian_filter1d(level, max(1, fps * .065))
    curve = np.zeros((count, len(names)))
    support = {source: np.zeros(count, dtype=bool) for source in SOURCE}
    owner = np.zeros(count, dtype=np.int8)
    owner_event = np.full(count, -1)
    events = active_events(document)
    shapes = sorted((row for row in events if row["kind"] == "viseme"),
                    key=lambda row: (row["start_sec"], row["id"]))
    ranges = [frames_of(row, fps, count) for row in shapes]
    evaluation = {}
    close_events = {}
    breath_frames = set()
    for i, (event, (lo, hi)) in enumerate(zip(shapes, ranges, strict=True)):
        if lo >= hi:
            continue
        v0 = round((event["start_sec"] + event.get("vowel_delay_sec", 0)) * fps)
        vowel_frame = max(lo, min(hi-1, v0))
        values, stable = sample_poses(event, model, poses, holds, lo, hi, vowel_frame, fps, diphthongs)
        length = hi - lo
        prev_hi = ranges[i-1][1] if i else -100
        next_lo = ranges[i+1][0] if i+1 < len(ranges) else count + 100
        line = event.get("line_id")
        near = max(1, round(fps * .07))
        follows = bool(i and line and shapes[i-1].get("line_id") == line and 0 <= lo-prev_hi <= near)
        leads = bool(i+1 < len(shapes) and line and shapes[i+1].get("line_id") == line
                     and 0 <= next_lo-hi <= near)
        sustain = slice(vowel_frame, hi)
        note = float(np.percentile(slow[sustain], 65))
        f0 = note_pitch(samples, rate, event["start_sec"] + event.get("vowel_delay_sec", 0), event["end_sec"])
        pitch = 1 if not f0 else 1 + .06 * float(np.clip(math.log2(f0 / 330), -1, 1))
        envelope = .16 + .84 * np.clip(.42 * note + .58 * slow[lo:hi], 0, 1) ** .67
        if not follows:
            attack = max(.5, min(length*.6, model["attack_ms"] * fps / 1000))
            envelope *= smoothstep((np.arange(length) + .65) / attack)
        if not leads:
            release = max(.5, min(length*.8, model["release_ms"] * fps / 1000))
            envelope *= smoothstep((np.arange(length, 0, -1) - .2) / release)
        gain = float(event.get("gain", 1.))
        if not math.isfinite(gain) or gain < 0:
            raise ValueError(f"Invalid gain for {event['id']}")
        weights = values * (envelope * strength * pitch * gain)[:, None]
        priority = SOURCE[event["source"]]
        selected = np.arange(lo, hi)[owner[lo:hi] <= priority]
        owner[selected] = priority
        owner_event[selected] = i
        curve[selected] = weights[selected-lo]
        support[event["source"]][lo:hi] = True
        if follows and prev_hi < lo:
            alpha = smoothstep(np.arange(1, lo-prev_hi+1) / (lo-prev_hi+1))[:, None]
            curve[prev_hi:lo] = (1 - alpha)*curve[prev_hi-1] + alpha*curve[lo]
        safe_pose = hold_pose(event, model, poses, holds)
        family = names[int(np.argmax(safe_pose))] if np.any(safe_pose) else None
        evaluation[event["id"]] = {"id":event["id"], "text":event.get("text"), "pinyin":event.get("pinyin"),
                                   "line_id":event.get("line_id"), "source":event["source"],
                                   "frames":[lo, hi - 1], "expected_morph":family,
                                   "closure_expected":event.get("closure_expected", False),
                                   "stable_source":(np.flatnonzero(stable) + lo).tolist(),
                                   "owner_event":i,
                                   "start_of_vowel":sustain.start}

    for event in (row for row in events if row["kind"] == "closure"):
        lo, hi = frames_of(event, fps, count)
        curve[lo:hi] = 0
        if event.get("closure_method") == "breath_candidate":
            breath_frames.update(f - lead for f in range(lo, hi) if first <= f - lead <= last)
        if event.get("parent_id"):
            close_events[event["parent_id"]] = {
                "frames": list(range(lo - lead, hi - lead)), "method": event.get("closure_method", "manual")
            }
    curve[curve < model["minimum_component"]] = 0
    order = np.argsort(-curve, axis=1, kind="stable")
    curve[np.arange(count)[:, None], order[:, model["max_shapes"]:]] = 0
    curve /= np.maximum(1.0, curve.sum(axis=1) / .999999)[:, None]
    if lead:
        delayed = np.zeros_like(curve)
        if abs(lead) < count:
            src = slice(max(0, lead), count + min(0, lead))
            dst = slice(max(0, -lead), count - max(0, lead))
            delayed[dst] = curve[src]
        curve = delayed
    curve[~active] = 0
    opening_calibration = None
    if reference is not None:
        fit_first, fit_last = fit_range or [first, last]
        curve, opening_calibration = match_opening(curve, reference, motion_range(fit_first, fit_last, count))
        opening_calibration["frame_range_inclusive"] = [fit_first, fit_last]
    curve[:first] = curve[last + 1:] = 0
    total = curve.sum(axis=1)
    audit = []
    for check in evaluation.values():
        start, end = (frame - lead for frame in check["frames"])
        if start > last or end < first:
            continue
        ordinal = check.pop("owner_event")
        check["stable_frames"] = [f - lead for f in check.pop("stable_source")
                                  if first <= f - lead <= last and owner_event[f] == ordinal]
        hold = [f for f in check["stable_frames"] if total[f] > 0]
        observed = hold[len(hold)//2] if hold else None
        actual = None if observed is None else names[int(np.argmax(curve[observed]))]
        check.update(main_frame=observed, actual_morph=actual, main_matches=actual == check["expected_morph"])
        if check["closure_expected"]:
            data = close_events.get(check["id"], {"frames": [], "method": "missing"})
            assessable = first < check["start_of_vowel"] - lead
            observed_closure = [f for f in data["frames"] if first <= f <= last and
                                f < check["start_of_vowel"] - lead and total[f] <= 1e-8]
            check.update(closure_frames=observed_closure, closure_method=data["method"], closure_assessable=assessable,
                         closure_hit=bool(observed_closure))
        audit.append(check)
    old_level = legacy_energy(samples, rate, fps, count)
    report = {
        "frame_range_inclusive": [first, last], "lead_frames": lead, "amplitude": strength,
        "dominant_share_minimum":minimum_share, "opening_calibration":opening_calibration,
        "breath_frames":sorted(breath_frames),
        "max_shapes": model["max_shapes"], "low_energy_frames": int((~active[zone]).sum()),
        "no_vocal_open_frames": (np.flatnonzero((~active[zone]) & (total[zone] > 0)) + first).tolist(),
        "energy_gate": {"normalized": model["energy_gate"], "rms_cutoff": threshold},
        "coverage": {"adaptive": coverage(active, support, total, zone),
                     "legacy_gate_on_current_vocals": coverage(old_level > .16, support, total, zone)},
        "energy_sync": {"adaptive": correlation_profile(level[zone], total[zone]),
                        "legacy_gate_on_current_vocals": correlation_profile(old_level[zone], total[zone], 6)},
        "per_event": audit,
        "event_count_by_source": {name: sum(e["source"] == name for e in events) for name in SOURCE},
        "tail_count_by_method": {
            method: sum(e.get("tail_method") == method for e in shapes)
            for method in ("spectral_transition", "rule")
        },
        "vowel_onset_count_by_method": {
            method: sum(e.get("vowel_onset_evidence", {}).get("method") == method for e in shapes)
            for method in ("phone_posterior", "ctc_peak", "forced_alignment")
        },
        "range_open_p90": float(np.percentile(total[zone][total[zone] > .05], 90))
        if np.any(total[zone] > .05) else None,
    }
    return names, curve, level, old_level, report


def curves(args):
    timeline = load_json(args.events)
    if timeline["audio_sha256"] != digest(args.audio):
        raise ValueError("Event timeline was generated for a different vocal WAV")
    from languages import poses_for, rules
    language = rules(timeline["language"]) if args.language_rules is None else load_json(args.language_rules)
    poses = timeline.get("poses") or poses_for([timeline["language"]])
    language = dict(language, poses={**poses, **language.get("poses", {})})
    model = load_json(args.model)
    count = timeline["last_frame"] + 1
    first, last = args.range or [0, count - 1]
    strength = model["amplitude"] if args.strength is None else model["strength_presets"][args.strength]
    lead = model["lead_frames"] if args.lead is None else args.lead
    samples, rate = vocal_samples(args.audio, 16000)
    names = [row["morph"] for row in model["channels"].values()]
    old = interpolate(read_vmd(args.reference_vmd), names, count) if args.reference_vmd else None
    if args.match_opening and old is None:
        raise ValueError("--match-opening requires --reference-vmd")
    reference = old.sum(axis=1) if args.match_opening else None
    energy_reference = None
    qa_reference = {}
    if args.preset == "simplified":
        from simplified_curves import evaluate_simplified
        defaults = load_json(Path(__file__).with_name("model_sees.json"))
        model["simplified"] = {**defaults["simplified"],**model.get("simplified",{})}
        for key, channel in model["channels"].items():
            channel.setdefault("simplified_max",defaults["channels"].get(key,{}).get("simplified_max",1.))
        color = model["simplified"]["color_strength"] if args.color_strength is None else args.color_strength
        names, curve, level, old_level, qa, energy_reference = evaluate_simplified(
            timeline, model, samples, rate, first, last, strength, lead, color,
            bool(args.diphthongs), reference, args.opening_fit_range, args.opening_deadband)
    else:
        names, curve, level, old_level, qa = evaluate_timeline(
            timeline, language, model, samples, rate, first, last, strength, lead,
            reference, args.opening_fit_range, args.diphthongs is not False)
        qa["preset"] = "detailed"
    if energy_reference is not None:
        qa_reference["vocal_energy"] = energy_reference
    if old is not None:
        qa_reference["reference_opening_curve"] = old.sum(axis=1)
    qa["events_sha256"] = digest(args.events)
    qa["model"] = model["name"]
    qa["timeline_qa"] = timeline["qa"]
    qa["key_tolerance"] = model["key_tolerance"]
    if args.baseline_report:
        baseline = load_json(args.baseline_report)
        total = baseline["vocal_active_frames"]
        covered = baseline["recognized_active_frames"]
        qa["legacy_baseline"] = {"active_frames": total, "recognized_active_frames": covered,
                                 "recognized_fraction": covered / total, "scope": "full_song",
                                 "energy_sync": baseline["energy_sync"]}
    if old is not None:
        qa["reference_opening"] = opening_metrics(old[first:last+1])
        qa["reference_open_p90"] = qa["reference_opening"]["opening_total"]["p90"]
    if args.comparison_vmd:
        qa["additional_opening_comparisons"] = {
            path.name: opening_metrics(interpolate(read_vmd(path), names, count)[first:last+1])
            for path in args.comparison_vmd
        }
    with args.output.open("xb") as file:
        np.savez_compressed(file, weights=curve, morphs=names, energy=level,
                            legacy_energy=old_level, fps=timeline["fps"],
                            source_digest=timeline["audio_sha256"], qa=json.dumps(qa, ensure_ascii=False),
                            **qa_reference)


def configure_curves(subs):
    parser = subs.add_parser("curves", help="Evaluate editable events on source frames")
    for name in ("events", "audio", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--language-rules", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("model_sees.json"))
    parser.add_argument("--strength", help="Strength preset key, e.g. 100 or 120")
    parser.add_argument("--lead", type=int)
    parser.add_argument("--preset", choices=("simplified","detailed"), default="simplified")
    parser.add_argument("--color-strength", type=float, help="Simplified vowel tint, 0 to 1")
    parser.add_argument("--opening-deadband", type=float, help="Hold-plateau deadband while open (0 to 0.5)")
    parser.add_argument("--diphthongs", action=argparse.BooleanOptionalAction, default=None,
                        help="Control vowel tail glides for the selected preset")
    parser.add_argument("--range", type=int, nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--reference-vmd", type=Path)
    parser.add_argument("--comparison-vmd", type=Path, action="append")
    parser.add_argument("--match-opening", action="store_true", help="Match median and p90 of the reference amplitude")
    parser.add_argument("--opening-fit-range", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="Use this shared calibration window for excerpts and full-song exports")
    parser.add_argument("--baseline-report", type=Path)
    parser.set_defaults(run=curves)
