"""Pinyin visemes and morph-only Vocaloid Motion Data 0002."""

from collections import Counter
import math
from pathlib import Path
import re
import struct

import numpy as np

from lyrics_lipsync import load_json, vocal_samples, write_json
from sofa_backend import dictionary_key


def read_vmd(path):
    data = path.read_bytes()
    if data[:30].rstrip(b"\0") != b"Vocaloid Motion Data 0002":
        raise ValueError(f"Unsupported VMD header: {path}")
    bones, = struct.unpack_from("<I", data, 50)
    offset = 54 + 111 * bones
    count, = struct.unpack_from("<I", data, offset)
    tracks = {}
    for i in range(count):
        start = offset + 4 + i * 23
        name = data[start:start + 15].split(b"\0", 1)[0].decode("cp932")
        frame, weight = struct.unpack_from("<If", data, start + 15)
        tracks.setdefault(name, []).append((frame, weight))
    return tracks


def make_tracks(names, keys, curve):
    tracks = {}
    for col, name in enumerate(names):
        tracks[name] = []
        for i, frame in enumerate(keys):
            # Shared knots preserve the total bound. Drop individually redundant flat keys.
            flat = (0 < i < len(keys) - 1
                    and curve[keys[i - 1], col] == curve[frame, col] == curve[keys[i + 1], col])
            if not flat:
                tracks[name].append((frame, float(np.float32(curve[frame, col]))))
    return tracks


def write_tracks_vmd(path, tracks):
    # Same section ordering and model field as the project's lip_build.py.
    header = b"Vocaloid Motion Data 0002".ljust(30, b"\0") + b"lipsync".ljust(20, b"\0")
    rows = []
    for name, track in tracks.items():
        encoded = name.encode("cp932")
        if not encoded or len(encoded) > 15 or b"\0" in encoded:
            raise ValueError(f"Invalid VMD morph name: {name!r}")
        rows.extend(encoded.ljust(15, b"\0") + struct.pack("<If", frame, value)
                    for frame, value in track)
    with path.open("xb") as output:
        output.write(header + struct.pack("<II", 0, len(rows)) + b"".join(rows) + b"\0" * 16)


def write_vmd(path, names, keys, curve):
    write_tracks_vmd(path, make_tracks(names, keys, curve))


def interpolate(tracks, names, count):
    frames = np.arange(count)
    return np.column_stack([
        np.interp(frames, *np.array(sorted(tracks[name])).T)
        if tracks.get(name) else np.zeros(count)
        for name in names
    ])


def energy_level(samples, rate, fps, count):
    if count < 3:
        raise ValueError("At least three animation frames are required")
    edges = np.rint(np.arange(count + 1) * rate / fps).astype(int).clip(0, len(samples))
    cumul = np.r_[0.0, np.cumsum(np.square(samples), dtype=np.float64)]
    rms = np.sqrt((cumul[edges[1:]] - cumul[edges[:-1]]) / np.maximum(1, np.diff(edges)))
    smooth = np.convolve(rms, np.ones(3) / 3, mode="same")
    peak = max(float(np.percentile(smooth, 92)), 1e-8)
    threshold = max(float(np.percentile(smooth, 12)) * 1.7, peak * 0.018)
    return np.clip((smooth - threshold) / max(peak - threshold, 1e-8), 0, 1), threshold


def note_pitch(samples, rate, begin, end):
    from scipy.signal import correlate, find_peaks

    width = round(rate * 0.045)
    if end - begin < 0.045:
        return None
    centers = np.linspace(begin + .0225, end - .0225, min(3, int((end - begin) / .045)))
    estimates = []
    for center in centers:
        start = round(center * rate) - width // 2
        segment = samples[max(0, start):max(0, start) + width]
        if len(segment) != width:
            continue
        centered = (segment - np.mean(segment)) * np.hanning(width)
        autocorr = correlate(centered, centered, method="fft")[width - 1:]
        if autocorr[0] < 1e-8:
            continue
        lo, hi = int(rate / 850), int(rate / 105)
        peaks, _ = find_peaks(autocorr[lo:hi] / autocorr[0], height=.42)
        if len(peaks):
            estimates.append(rate / (peaks[0] + lo))
    return float(np.median(estimates)) if estimates else None


def pinyin_parts(token, config):
    pinyin = dictionary_key(token["pinyin"])
    if "viseme_final" in token:
        return token.get("viseme_initial", ""), token["viseme_final"]
    known_y = {"yi": "i", "ya": "ia", "yo": "o", "ye": "ie", "yao": "iao", "you": "iou",
               "yan": "ian", "yin": "in", "yang": "iang", "ying": "ing", "yong": "iong",
               "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn"}
    known_w = {"wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "uei",
               "wan": "uan", "wen": "uen", "wang": "uang", "weng": "ueng"}
    if pinyin in known_y or pinyin in known_w:
        return "", (known_y | known_w)[pinyin]
    match = re.match(r"^(zh|ch|sh|[bpmfdtnlgkhjqxrzcs])(.+)$", pinyin)
    initial, final = match.groups() if match else ("", pinyin)
    if initial in {"j", "q", "x"} and final.startswith("u"):
        final = "v" + final[1:]
    final = {"iu": "iou", "ui": "uei", "un": "uen", "ue": "ve"}.get(final, final)
    if final == "i" and initial in config["apical_initials"]:
        final = "apical"
    return initial, final


def sparse_keys(curve, mandatory, tolerance):
    points = sorted(set(mandatory) | {0, len(curve) - 1})
    keep = set(points)
    stack = list(zip(points, points[1:]))
    while stack:
        first, last = stack.pop()
        if last - first <= 1:
            continue
        time = np.arange(1, last - first)[:, None] / (last - first)
        linear = (1 - time) * curve[first] + time * curve[last]
        error = np.abs(curve[first + 1:last] - linear).sum(axis=1)
        worst = int(np.argmax(error))
        if error[worst] > tolerance:
            frame = first + 1 + worst
            keep.add(frame)
            stack.extend([(first, frame), (frame, last)])
    return sorted(keep)


def bounds(row, fps, count):
    start = round(row["start_sec"] * fps)
    stop = round(row["end_sec"] * fps)
    lo = max(0, min(count, start))
    hi = max(0, min(count, max(start + 1, stop)))
    return lo, hi


def synthesize(tokens, cfg, level, samples, rate, fps, reference):
    count = len(level)
    names = list(cfg["morphs"])
    poses = {
        pose: np.array([weights.get(name, 0) for name in names], dtype=float)
        for pose, weights in cfg["poses"].items()
    }
    for pose, weights in poses.items():
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() > 1:
            raise ValueError(f"Invalid pose {pose}")
    curve = np.zeros((count, len(names)))
    supported = np.zeros(count, dtype=bool)
    closures = []
    audit = []
    previous = None
    fade_frames = max(1, round(fps / 30))
    for row in tokens:
        item = {
            "line_id": row["line_id"], "token_index": row["token_index"], "text": row["text"],
            "pinyin": row["pinyin"], "low_confidence": row["low_confidence"],
        }
        audit.append(item)
        initial, final = pinyin_parts(row, cfg)
        item.update(initial=initial, final=final, expected_dominant_morph=None,
                    main_frame=None, closure_frame=None)
        if row["low_confidence"] or row["start_sec"] is None:
            item["status"] = "low_confidence_omitted"
            previous = None
            continue
        rule = cfg["finals"].get(final)
        if rule is None:
            item["status"] = "unmapped_final"
            previous = None
            continue
        start, stop = bounds(row, fps, count)
        if stop <= start:
            item["status"] = "outside_motion"
            previous = None
            continue
        supported[start:stop] = True
        item.update(start_frame=start, end_frame=stop - 1, status="generated")
        vowel_sec = row["phones"][-1]["start_sec"]
        vowel_frame = max(start, min(stop - 1, round(vowel_sec * fps)))
        pitch = note_pitch(samples, rate, vowel_sec, row["end_sec"])
        item["pitch_hz_estimate"] = round(pitch, 1) if pitch else None
        pitch_gain = 1.0 if pitch is None else 1 + np.clip(math.log2(pitch / 330), -1, 1) * .07
        note_level = float(np.percentile(level[vowel_frame:stop], 65))
        gain = min(.97, reference * (.28 + .83 * note_level ** .68) * pitch_gain)
        held = poses[rule["hold"]]
        item["expected_dominant_morph"] = cfg["morphs"][names[int(np.argmax(held))]]
        entry_pose = cfg["initials"].get(initial)
        next_frame = start
        voice = []
        if entry_pose == "closed":
            close_at = max(start - 1, min(vowel_frame - 1, start + fade_frames))
            if close_at >= 0:
                closures.append(close_at)
                item["closure_frame"] = close_at
            next_frame = max(start, min(stop - 1, close_at + 1))
            if next_frame < vowel_frame:
                voice.append((next_frame, held * .52))
        elif entry_pose and vowel_frame > start:
            voice.append((start, poses[entry_pose]))
            next_frame = vowel_frame
        if rule.get("entry") and stop - next_frame >= 3:
            voice.append((next_frame, poses[rule["entry"]]))
            next_frame += min(fade_frames, max(1, (stop - next_frame) // 4))
        main_start = max(next_frame, vowel_frame)
        main_end = stop - 1
        if rule.get("exit") or rule.get("nasal"):
            slide = min(max(1, round(fps * .09)), (stop - main_start - 1) // 3)
            main_end -= slide
        voice.append((main_start, held))
        voice.append((main_end, held))
        if main_end < stop - 1:
            targets = rule.get("exit", [])
            for index, pose in enumerate(targets, 1):
                frame = main_end + round((stop - 1 - main_end) * index / len(targets))
                voice.append((frame, poses[pose] * .78))
            if rule.get("nasal"):
                voice.append((stop - 1, held * .49))
        frames = np.arange(start, stop)
        key_frames = sorted(dict(voice))
        values = np.array([dict(voice)[frame] for frame in key_frames]) * gain
        for col in range(len(names)):
            curve[start:stop, col] = np.interp(frames, key_frames, values[:, col])
        # Interpolate only very short intra-line gaps, leaving breath/line gaps closed.
        if previous is not None:
            prev_line, prev_stop = previous
            if prev_line == row["line_id"] and 0 < start - prev_stop <= 2 * fade_frames:
                for frame in range(prev_stop, start):
                    ratio = (frame - prev_stop + 1) / (start - prev_stop + 1)
                    curve[frame] = (1 - ratio) * curve[prev_stop - 1] + ratio * curve[start]
                    supported[frame] = True
        if item["closure_frame"] is not None and item["closure_frame"] >= start:
            curve[start:item["closure_frame"] + 1] = 0
        selection = np.arange(main_start, main_end + 1)
        item["main_frames"] = [main_start, main_end]
        item["main_frame"] = int(selection[np.argmax(level[selection])])
        previous = (row["line_id"], stop)

    unvoiced = (~supported) | (level <= .05)
    curve[unvoiced] = 0
    curve[closures] = 0
    # Lower a single boundary frame before and after silence without widening activity.
    silent = curve.sum(axis=1) == 0
    brows = np.flatnonzero((silent[1:] != silent[:-1])) + 1
    for frame in brows:
        active = frame - 1 if silent[frame] else frame
        curve[active] *= .72
    return curve, audit, unvoiced


def timing_metrics(level, weights):
    def correlate(lead):
        count = len(level)
        x = level[max(0, -lead):count - max(0, lead)]
        y = weights[max(0, lead):count + min(0, lead)]
        return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() and y.std() else None

    correlations = {lead: correlate(lead) for lead in range(-15, 16)}
    valid = {lead: value for lead, value in correlations.items() if value is not None}
    best = max(valid, key=valid.get) if valid else None
    return {"best_offset_frames": best, "best_correlation": valid.get(best),
            "zero_offset_correlation": correlations[0]}


def export(args):
    aligned = load_json(args.alignment)
    config = load_json(args.mapping)
    names = list(config["morphs"].values())
    if len(names) != 5 or len(set(names)) != 5:
        raise ValueError("Provide five distinct target morphs")
    if not 0 < args.gain or not 0 < args.tolerance:
        raise ValueError("Gain and tolerance must be positive")
    count = aligned["last_frame"] + 1
    fps = aligned["fps"]
    first, last = args.range if args.range else (0, count - 1)
    if not 0 <= first <= last < count:
        raise ValueError("Invalid inclusive export frame range")
    samples, rate = vocal_samples(args.audio, 16000)
    level, threshold = energy_level(samples, rate, fps, count)
    reference = args.gain
    old = None
    zone = slice(first, last + 1)
    if args.reference_vmd:
        old = interpolate(read_vmd(args.reference_vmd), names, count).sum(axis=1)
        active = old[zone][old[zone] > .05]
        if len(active):
            reference *= float(np.clip(np.percentile(active, 90) / .9, .35, 1.10))
    desired, audit, silent = synthesize(aligned["tokens"], config, level, samples, rate, fps, reference)
    desired[:first] = 0
    desired[last + 1:] = 0
    zeros = desired.sum(axis=1) == 0
    edges = np.flatnonzero(zeros[1:] != zeros[:-1]) + 1
    checks = [a for a in audit if first <= (a["main_frame"] if a["main_frame"] is not None else -1) <= last]
    mandatory = {first, last, *edges.tolist(), *(edges - 1).tolist()}
    mandatory.update(a["main_frame"] for a in checks)
    keys = sparse_keys(desired, mandatory, args.tolerance)
    write_vmd(args.output, names, keys, desired)
    tracks = read_vmd(args.output)
    restored = interpolate(tracks, names, count)
    weights = restored.sum(axis=1)
    max_error = float(np.abs(restored - desired).sum(axis=1).max())
    if set(tracks) != set(names) or max(weights) > 1.0 or max_error > args.tolerance + 1e-6:
        raise ValueError("Exported VMD failed morph, capacity or interpolation check")
    missing_closures = []
    closed_count = 0
    for a in checks:
        frame = a["main_frame"]
        a["actual_dominant_morph"] = names[int(np.argmax(restored[frame]))] if weights[frame] > 0 else None
        a["main_matches"] = a["actual_dominant_morph"] == a["expected_dominant_morph"]
        if a["initial"] in {"b", "p", "m"}:
            closing = a["closure_frame"]
            a["closed"] = bool(closing is not None and first <= closing < frame and weights[closing] <= 1e-8)
            closed_count += int(a["closed"])
            if not a["closed"]:
                missing_closures.append(a)
    low_energy = level[zone] <= .05
    no_vocal_open = np.flatnonzero(low_energy & (weights[zone] > 1e-8)) + first
    outside_supported_open = np.flatnonzero(silent[zone] & (weights[zone] > 1e-8)) + first
    outside = int(np.count_nonzero(weights[:first])) + int(np.count_nonzero(weights[last + 1:]))
    pilot_tokens = [row for row in aligned["tokens"] if row["start_frame"] is not None
                    and row["start_frame"] <= last and row["end_frame"] >= first]
    generated = {(a["line_id"], a["token_index"]): a for a in checks}
    per_token = []
    for row in pilot_tokens:
        assessment = generated.get((row["line_id"], row["token_index"]))
        if assessment is None:
            initial, final = pinyin_parts(row, config)
            assessment = {key: row[key] for key in ("line_id", "token_index", "text", "pinyin",
                                                    "low_confidence", "issues")}
            expected = config["finals"].get(final)
            assessment.update(initial=initial, final=final,
                              expected_dominant_morph=names[int(np.argmax(poses_for_audit(config, expected)))]
                              if expected else None,
                              status="omitted_or_outside_hold_range")
            if initial in {"b", "p", "m"}:
                missing_closures.append(assessment)
        per_token.append(assessment)
    result = {
        "frame_range_inclusive": [first, last],
        "vmd_readback": {
            "morphs": list(tracks), "keys_per_morph": {k: len(v) for k, v in tracks.items()},
            "frames": [min(f for v in tracks.values() for f, _ in v),
                       max(f for v in tracks.values() for f, _ in v)],
            "maximum_weight_sum": float(weights.max()), "maximum_interpolation_l1_error": max_error,
            "outside_range_open_frames": outside,
        },
        "vowels_checked": len(checks),
        "vowels_matching": sum(a["main_matches"] for a in checks),
        "bilabial_checked": sum(a["initial"] in {"b", "p", "m"} for a in per_token),
        "bilabial_closed": closed_count, "missing_closures": missing_closures,
        "no_vocal_open_frames": no_vocal_open.tolist(),
        "low_energy_frames_tested": int(low_energy.sum()),
        "gated_frames_tested": int(silent[zone].sum()),
        "gated_open_frames": outside_supported_open.tolist(),
        "vocal_gate": {"normalized_threshold": .05, "rms_floor": threshold,
                       "definition": "Separated vocal RMS using lip_energy_check normalization, plus unsupported or unaligned spans excluded from animation"},
        "energy_timing": timing_metrics(level[zone], weights[zone]),
        "new_open_weight_p90": float(np.percentile(weights[zone][weights[zone] > .05], 90))
        if np.any(weights[zone] > .05) else None,
        "old_open_weight_p90": float(np.percentile(old[zone][old[zone] > .05], 90))
        if old is not None and np.any(old[zone] > .05) else None,
        "token_status": dict(Counter(a["status"] for a in audit)),
        "tokens_in_frame_range": len(per_token),
        "per_token": per_token,
        "unmapped": [a for a in audit if a["status"] == "unmapped_final"],
    }
    write_json(args.report, result)


def poses_for_audit(config, rule):
    pose = config["poses"][rule["hold"]]
    return [pose.get(name, 0) for name in config["morphs"]]


def configure_export(subs):
    parser = subs.add_parser("export", help="Create and verify sparse VMDs from alignment JSON")
    for name in ("alignment", "output", "report", "audio"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=Path(__file__).with_name("visemes.json"))
    parser.add_argument("--reference-vmd", type=Path)
    parser.add_argument("--range", type=int, nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--gain", type=float, default=.86)
    parser.add_argument("--tolerance", type=float, default=.018)
    parser.set_defaults(run=export)
