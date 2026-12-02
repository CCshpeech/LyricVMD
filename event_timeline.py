"""Convert phonetic alignment and optional acoustic evidence to editable events."""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re

import numpy as np

from acoustic_evidence import AcousticEvidence
from languages import poses_for, rules as language_rules
from lyrics_lipsync import load_json, vocal_samples, write_json
from mouth import energy_level, note_pitch
from segment_review import review_segments
from spectrum import VowelTemplates
from timing_recovery import repair


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pronunciation(token, language):
    if "viseme_final" in token:
        return token.get("viseme_initial", ""), token["viseme_final"]
    rules = language["pronunciation"]
    value = re.sub(rules["strip_pattern"], "", token["pinyin"].lower())
    for source, target in rules["replace"].items():
        value = value.replace(source, target)
    if value in rules["direct"]:
        return "", rules["direct"][value]
    initial = next((p for p in rules["initials"] if value.startswith(p) and len(value) > len(p)), "")
    final = value[len(initial):]
    for rule in rules["conditionals"]:
        if initial not in rule["initials"]:
            continue
        if "replace_final_prefix" in rule:
            source, target = rule["replace_final_prefix"]
            if final.startswith(source):
                final = target + final[len(source):]
        elif final == rule["final"]:
            final = rule["replace_final"]
    return initial, rules["final_aliases"].get(final, final)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2]))


def vowel_boundary(acoustic, token, start, end, fps):
    phones = token["phones"]
    target_phone = next((phone for phone in reversed(phones) if phone.get("is_vowel")),
                        phones[-1] if phones else None)
    fallback = float(token.get("vowel_start_sec", target_phone["start_sec"] if target_phone else start))
    source = "forced_alignment"
    score = None
    if acoustic and phones and token.get("method", "").startswith("SOFA"):
        target = target_phone["phone"]
        probe = acoustic.probe(max(start, fallback - .055), min(end, fallback + .08), [target])
        if probe is not None:
            times, dense, ctc = probe
            for lo, hi in runs(dense >= max(.24, .55 * dense.max())):
                if hi - lo >= 4 and abs(times[lo] - fallback) <= .055:
                    fallback, score, source = float(times[lo]), float(dense[lo:hi].max()), "phone_posterior"
                    break
            if score is None and ctc.max() >= .50 and abs(times[np.argmax(ctc)] - fallback) <= .05:
                i = int(np.argmax(ctc))
                fallback, score, source = float(times[i]), float(ctc[i]), "ctc_peak"
    delay = float(np.clip(fallback - start, 0, max(0, end - start - 1/fps)))
    return delay, source, score


def closure(acoustic, event, initial, fps, threshold, short_rms):
    start = event["start_sec"]
    vowel = start + event["vowel_delay_sec"]
    vowel_frame = max(round(start * fps), round(vowel * fps))
    chosen = max(0, vowel_frame - 1)
    score = None
    strategy = "forced_onset_fallback"
    dip_ratio = None
    if acoustic and vowel_frame > 0:
        begin = max(0, start - .065, vowel - .105)
        end = max(begin, min(vowel + .012, (vowel_frame - .5) / fps))
        probe = acoustic.probe(begin, end, [event.get("acoustic_initial", initial)])
        if probe is not None:
            times, phone, ctc = probe
            combined = np.maximum(phone, ctc)
            index = int(np.argmax(combined))
            score = float(combined[index])
            if score >= threshold:
                chosen = max(0, min(vowel_frame - 1, round(times[index] * fps)))
                strategy = "phone_posterior" if phone[index] >= ctc[index] else "ctc_peak"
    if strategy == "forced_onset_fallback" and vowel_frame >= 1:
        # Use a sharp local attenuation followed by a voiced recovery when
        # the phoneme itself has weak absolute support. This is an amplitude
        # landmark near the known consonant, not a claimed phone posterior.
        lo = max(0, vowel_frame - max(1, round(.083 * fps)), round(start*fps) - 1)
        hi = min(len(short_rms), vowel_frame + max(2, round(.083 * fps)))
        earlier = short_rms[lo:vowel_frame]
        recovery = short_rms[vowel_frame:hi]
        if len(earlier) and len(recovery) and recovery.max() >= .018:
            i = int(np.argmin(earlier))
            dip_ratio = float(earlier[i] / recovery.max())
            local_change = float(earlier.max() - earlier[i])
            if dip_ratio <= .58 and (local_change >= .009 or dip_ratio <= .33):
                chosen = lo + i
                strategy = "energy_dip"
    return {"id": event["id"] + "/closure", "parent_id": event["id"], "kind": "closure",
            "source": "lyrics", "start_sec": chosen/fps, "end_sec": (chosen+1)/fps,
            "confidence": score if strategy in {"phone_posterior", "ctc_peak"} else event["confidence"],
            "closure_method": strategy, "phone_peak_in_window": score,
            "local_dip_to_recovery_ratio": dip_ratio,
            "line_id": event["line_id"], "text": event["text"], "initial": initial}


def estimated_events(rows, lines, templates, acoustic, level, samples, rate, fps, language):
    # Keep even unresolved lyric windows protected against spectral guessing.
    open_for_estimate = np.ones(len(level), dtype=bool)
    spans = defaultdict(list)
    for word in rows:
        spans[word["line_id"]].append(word)
    for line in lines:
        words = spans[line["id"]]
        if any(w["start_sec"] is None for w in words):
            start, end = line["window_sec"]
        elif words:
            start = min(w["start_sec"] for w in words)
            end = max(w["end_sec"] for w in words)
        else:
            continue
        lo = max(0, round(start * fps) - 2)
        hi = min(len(level), round(end * fps) + 3)
        open_for_estimate[lo:hi] = False
    ticks = np.arange(len(level)) / fps
    labels, scores = templates.acoustic_scores(ticks)
    if not acoustic or len(labels) < 3:
        return []
    desc = language["acoustic"]
    silence = acoustic.series(ticks, desc["silence_phones"])
    eligible = open_for_estimate & (level >= .21) & (silence < .29)
    order = np.argsort(scores, axis=1)
    best = order[:, -1]
    maxima = scores[np.arange(len(ticks)), best]
    margins = maxima - scores[np.arange(len(ticks)), order[:, -2]]
    found = []
    for i, label in enumerate(labels):
        vowel_evidence = acoustic.series(ticks, desc.get("spectral_phones", {}).get(label, [label]))
        acceptable = eligible & (best == i) & (maxima >= .52) & (margins >= .14) & (vowel_evidence >= .24)
        for lo, hi in runs(acceptable):
            if not max(3, round(fps * .09)) <= hi - lo <= round(fps * 2.7):
                continue
            start, end = lo/fps, hi/fps
            if note_pitch(samples, rate, start, end) is None:
                continue
            found.append({"id": f"estimated/{lo}", "kind": "viseme", "source": "estimated",
                          "start_sec": start, "end_sec": end, "hold": label,
                          "confidence": float(np.median(maxima[lo:hi])),
                          "evidence": {"mean_phone_posterior": float(vowel_evidence[lo:hi].mean()),
                                       "spectral_margin": float(np.median(margins[lo:hi]))}})
    return found


def build_events(alignment, language, samples, rate, audio_digest, acoustic=None,
                 estimate=True, closure_threshold=.50, recover=True, extend_tails=False):
    fps, last = alignment["fps"], alignment["last_frame"]
    maximum_time = (last + 1) / fps
    if acoustic and abs(acoustic.duration - len(samples)/rate) > 1/rate + .0001:
        raise ValueError("Duration of cached phone evidence differs from the vocal WAV")
    if not 0 < closure_threshold <= 1 or len(samples) < 16:
        raise ValueError("Invalid phoneme threshold or empty vocal audio")
    timing_review = {"timing_reference":[], "unlocated_lines":[]}
    if recover:
        alignment, timing_review = repair(alignment, samples, rate, extend_tails)
    # Around each animation frame, compute an unnormalized 16 ms RMS.
    positions = np.rint(np.arange(last + 1) * rate / fps).astype(int)
    half = round(.008 * rate)
    bounds_lo = (positions - half).clip(0, len(samples))
    bounds_hi = (positions + half).clip(0, len(samples))
    energy_sum = np.r_[0., np.cumsum(samples ** 2, dtype=np.float64)]
    short_rms = np.sqrt((energy_sum[bounds_hi] - energy_sum[bounds_lo]) /
                        np.maximum(1, bounds_hi - bounds_lo))
    events = []
    unaligned = []
    primary = alignment.get("language", language["language"])
    for row in alignment["tokens"]:
        code = row.get("language", primary)
        pack = language if code == language["language"] else language_rules(code)
        initial, final = pronunciation(row, pack)
        rule = pack["finals"].get(final)
        ref = {key: row[key] for key in ("line_id", "token_index", "text", "pinyin")}
        start, end = row["start_sec"], row["end_sec"]
        if row["low_confidence"] or start is None or end <= start or start >= maximum_time or rule is None:
            unaligned.append(dict(ref, initial=initial, final=final, start_sec=start, end_sec=end,
                                  issues=[*row.get("issues", []), *([] if rule else ["unknown_pronunciation"])]))
            continue
        end = min(end, maximum_time)
        delay, origin, score = vowel_boundary(acoustic, row, start, end, fps)
        duration = end - start - delay
        nasal = rule.get("nasal", False) or row.get("terminal_nasal", False)
        slide = min(.085, .25 * duration) if rule.get("exit") or nasal else 0.0
        onset_pose = pack.get("initial_shapes", {}).get(initial)
        settlement = row.get("settle_previous")
        hold = row["previous_hold"] if settlement else rule["hold"]
        event = dict(ref, id=f"{row['line_id']}/{row['token_index']:03}", kind="viseme", source="lyrics",
                     start_sec=start, end_sec=end, language=code, initial=initial, final=final, hold=hold,
                     entry=rule.get("entry"), onset_pose=onset_pose if onset_pose != "closed" else None,
                     exit=rule.get("exit", []), nasal=nasal, nasal_hold=row.get("nasal_hold", False),
                     terminal_close=row.get("terminal_close", False),
                     gain=row.get("gain", 1.)*rule.get("gain", 1.)*(settlement or 1.),
                     vowel_delay_sec=delay, tail_duration_sec=slide,
                     tail_method="rule" if slide else None,
                     closure_expected=initial in pack["acoustic"]["closure_phones"], singer=row.get("singer"),
                     acoustic_initial=initial.lower() if initial.lower() in pack["acoustic"]["closure_phones"] else initial,
                     confidence=row["confidence"], method=row.get("method", "SOFA"),
                     alignment_issues=row.get("issues", []),
                     timing=row.get("timing", "aligned"),
                     vowel_onset_evidence={"method": origin, "posterior": score})
        if "estimated_extension_sec" in row:
            event["estimated_extension_sec"] = row["estimated_extension_sec"]
        events.append(event)
    families = language["acoustic"]["spectral_families"]
    templates = VowelTemplates(samples, rate, events, families)
    line_templates = {line["id"]: templates.prototypes(line["id"]) for line in alignment["lines"]}
    mismatches = []
    phone_mismatches = []
    closures = []
    for event in events:
        ref = line_templates[event["line_id"]]
        suspicious = templates.check(event, ref)
        if suspicious:
            event["spectral_review"] = suspicious
            mismatches.append({key: event[key] for key in ("id", "line_id", "text", "pinyin", "start_sec",
                                                          "end_sec")} | suspicious)
        if acoustic and event["language"] == primary:
            onset = event["start_sec"] + event["vowel_delay_sec"]
            extension = event["end_sec"] - onset
            margin = acoustic.vowel_disagreement(onset + .26*extension, onset + .63*extension,
                                                  families.get(event["hold"]),
                                                  language["acoustic"].get("phone_families", {}))
            if margin:
                event["phone_review"] = margin
                phone_mismatches.append({key: event[key] for key in ("id", "line_id", "text", "pinyin",
                                                                    "start_sec", "end_sec")} | margin)
        slide = templates.tail(event, ref)
        if slide:
            event.update(tail_duration_sec=slide, tail_method="spectral_transition")
        if event["closure_expected"]:
            evidence = acoustic if event["language"] == primary else None
            closures.append(closure(evidence, event, event["initial"], fps, closure_threshold, short_rms))
        if event["terminal_close"]:
            stop = min(last + 1, round(event["end_sec"]*fps))
            start = round(event["start_sec"]*fps)
            if stop-start > 1:
                closures.append(dict(event, id=event["id"]+"/coda", kind="closure",
                                     start_sec=(stop-1)/fps, end_sec=stop/fps,
                                     closure_method="terminal_labial"))
    level, _ = energy_level(samples, rate, fps, last + 1)
    estimated = estimated_events(alignment["tokens"], alignment["lines"], templates, acoustic,
                                 level, samples, rate, fps, language) if estimate else []
    review = review_segments(alignment, samples, rate, events)
    breaths = review["breath_candidates"]
    priority = {
        "unlocated_lines":timing_review["unlocated_lines"],
        "overlapping_voice_lines":[line for line in review["harmony_lines"]
                                   if line["lyric_annotation"] in {"harmony","different_lyrics"}
                                   or line["audio_corroborated"]],
        "spoken_lines":[line["id"] for line in alignment["lines"]
                        if line.get("vocal_texture") == "spoken" or "念白" in (line.get("singer") or "")],
        "acoustic_conflict_line_ids":[],
    }
    mismatched_per_line = Counter(m["line_id"] for m in mismatches)
    words_per_line = Counter(e["line_id"] for e in events)
    strong_spectral = [line for line, count in mismatched_per_line.items()
                       if count >= 2 and count / words_per_line[line] >= .35]
    phone_per_line = Counter(m["line_id"] for m in phone_mismatches)
    priority["acoustic_conflict_line_ids"] = sorted(set(strong_spectral) | {
        lid for lid, count in phone_per_line.items() if count >= 2 and count / words_per_line[lid] >= .35})
    poses = {**poses_for([primary, *(event["language"] for event in events)]), **language.get("poses", {})}
    return {
        "schema_version": 1, "language": primary, "poses": poses, "fps": fps, "last_frame": last,
        "audio_sha256": audio_digest, "audio_offset_frames": 0,
        "events": sorted([*events, *closures, *estimated, *breaths], key=lambda e: (e["start_sec"], e["id"])),
        "qa": {"aligner": alignment["aligner"], "unresolved": unaligned,
               "low_confidence_lines": [line for line in alignment["lines"] if line["low_confidence_tokens"]],
               "template_counts": {family: len(available) for family, available in templates.examples.items()},
               "spectral_mismatches": mismatches,
               "spectrally_suspicious_lines": strong_spectral,
               "phone_mismatches": phone_mismatches,
               "posterior_suspicious_lines": sorted({entry["line_id"] for entry in phone_mismatches}),
               "review_segments": review,
               "timing_reference":timing_review["timing_reference"],
               "word_time_prior_review":[{"line_id":line["id"],"token_indices":line["prior_review_indices"]}
                                          for line in alignment["lines"] if line.get("prior_review_indices")],
               "manual_review_priority":priority,
               "phone_evidence": acoustic.description if acoustic else None,
               "closure_threshold": closure_threshold}
    }


def make_events(args):
    samples, rate = vocal_samples(args.audio, 16000)
    alignment = load_json(args.alignment)
    language = load_json(args.language_rules) if args.language_rules else language_rules(alignment.get("language", "cmn"))
    evidence = AcousticEvidence(args.evidence) if args.evidence else None
    audio_digest = digest(args.audio)
    if evidence and evidence.audio_sha256 and evidence.audio_sha256 != audio_digest:
        raise ValueError("Cached phone evidence was generated for a different vocal WAV")
    result = build_events(alignment, language, samples, rate, audio_digest,
                          evidence, not args.no_estimates, args.closure_threshold,
                          recover=not args.strict_alignment, extend_tails=args.extend_voiced_tails)
    if args.keep_manual:
        previous = load_json(args.keep_manual)
        for key in ("audio_sha256", "fps", "last_frame"):
            if previous[key] != result[key]:
                raise ValueError(f"Manual timeline disagrees on {key}")
        saved = {row["id"]: row for row in previous["events"] if row["source"] == "manual"}
        result["events"] = sorted(
            [row for row in result["events"] if row["id"] not in saved] + list(saved.values()),
            key=lambda e: (e["start_sec"], e["id"])
        )
    write_json(args.output, result)


def configure_events(subs):
    parser = subs.add_parser("events", help="Build an editable lyric and closure timeline")
    for name in ("alignment", "audio", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--keep-manual", type=Path)
    parser.add_argument("--language-rules", type=Path)
    parser.add_argument("--closure-threshold", type=float, default=.50)
    parser.add_argument("--no-estimates", action="store_true")
    parser.add_argument("--strict-alignment", action="store_true", help="Do not repair approximate lyric boundaries")
    parser.add_argument("--extend-voiced-tails", action="store_true",
                        help="Recover short fading tails with the preceding lyric and stable pitch")
    parser.set_defaults(run=make_events)
