"""Place lyric-labelled units in located line gaps without moving reliable anchors."""

from collections import defaultdict
import math

import numpy as np

from mouth import energy_level, note_pitch


def intervals(alignment):
    grouped = defaultdict(list)
    for token in alignment["tokens"]:
        grouped[token["line_id"]].append(token)
    return grouped


def trustworthy(row):
    return (not row.get("low_confidence", False) and row.get("start_sec") is not None
            and row.get("end_sec") is not None and row["end_sec"] > row["start_sec"])


def split_gap(lo, hi, rows, level, fps):
    """Match ordered boundaries to moderate energy rises near duration priors."""
    if len(rows) == 1:
        return [(lo, hi)]
    count = len(rows)
    origin, finish = round(lo*fps), round(hi*fps)
    # For a truly undersampled run keep every unit in the event document.
    if finish - origin < count:
        cuts = np.linspace(lo, hi, count+1)
        return list(zip(cuts, cuts[1:]))
    duration = np.array([
        float(np.clip((r["end_sec"] - r["start_sec"])*fps, 2, 14))
        if r["start_sec"] is not None and r["end_sec"] is not None else 5
        for r in rows
    ])
    expect = origin + (finish-origin) * duration.cumsum()/duration.sum()
    padded = np.r_[0., level, 0.]
    novelty = np.maximum(0, np.diff(padded)) - .16*np.r_[level, 0.]
    cuts = [lo]
    last = origin
    for i, target in enumerate(expect[:-1]):
        remaining = count - i - 1
        choices = np.arange(last+1, finish-remaining+1)
        uncertainty = max(1.3, (finish-origin)/count * .45)
        distance = ((choices-target) / uncertainty)**2
        sound = novelty[choices.clip(0,len(novelty)-1)]
        last = int(choices[np.argmin(distance - 1.45*sound)])
        cuts.append(last/fps)
    cuts.append(hi)
    return list(zip(cuts,cuts[1:]))


def edge_limit(anchor, hint, limit, count, fps, before):
    budget = min(1.8, max(.17, count * .45))
    if before:
        return max(limit, anchor-budget, hint if hint is not None and anchor-hint < budget else limit)
    return min(limit, anchor+budget, hint if hint is not None and hint-anchor < budget else limit)


def conflicting_anchor_end(left, right, between, fps):
    """Use ordered secondary spans only when both anchor attacks agree."""
    guide = [row.get("mms") for row in (left, *between, right)]
    if not all(guide) or any(a["end"] > b["start"]+.005 for a,b in zip(guide,guide[1:])):
        return None
    if any(abs(row["start_sec"]-span["start"]) > .10 or span["mean_score"] < .18
           for row,span in ((left,guide[0]), (right,guide[-1]))):
        return None
    end = guide[0]["end"]
    return end if left["start_sec"]+2/fps <= end < right["start_sec"]-len(between)/fps else None


def fading_tail(left, right, level, samples, rate, fps):
    first, past = round(left["end_sec"]*fps), round(right["start_sec"]*fps)
    if (past-first < 3 or past-first > round(.35*fps) or first < 4 or past >= len(level)
            or left.get("timing") == "source_prior"):
        return None
    reference = note_pitch(samples,rate,(first-3)/fps,(first+1)/fps)
    if not reference or level[first] < .19:
        return None
    # Stop at the first loss of pitch continuity or new attack. Keep one
    # separate frame before the following syllable for a possible breath.
    tail = first
    for frame in range(first,past-1):
        if level[frame] < .10 or level[frame]-level[frame-1] > .06:
            break
        measured = note_pitch(samples,rate,(frame-2)/fps,(frame+2)/fps)
        if not measured or abs(math.log2(measured/reference)) > .16:
            break
        tail = frame+1
    return (first,tail) if tail-first >= 2 else None


def repair(alignment, samples, rate, extend_tails=False):
    fps, count = alignment["fps"], alignment["last_frame"] + 1
    duration = min(count/fps, len(samples)/rate)
    level, _ = energy_level(samples, rate, fps, count)
    groups = intervals(alignment)
    new = []
    notes = []
    hard = []
    for line in alignment["lines"]:
        sequence = [dict(r) for r in groups[line["id"]]]
        anchors = [i for i, row in enumerate(sequence) if trustworthy(row)]
        if not anchors:
            hard.append({"id":line["id"], "reason":"line_unlocated", "window_sec":line.get("window_sec")})
            new.extend(sequence)
            continue
        line_window = line.get("window_sec") or [sequence[anchors[0]]["start_sec"],
                                                 sequence[anchors[-1]]["end_sec"]]
        for a, b in zip([-1,*anchors], [*anchors,len(sequence)], strict=True):
            if b-a <= 1:
                continue
            group = sequence[a+1:b]
            lo = sequence[a]["end_sec"] if a >= 0 else None
            hi = sequence[b]["start_sec"] if b < len(sequence) else None
            if lo is None:
                hint = group[0].get("start_sec")
                candidates = [t for t in (hint,line.get("start_sec")) if t is not None and t < hi]
                lo = edge_limit(hi, min(candidates) if candidates else None,
                                max(0.,line_window[0]), len(group), fps, before=True)
            if hi is None:
                hint = group[-1].get("end_sec")
                candidates = [t for t in (hint,line.get("end_sec")) if t is not None and t > lo]
                hi = edge_limit(lo, max(candidates) if candidates else None,
                                min(duration,line_window[1]),len(group),fps,before=False)
            if hi <= lo and a >= 0 and b < len(sequence):
                revised = conflicting_anchor_end(sequence[a],sequence[b],group,fps)
                if revised is not None:
                    left = sequence[a]
                    left.update(aligned_end_sec=lo,end_sec=revised,timing="estimated",
                                end_frame=max(0,min(count-1,math.ceil(revised*fps)-1)))
                    notes.append({"line_id":line["id"],"token_indices":[left["token_index"]],
                                  "kind":"crosscheck_overlapping_anchor",
                                  "original_end_sec":lo,"estimated_end_sec":revised})
                    lo = revised
            if hi <= lo:
                notes.append({"line_id":line["id"], "token_indices":[r["token_index"] for r in group],
                              "kind":"no_nonoverlapping_space", "neighbor_bounds_sec":[lo,hi]})
                continue
            for row, (start,end) in zip(group,split_gap(lo,hi,group,level,fps),strict=True):
                row.update(timing="estimated", low_confidence=False, start_sec=start, end_sec=end,
                           method="lyric_gap_energy", confidence=min(float(row.get("confidence") or .12),.49),
                           phones=[{"phone":"energy_timed_vowel", "start_sec":start, "end_sec":end}])
                row["start_frame"] = max(0,min(count-1,round(start*fps)))
                row["end_frame"] = max(0,min(count-1,math.ceil(end*fps)-1))
                notes.append({"line_id":line["id"],"token_indices":[row["token_index"]],
                              "kind":"lyric_gap_boundary", "frames":[row["start_frame"],row["end_frame"]]})
        for left,right in zip(sequence,sequence[1:]):
            if not trustworthy(left) or not trustworthy(right):
                continue
            lo, hi = left["end_sec"], right["start_sec"]
            # Continue a known vowel in a close voiced bridge. Preserve the
            # measured start/phone boundaries and do not bridge line breaks.
            if not .070 <= hi-lo <= .35:
                continue
            f0, f1 = round(lo*fps), round(hi*fps)
            voiced = level[f0:f1]
            if (not len(voiced) or np.mean(voiced > .10) < .64
                    or note_pitch(samples,rate,lo,hi) is None):
                continue
            left["aligned_end_sec"] = lo
            left["end_sec"] = hi
            left["end_frame"] = max(0,min(count-1,math.ceil(hi*fps)-1))
            left.setdefault("timing", "aligned")
            left["estimated_extension_sec"] = [lo, hi]
            notes.append({"line_id":line["id"],"token_indices":[left["token_index"]],
                          "kind":"voiced_vowel_extension", "frames":[f0,f1-1]})
        new.extend(sequence)
    if extend_tails:
        for left,right in zip(new,new[1:]):
            if not trustworthy(left) or not trustworthy(right):
                continue
            tail = fading_tail(left,right,level,samples,rate,fps)
            if tail:
                first,past = tail
                previous, end = left["end_sec"], past/fps
                left.update(aligned_end_sec=previous,end_sec=end,end_frame=past-1,
                            estimated_extension_sec=[previous,end])
                notes.append({"line_id":left["line_id"],"token_indices":[left["token_index"]],
                              "kind":"fading_voiced_tail","frames":[first,past-1],
                              "continues_across_line_label":left["line_id"] != right["line_id"]})
    return dict(alignment,tokens=new), {"timing_reference":notes,"unlocated_lines":hard}
