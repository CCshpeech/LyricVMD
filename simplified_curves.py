"""Drive opening from vocal energy and blend in an optional lyric vowel."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from languages import rules
from mouth import sparse_keys
from mouth_clarity import OPEN
from timeline_curves import SOURCE, active_events, coverage, frames_of, legacy_energy, motion_range, smoothstep


def vocal_envelope(samples, rate, fps, count, attack_ms, release_ms):
    if not len(samples) or min(attack_ms,release_ms) <= 0:
        raise ValueError("Expected audio and positive envelope attack/release")
    hop = max(1, round(rate*.010))
    padded = np.pad(samples, (0, (-len(samples)) % hop))
    rms = gaussian_filter1d(np.sqrt(np.mean(padded.reshape(-1, hop)**2, axis=1)), 1.)
    db = 20*np.log10(np.maximum(rms, 1e-7))
    quiet, peak = np.percentile(db, [12, 92])
    # Bound the relative gate width when a recording contains digital silence.
    floor = max(quiet+.23*(peak-quiet), peak-30.)
    gate = smoothstep((db-floor)/14.)
    target = (rms/max(10**(peak/20), 1e-7))**.60 * gate
    # 35/55 ms are settling times (95% of an amplitude step).
    attack, release = (np.exp(-3*hop/rate/(ms/1000)) for ms in (attack_ms, release_ms))
    response = np.zeros(len(target))
    for i in range(1, len(target)):
        previous = response[i-1]
        coefficient = attack if target[i] > previous else release
        response[i] = coefficient*previous + (1-coefficient)*target[i]
    # Close below the estimated floor. The margin keeps the release continuous.
    response *= smoothstep((db-floor)/4.)
    timeline = np.arange(count)/fps
    stamps = (np.arange(len(rms))+.5)*hop/rate
    result = np.interp(timeline, stamps, response, left=0., right=0.)
    reference = np.interp(timeline, stamps, target, left=0., right=0.)
    return result, reference, {"floor_db":float(floor), "vocal_p92_db":float(peak),
                               "attack_ms":attack_ms, "release_ms":release_ms}


def calibrate(level, zone, median, high, ceiling, knee):
    """Map the two open quantiles and roll the upper tail off smoothly."""
    if not 0 < knee or not OPEN < median < high < ceiling <= 1:
        raise ValueError("Invalid simplified opening calibration")
    values = level[zone][level[zone] > knee]
    if not len(values):
        values = level[zone][level[zone] > 0]
    if not len(values):
        return np.zeros_like(level)
    m, h = np.percentile(values,[50,90])
    m, h = max(m-knee, 1e-6), max(h-knee, 1e-6)
    power = float(np.clip(np.log((high-OPEN)/(median-OPEN))/np.log(h/m), .35, 4.)) if h>m*1.005 else 1.
    value = OPEN + (median-OPEN)*(np.maximum(0.,level-knee)/m)**power
    raised = np.maximum(0.,value-high)
    softened = high+(ceiling-high)*np.tanh(raised/(ceiling-high))
    return np.where(level<=knee, OPEN*level/knee, np.where(value>high,softened,value))


def shift(values, lead):
    moved = np.zeros_like(values)
    if abs(lead)<len(values):
        size = len(values)
        moved[max(0,-lead):size-max(0,lead)] = values[max(0,lead):size+min(0,lead)]
    return moved


def confidence_for(event, pack):
    confidence = event["confidence"]
    if event["source"] == "manual":
        return confidence
    if (event["source"] != "lyrics" or event.get("timing") == "estimated"
            or event.get("alignment_issues")):
        return 0.
    lo, hi = pack["simplified"]["confidence_ramp"]
    return float(smoothstep((confidence-lo)/(hi-lo)))


def shade(document, names, slots, fps, count, slider, blend_ms, diphthongs):
    if not 0 <= slider <= 1 or blend_ms <= 0:
        raise ValueError("Color strength must be 0–1 with a positive blend duration")
    time = np.arange(count)/fps
    blend = blend_ms/1000
    colors = np.zeros((count,len(names)))
    divisor = np.zeros(count)
    ownership = np.zeros(count,dtype=int)
    support = {source:np.zeros(count,dtype=bool) for source in SOURCE}
    audit = []
    by_id = {}
    enabled = active_events(document)
    for event in enabled:
        if event["kind"] != "viseme":
            continue
        start, end = event["start_sec"], event["end_sec"]
        lo, hi = frames_of(event,fps,count)
        support[event["source"]][lo:hi] = True
        pack = rules(event.get("language",document["language"]))
        categories = pack["simplified"]["finals"]
        final = event.get("final")
        # Hand-edited timelines may explicitly select a simplified category.
        family = event.get("color_family",categories.get(final,"a"))
        if event.get("nasal_hold") and "color_family" not in event:
            family = "a"
        if (event["source"] == "manual" and final is None and "color_family" not in event
                and event.get("hold") in slots):
            family = event["hold"]
        if family not in slots:
            raise ValueError(f"Unknown simplified vowel category {family!r} in {event['id']}")
        trust = confidence_for(event,pack)
        by_id[event["id"]] = trust
        audit.append({"id":event["id"],"kind":event["kind"],"text":event.get("text"),
                      "line_id":event.get("line_id"),"final":final,"color_family":family,
                      "color_confidence_weight":trust,"confidence":event["confidence"],
                      "timing":event.get("timing"),"source":event["source"],"frames":[lo,hi-1]})
        # A neutral event still participates in overlap normalization.
        sub = slice(max(0,int(np.ceil((start-blend/2)*fps))),
                    min(count,int(np.ceil((end+blend/2)*fps))))
        tick = time[sub]
        window = smoothstep((tick-start)/blend+.5)*smoothstep((end-tick)/blend+.5)
        priority = SOURCE[event["source"]]
        higher = (priority>ownership[sub]) & (window>0)
        colors[sub][higher] = 0.
        divisor[sub][higher] = 0.
        ownership[sub][higher] = priority
        use = window*(ownership[sub]==priority)
        divisor[sub] += use
        portion = slider*trust*use
        ending = pack["simplified"].get("glides",{}).get(final) if diphthongs else None
        if ending is not None:
            length = min(.080,(end-start)*.24)
            slide = smoothstep((tick-(end-length))/length)
            colors[sub,slots[ending]] += portion*slide
            portion = portion*(1-slide)
        colors[sub,slots[family]] += portion
    colors /= np.maximum(divisor,1.)[:,None]
    colors[:,slots["a"]] = 0.
    # Pass through neutral at a color-to-color crossing instead of jumping
    # from one non-neutral shape to the next when reducing to two channels.
    strongest = np.argmax(colors,axis=1)
    second = np.partition(colors,-2,axis=1)[:,-2]
    magnitude = colors[np.arange(count),strongest]-second
    colors.fill(0.)
    colors[np.arange(count),strongest] = magnitude
    return colors, support, audit, by_id, enabled


def soft_lip_closures(opening, events, confidence, fps, fps_count, config):
    # Measure the valley on the envelope before applying any lyric cue.
    shaped = opening.copy()
    applied = []
    for event in events:
        if event["kind"] != "closure":
            continue
        manual = event["source"] == "manual"
        parent = event.get("parent_id")
        if not manual and (not parent or confidence.get(parent,0.) == 0):
            continue
        lo, hi = frames_of(event,fps,fps_count)
        if hi <= lo:
            continue
        if manual:
            frame = lo
            depth = float(event.get("depth",config["closure_soft_depth"]))
            if not 0 <= depth <= 1:
                raise ValueError(f"Invalid manual closure depth in {event['id']}")
            shaped[lo:hi] = np.minimum(shaped[lo:hi],opening[lo:hi]*(1-depth))
            mode = "manual"
        else:
            # A short energy dip may be strengthened by at most one sample.
            first, past = max(0,lo-1), min(fps_count,lo+2)
            frame = first+int(np.argmin(opening[first:past]))
            flank = opening[max(0,lo-3):min(fps_count,lo+4)].max()
            valley = opening[frame]<=.78*flank and frame<lo+1
            if not valley:
                frame = lo
            depth = config["closure_valley_depth"] if valley else config["closure_soft_depth"]
            shaped[frame] = min(shaped[frame],opening[frame]*(1-depth))
            mode = "acoustic_valley" if valley else "brief_soft"
        applied.append({"id":event["id"],"frame":frame,"depth":depth,"mode":mode,
                        "opening_before":float(opening[frame]),"opening_after":float(shaped[frame])})
    return shaped, applied


def stabilize_opening(opening, deadband, open_floor=OPEN):
    """Hold-plateau deadband while open: removes ripples within `deadband` without onset lag."""
    if not np.isfinite(deadband) or not 0 <= deadband <= 0.5:
        raise ValueError("opening_deadband must lie between 0 and 0.5")
    if deadband <= 0:
        return opening.copy()
    result = opening.copy()
    open_mask = opening > open_floor
    n = len(opening)
    i = 0
    while i < n:
        if not open_mask[i]:
            i += 1
            continue
        j = i
        while j < n and open_mask[j]:
            j += 1
        seg = opening[i:j]
        m = len(seg)
        p = 0
        while p + 1 < m and seg[p + 1] > seg[p] and (seg[min(m - 1, p + 2)] - seg[p]) > 0.5 * deadband:
            p += 1
        runs = []
        if p > 0:
            runs.append((0, p, None))
        while p < m:
            lo = hi = float(seg[p])
            q = p + 1
            while q < m:
                nlo = min(lo, float(seg[q]))
                nhi = max(hi, float(seg[q]))
                if nhi - nlo <= deadband:
                    lo, hi = nlo, nhi
                    q += 1
                else:
                    break
            runs.append((p, q, float(np.median(seg[p:q]))))
            p = q
        out = seg.copy()
        for a, b, val in runs:
            if val is not None:
                out[a:b] = val
        blended = out.copy()
        for r in range(len(runs) - 1):
            a1, b1, v1 = runs[r]
            a2, b2, v2 = runs[r + 1]
            if v1 is None or v2 is None:
                continue
            if abs(v2 - v1) > 0.08:
                if (b1 - a1) >= 3 and (b2 - a2) >= 3:
                    blended[b1 - 1] = v1 + (v2 - v1) / 3.0
                    blended[a2] = v1 + 2.0 * (v2 - v1) / 3.0
                elif (b1 - a1) >= 2 and (b2 - a2) >= 2:
                    blended[b1 - 1] = 0.5 * (v1 + v2)
        result[i:j] = np.maximum(blended, open_floor + 1e-4)
        i = j
    return result


def evaluate_simplified(document, model, samples, rate, first, last, strength, lead,
                        color_strength, diphthongs, reference, fit_range,
                        opening_deadband=None):
    fps, count = document["fps"],document["last_frame"]+1
    zone = motion_range(first,last,count)
    names = [c["morph"] for c in model["channels"].values()]
    slots = {label:i for i,label in enumerate(model["channels"])}
    if not {"a","i","u","e","o"} <= slots.keys() or len(set(names)) != len(names):
        raise ValueError("Simplified preset needs five distinct vowel channels")
    if not np.isfinite(strength) or not 0 < strength:
        raise ValueError("Invalid amplitude")
    config = model["simplified"]
    deadband = float(config.get("opening_deadband", 0.0) if opening_deadband is None else opening_deadband)
    envelope, energy, gate = vocal_envelope(samples,rate,fps,count,model["attack_ms"],model["release_ms"])
    fit = motion_range(*(fit_range or [first,last]),count)
    p50,p90 = config["opening_p50"],config["opening_p90"]
    if reference is not None:
        old = reference[fit]
        old = old[old>OPEN]
        if len(old) >= 5:
            candidate = np.minimum([p50,p90],np.percentile(old,[50,90]))
            if OPEN < candidate[0] < candidate[1]:
                p50,p90 = candidate
    ceiling = config["opening_ceiling"]
    opening = calibrate(envelope,fit,p50,p90,ceiling,config["opening_knee"])
    opening = np.minimum(ceiling,opening*strength/model["amplitude"])
    opening = np.minimum(ceiling,stabilize_opening(opening,deadband,OPEN))
    colors, support, events, confidence, all_events = shade(
        document,names,slots,fps,count,color_strength,config["color_blend_ms"],diphthongs)
    opening, closures = soft_lip_closures(opening,all_events,confidence,fps,count,config)
    opening, colors = shift(opening,lead), shift(colors,lead)
    eligible = shift(envelope,lead)
    opening[:first] = opening[last+1:] = 0.
    changes = np.flatnonzero((opening[1:]>0)!=(opening[:-1]>0))+1
    env_tol = config["envelope_key_tolerance"]
    if deadband > 0:
        env_tol = max(env_tol, float(config.get("stabilized_key_tolerance", 0.015)))
    knots = sparse_keys(opening[:,None],{first,last,*changes,*(changes-1)},env_tol)
    opening = np.interp(np.arange(count),knots,opening[knots])
    scales = np.array([row["scale"] for row in model["channels"].values()],dtype=float)
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError("Invalid simplified channel scales")
    weights = np.minimum(1.,colors*scales)*opening[:,None]
    caps = {row["morph"]:row.get("simplified_max",1.) for row in model["channels"].values()}
    cap_values = np.array(list(caps.values()))
    if (not np.isfinite(cap_values).all() or np.any(cap_values < 0) or np.any(cap_values > 1)
            or cap_values[slots["a"]] < ceiling):
        raise ValueError("Invalid simplified channel caps")
    weights = np.minimum(weights,cap_values)
    weights[:,slots["a"]] = np.maximum(0.,opening-weights.sum(axis=1))
    report = {"preset":"simplified","frame_range_inclusive":[first,last],"lead_frames":lead,
              "amplitude":strength,"color_strength":color_strength,"diphthongs":diphthongs,
              "opening_deadband":deadband,
              "opening_targets":{"p50":float(p50),"p90":float(p90),"ceiling":ceiling},
              "morph_caps":caps,"common_opening_keys":list(map(int,knots)),
              "max_shapes":2,"per_event":[],"simplified_rule_audit":[r for r in events
                             if r["frames"][0]<=last and r["frames"][1]>=first],
              "soft_lip_closures":[r for r in closures if first<=r["frame"]-lead<=last],
              "colored_open_frames":int(np.count_nonzero((opening[zone]>OPEN) &
                                                       (colors[zone].sum(axis=1)>0.))),
              "energy_gate":{"normalized":0.,"rms_cutoff":10**(gate["floor_db"]/20),**gate},
              "coverage":{"adaptive":coverage(eligible>0.,support,opening,zone)}}
    return names, weights, eligible, legacy_energy(samples,rate,fps,count), report, energy
