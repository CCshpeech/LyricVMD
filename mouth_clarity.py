"""Common opening and vowel-dominance measurements on sampled morph weights."""

import math

import numpy as np


OPEN = .05
ACTIVE_COMPONENT = .03


def quantiles(samples):
    return {f"p{q:02}": float(np.percentile(samples, q)) if len(samples) else None
            for q in (0, 10, 25, 50, 75, 90, 100)}


def opening_metrics(weights):
    total = weights.sum(axis=1)
    opened = total > OPEN
    values = total[opened]
    share = np.clip(weights[opened].max(axis=1) / values, 0, 1)
    bins = [0.0, .4, .6, .8, .9, .95, 1.0]
    hist = np.histogram(share, bins=bins)[0]
    mixed = {}
    for threshold in (0.0, ACTIVE_COMPONENT):
        frames = int(np.count_nonzero((weights[opened] > threshold).sum(axis=1) >= 3))
        mixed[str(threshold)] = {"frames":frames, "fraction":frames / len(values) if len(values) else None}
    return {"sampled_frames":len(total), "opening_threshold":OPEN, "open_frames":int(opened.sum()),
            "opening_total":quantiles(values), "dominant_share":quantiles(share),
            "dominant_histogram":{"edges":bins, "counts":hist.tolist()},
            "at_least_three_components_above":mixed}


def dominant_hold(pose, floor):
    total = float(pose.sum())
    if not total:
        return pose
    dominant = int(np.argmax(pose))
    minimum = total * floor
    if pose[dominant] >= minimum:
        return pose
    adjusted = pose * ((total - minimum) / (total - pose[dominant]))
    adjusted[dominant] = minimum
    return adjusted


def match_opening(curve, reference, zone):
    """Fit one monotonic amplitude transform on an unchanged absolute clock."""
    original = curve.sum(axis=1)
    reference_open = reference[zone][reference[zone] > OPEN]
    generated = original[zone][original[zone] > OPEN]
    if min(len(reference_open), len(generated)) < 5:
        raise ValueError("Opening calibration needs at least five open frames in each track")
    mid, high = np.percentile(generated, [50, 90]) - OPEN
    want_mid, want_high = np.percentile(reference_open, [50, 90]) - OPEN
    if high > mid * 1.008 and want_high > want_mid and mid > 0:
        power = float(np.clip(math.log(want_high / want_mid) / math.log(high / mid), .6, 2.5))
    else:
        power = 1.0
    scale = float(want_mid / mid**power)
    active = original > OPEN
    adjusted = np.minimum(.999999, OPEN + scale * (original[active] - OPEN)**power)
    result = curve.copy()
    result[active] *= (adjusted / original[active])[:, None]
    return result, {"method":"monotone_above_.05", "power":power, "scale":scale,
                    "reference_total_median":float(want_mid + OPEN),
                    "reference_total_p90":float(want_high + OPEN)}


def stable_metrics(qa, weights, names, eligible):
    found = set()
    violations = []
    plan_frames = 0
    all_shares = []
    floor = qa["dominant_share_minimum"]
    for row in qa["per_event"]:
        planned = row.get("stable_frames", [])
        plan_frames += len(planned)
        if not planned or row["expected_morph"] is None:
            continue
        if found.intersection(planned):
            raise ValueError("Stable vowel frames have more than one visible owner")
        found.update(planned)
        index = np.asarray(planned)
        sample = weights[index]
        total = sample.sum(axis=1)
        opened = total > 1e-8
        expected = sample[opened, names.index(row["expected_morph"])] / total[opened]
        active = (sample[opened] > 0).sum(axis=1)
        bad = (expected < floor - 1e-7) | (active > 2)
        all_shares.extend(expected.tolist())
        row["stable_qa"] = {"planned_frames":len(planned), "open_frames":int(opened.sum()),
                            "closed_frames":int((~opened).sum()),
                            "closed_low_energy_frames":index[~opened & ~eligible[index]].tolist(),
                            "other_closed_frames":index[~opened & eligible[index]].tolist(),
                            "expected_morph_share":quantiles(expected),
                            "violations":index[opened][bad].tolist()}
        if bad.any():
            violations.append({"id":row["id"], "frames":index[opened][bad].tolist()})
    return {"expected_share_floor":floor, "planned_frames":plan_frames,
            "open_frames_tested":len(all_shares), "closed_frames":plan_frames - len(all_shares),
            "expected_morph_share":quantiles(all_shares), "violations":violations}
