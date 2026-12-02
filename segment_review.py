"""Find fast alignment runs and audio evidence for harmony and breath review."""

from collections import defaultdict
import math

import numpy as np
from scipy.ndimage import maximum_filter1d


def frame_runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def span(lo, hi, fps, count):
    first = max(0, min(count - 1, math.floor(lo*fps)))
    last = max(first, min(count - 1, math.ceil(hi*fps) - 1))
    return [first, last]


def local_spectrum(samples, rate, fps, count):
    width = round(rate * .072)
    pad = np.pad(samples, (width//2, width))
    sample = np.rint(np.arange(count) * rate/fps).astype(np.int64)
    sample = np.clip(sample, 0, len(pad) - width)
    nfft = 2 ** math.ceil(math.log2(3 * width))
    windows = np.lib.stride_tricks.sliding_window_view(pad, width)
    taper = np.hanning(width)
    magnitude = np.empty((count, nfft//2+1), dtype=np.float32)
    rms = np.empty(count)
    for start in range(0, count, 512):
        batch = slice(start, start+512)
        signals = windows[sample[batch]]
        rms[batch] = np.sqrt((signals**2).mean(axis=1))
        magnitude[batch] = np.abs(np.fft.rfft(signals*taper, n=nfft, axis=1))
    return np.fft.rfftfreq(nfft, 1/rate), magnitude, rms


def dual_pitch_frames(frequencies, magnitude):
    """Flag two distinct harmonic series. Instrument leakage can also qualify."""
    grid = 145 * 2 ** (np.arange(0, 69) / 24)
    partials = np.arange(1, 7)
    bins = np.rint(grid[:, None] * partials / frequencies[1]).astype(int)
    weights = partials ** -.62
    wide = maximum_filter1d(magnitude, size=5, axis=1)
    peaks = magnitude.max(axis=1)
    relative = wide[:, bins] / np.maximum(peaks[:, None, None], 1e-8)
    salience = relative @ weights
    salience *= np.minimum(1, 4.0 * relative[:, :, 0])
    first = np.argmax(salience, axis=1)
    primary_f0 = grid[first]
    harmonic = frequencies[None, :] / primary_f0[:, None]
    spare = np.abs(harmonic - np.rint(harmonic)) * primary_f0[:, None]
    clean = np.where(spare > np.maximum(16, frequencies[None, :] * .013), magnitude, 0)
    wide = maximum_filter1d(clean, size=5, axis=1)
    residual = wide[:, bins] / np.maximum(peaks[:, None, None], 1e-8)
    second_scores = residual @ weights
    ratio = np.maximum(grid[None, :] / primary_f0[:, None], primary_f0[:, None] / grid[None, :])
    independent = (ratio >= 1.14) & ((ratio < 1.88) | (np.abs(ratio - np.rint(ratio)) > .075))
    independent &= ((residual[:, :, 0] > .095) & ((residual > .13).sum(axis=2) >= 3))
    second_scores[~independent] = 0
    second = np.argmax(second_scores, axis=1)
    chosen = np.arange(len(first))
    plausible = (salience[chosen, first] >= 1.15) & (second_scores[chosen, second] >= .60)
    plausible &= second_scores[chosen, second] >= .31 * salience[chosen, first]
    return plausible, primary_f0, grid[second]


def fast_lines(alignment, by_line, fps, count):
    findings = []
    for line in alignment["lines"]:
        rows = by_line[line["id"]]
        if not rows:
            continue
        durations = np.array([(r["end_sec"] - r["start_sec"])*fps
                              if r["start_sec"] is not None else np.nan for r in rows])
        means = [float(v) for v in durations if np.isfinite(v)]
        average = float(np.mean(means)) if means else None
        rapid = []
        for lo, hi in frame_runs(durations < 4):
            if hi - lo >= 3:
                run = rows[lo:hi]
                rapid.append({"token_indices":[r["token_index"] for r in run],
                              "frame_range":span(run[0]["start_sec"], run[-1]["end_sec"], fps, count),
                              "durations_frames":durations[lo:hi].tolist(),
                              "low_confidence_tokens":sum(r["low_confidence"] for r in run)})
        if not rapid and not (len(means) >= 3 and average < 4):
            continue
        timed = [r for r in rows if r["start_sec"] is not None]
        findings.append({"line_id":line["id"], "singer":line.get("singer"),
                         "frame_range":span(timed[0]["start_sec"], timed[-1]["end_sec"], fps, count),
                         "mean_syllable_frames":average, "rapid_runs":rapid,
                         "timed_syllables":len(means),
                         "low_confidence_tokens":sum(r["low_confidence"] for r in rows)})
    return findings


def harmony_lines(alignment, spectra, frequencies, rms, fps, count):
    findings = []
    for line in alignment["lines"]:
        singer = line.get("singer", "") or ""
        if line.get("start_sec") is None or line.get("end_sec") is None:
            continue
        annotated = line.get("vocal_texture")
        if not annotated and ("和声" in singer or "合唱" in singer or "叠唱" in singer):
            annotated = "harmony" if "和声" in singer or "叠唱" in singer else "duet"
        if annotated not in {"harmony", "duet", "different_lyrics"}:
            continue
        first, last = span(line["start_sec"], line["end_sec"], fps, count)
        window = slice(first, last+1)
        matching, primary, secondary = dual_pitch_frames(frequencies, spectra[window])
        matching &= rms[window] > max(.018, float(np.percentile(rms[window], 75)) * .23)
        runs = []
        for lo, hi in frame_runs(matching):
            if hi - lo >= max(3, round(.16*fps)):
                runs.append({"frame_range":[first+int(lo), first+int(hi)-1],
                             "median_pitch_hz":[round(float(np.median(primary[lo:hi])), 1),
                                                round(float(np.median(secondary[lo:hi])), 1)]})
        findings.append({"line_id":line["id"], "singer":singer, "frame_range":[first,last],
                         "lyric_annotation":annotated, "dual_pitch_runs":runs,
                         "audio_corroborated":bool(runs),
                         "different_words": "source_annotated" if annotated == "different_lyrics"
                         else "unverified"})
    return findings


def breath_gaps(examples, spectra, frequencies, rms, rate, fps, count):
    bands = (frequencies >= 1300) & (frequencies <= min(rate/2,6800))
    total_band = (frequencies >= 180) & (frequencies <= min(rate/2,6800))
    power = spectra ** 2
    high = power[:, bands]
    ratio = high.sum(axis=1) / np.maximum(power[:, total_band].sum(axis=1), 1e-10)
    noise = np.exp(np.log(high + 1e-8).mean(axis=1)) / np.maximum(high.mean(axis=1), 1e-10)
    floor = max(.003, float(np.percentile(rms, 12)) * 1.2)
    candidates = (rms >= floor) & (ratio >= .51) & (noise >= .15)
    result = []
    examples = sorted(examples, key=lambda row: (row["start_sec"], row["id"]))
    for current, following in zip(examples, examples[1:]):
        lo = max(0, round(current["end_sec"]*fps))
        hi = min(count, round(following["start_sec"]*fps))
        if hi - lo < 2 or hi - lo > round(.60*fps):
            continue
        valid = candidates[lo:hi]
        for offset, stop in frame_runs(valid):
            if stop - offset < max(2, round(.055*fps)):
                continue
            a, b = lo+int(offset), lo+int(stop)
            result.append({"id":f"breath/{a}", "kind":"closure", "source":"estimated",
                           "start_sec":a/fps, "end_sec":b/fps,
                           "confidence":float(np.clip(ratio[a:b].mean(), 0, 1)),
                           "closure_method":"breath_candidate", "frame_range":[a,b-1],
                           "between":[current["id"],following["id"]],
                           "spectral_flatness":float(noise[a:b].mean())})
    return result


def review_segments(alignment, samples, rate, examples):
    fps, count = alignment["fps"], alignment["last_frame"]+1
    frequencies, spectra, rms = local_spectrum(samples, rate, fps, count)
    by_line = defaultdict(list)
    for row in alignment["tokens"]:
        by_line[row["line_id"]].append(row)
    breaths = breath_gaps(examples, spectra, frequencies, rms, rate, fps, count)
    return {
        "fast_lines":fast_lines(alignment, by_line, fps, count),
        "harmony_lines":harmony_lines(alignment, spectra, frequencies, rms, fps, count),
        "breath_candidates":breaths,
        "fast_definition":"line mean <4 frames or at least 3 consecutive aligned syllables each <4 frames",
        "harmony_definition":"source singer labels with non-octave dual harmonic evidence on the mixed vocal stem; unison, identities and independent lyrics cannot be determined from pitch alone",
        "breath_definition":"short inter-syllable gaps containing sustained broadband unvoiced energy; candidate closures are sampled as zero"
    }
