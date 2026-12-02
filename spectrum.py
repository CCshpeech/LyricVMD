"""Song-specific vowel evidence calibrated from resolved lyric events."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft


def unit(values, axis=-1):
    return values / np.maximum(np.linalg.norm(values, axis=axis, keepdims=True), 1e-8)


class VowelTemplates:
    def __init__(self, samples, rate, examples, families):
        hop = round(rate * .01)
        width = min(len(samples), round(rate * .05))
        hop = min(width, hop)
        freqs, self.times, field = stft(samples, rate, nperseg=width,
                                        noverlap=width - hop, nfft=2048)
        # Smooth narrow harmonics before comparing broad resonances.
        spectrum = np.log(np.maximum(np.abs(field[(freqs >= 220) & (freqs <= 4300)]) ** 2, 1e-10))
        spectrum = gaussian_filter1d(spectrum, 3.5, axis=0)
        self.features = unit((spectrum - spectrum.mean(axis=0)).T)
        self.examples = defaultdict(list)
        for event in examples:
            family = families.get(event["hold"])
            if family is None or event["confidence"] < (.15 if event["method"].startswith("SOFA") else .32):
                continue
            start = event["start_sec"] + event["vowel_delay_sec"]
            extent = event["end_sec"] - start
            if extent < .10:
                continue
            segment = self.indices(start + .25 * extent, start + .65 * extent)
            if len(segment):
                self.examples[family].append((event["line_id"], unit(self.features[segment].mean(axis=0))))
        self.families = families

    def indices(self, start, end):
        return np.arange(np.searchsorted(self.times, start), np.searchsorted(self.times, end))

    def prototypes(self, exclude_line=None):
        result = {}
        for family, examples in self.examples.items():
            vectors = [vec for line, vec in examples if line != exclude_line]
            if len(vectors) >= 3:
                result[family] = unit(np.mean(vectors, axis=0))
        return result

    def check(self, event, templates):
        expected = self.families.get(event["hold"])
        if expected not in templates or len(templates) < 2:
            return None
        vowel = event["start_sec"] + event["vowel_delay_sec"]
        duration = event["end_sec"] - vowel
        rows = self.indices(vowel + .28 * duration, vowel + .68 * duration)
        if len(rows) < 2:
            return None
        measurement = unit(np.mean(self.features[rows], axis=0))
        scores = {name: float(measurement @ prototype) for name, prototype in templates.items()}
        winner = max(scores, key=scores.get)
        margin = scores[winner] - scores[expected]
        if winner == expected or scores[winner] < .52 or margin < .14:
            return None
        return {"expected_family": expected, "observed_family": winner,
                "expected_similarity": scores[expected], "observed_similarity": scores[winner],
                "margin": margin}

    def tail(self, event, templates):
        if len(event["exit"]) != 1:
            return None
        hold = self.families.get(event["hold"])
        tail = self.families.get(event["exit"][0])
        if hold not in templates or tail not in templates or hold == tail:
            return None
        end = event["end_sec"]
        vowel = event["start_sec"] + event["vowel_delay_sec"]
        if end - vowel < .28:
            return None
        rows = self.indices(vowel + .42 * (end - vowel), end - .015)
        values = self.features[rows]
        delta = gaussian_filter1d(values @ (templates[tail] - templates[hold]), 1.4)
        score = values @ templates[tail]
        for offset in range(5, len(rows) - 4):
            t = self.times[rows[offset]]
            if (t >= max(vowel + .56 * (end - vowel), end - .38)
                    and delta[offset-5:offset].mean() < -.055
                    and np.min(delta[offset:offset+5]) > .045
                    and score[offset:offset+5].mean() >= .48):
                return end - t
        return None

    def acoustic_scores(self, frames):
        templates = self.prototypes()
        if len(templates) < 3:
            return [], np.empty((len(frames), 0))
        rows = np.searchsorted(self.times, frames).clip(0, len(self.times) - 1)
        return list(templates), self.features[rows] @ np.array(list(templates.values())).T
