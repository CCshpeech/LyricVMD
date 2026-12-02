"""Stitch untranslated Mandarin phone posteriors on the original audio clock."""

import hashlib
from pathlib import Path

import numpy as np

from lyrics_lipsync import vocal_samples
from sofa_backend import Sofa


def acoustic(args):
    if not 0 < args.overlap_sec < args.chunk_sec / 2:
        raise ValueError("Overlap must be shorter than half a chunk")
    model = Sofa(args.sofa_source, args.checkpoint, args.device, args.threads)
    samples, rate = vocal_samples(args.audio, model.rate)
    chunk = round(args.chunk_sec * rate)
    overlap = round(args.overlap_sec * rate)
    step = chunk - overlap
    cuts = []
    for start in range(0, len(samples), step):
        stop = min(start + chunk, len(samples))
        audio = samples[start:stop]
        # SOFA's STFT needs a little context for very short files.
        padded = np.pad(audio, (0, max(0, 4096 - len(audio))))
        phone, ctc = model.acoustic_posteriors(padded)
        times = start / rate + np.arange(len(phone)) * model.period
        left = (start + (overlap / 2 if start else 0)) / rate
        right = (stop - (overlap / 2 if stop < len(samples) else 0)) / rate
        keep = (times >= left) & (times < right)
        cuts.append((times[keep], phone[keep], ctc[keep]))
        print(f"Phones {start/rate:.2f}–{stop/rate:.2f}s", flush=True)
        if stop == len(samples):
            break
    if not cuts:
        raise ValueError("Empty vocal track")
    times, phone, ctc = (np.concatenate(slices) for slices in zip(*cuts, strict=True))
    symbols = [model.model.vocab[i] for i in range(phone.shape[1])]
    if not (np.isfinite(phone).all() and np.isfinite(ctc).all() and np.all(np.diff(times) > 0)):
        raise ValueError("Invalid stitched phone posteriors")
    with args.output.open("xb") as file:
        with args.audio.open("rb") as wav:
            audio_sha = hashlib.file_digest(wav, "sha256").hexdigest()
        np.savez_compressed(file, times=times, phone=phone, ctc=ctc, symbols=symbols,
                            duration=len(samples)/rate, chunk_sec=args.chunk_sec,
                            overlap_sec=args.overlap_sec, backend=f"SOFA {args.language} phone + CTC",
                            audio_sha256=audio_sha)


class AcousticEvidence:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as file:
            self.times = file["times"]
            self.phone = file["phone"]
            self.ctc = file["ctc"]
            self.ids = dict(zip(file["symbols"].tolist(), range(self.phone.shape[1]), strict=True))
            self.duration = float(file["duration"])
            self.audio_sha256 = str(file["audio_sha256"]) if "audio_sha256" in file else None
            self.description = {"backend": str(file["backend"]), "observations": len(self.times),
                                "chunk_sec": float(file["chunk_sec"]),
                                "overlap_sec": float(file["overlap_sec"])}

    def probe(self, start, end, phones):
        rows = (int(np.searchsorted(self.times, bound)) for bound in (start, end))
        lo, hi = rows
        ids = [self.ids[p] for p in phones if p in self.ids]
        if hi <= lo or not ids:
            return None
        # The frame head indicates sustained articulation. CTC supplies
        # sparse onset evidence, so its blank is never treated as silence.
        dense = np.sum(self.phone[lo:hi, ids], axis=1)
        ctc = np.sum(self.ctc[lo:hi, ids], axis=1)
        return self.times[lo:hi], dense, ctc

    def series(self, times, phones):
        ids = [self.ids[p] for p in phones if p in self.ids]
        return np.interp(times, self.times, self.phone[:, ids].sum(axis=1))

    def vowel_disagreement(self, start, end, expected, families):
        if expected not in families or end - start < .055:
            return None
        lo, hi = (int(np.searchsorted(self.times, time)) for time in (start, end))
        if hi - lo < 4:
            return None
        scores = {}
        for family, phones in families.items():
            ids = [self.ids[p] for p in phones if p in self.ids]
            if ids:
                scores[family] = self.phone[lo:hi, ids].max(axis=1)
        if expected not in scores or len(scores) < 2:
            return None
        winner = max(scores, key=lambda key: np.median(scores[key]))
        margin = scores[winner] - scores[expected]
        level = float(np.median(scores[winner]))
        if winner == expected or level < .28 or np.mean(margin >= .15) < .70:
            return None
        return {"expected_family": expected, "observed_family": winner,
                "median_competing_posterior": level, "median_margin": float(np.median(margin))}


def configure_acoustic(subs):
    p = subs.add_parser("evidence", help="Cache SOFA frame/CTC evidence from a vocal track")
    for key in ("audio", "sofa-source", "checkpoint", "output"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--language", default="cmn")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--chunk-sec", type=float, default=14.0)
    p.add_argument("--overlap-sec", type=float, default=1.0)
    p.set_defaults(run=acoustic)
