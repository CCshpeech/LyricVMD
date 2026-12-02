"""File-to-file audio separation, sparse keying and VMD output."""

import json
import os
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np

from lyrics_lipsync import load_json, write_json
from mouth import interpolate, make_tracks, read_vmd, sparse_keys, write_tracks_vmd
from mouth_clarity import opening_metrics, stable_metrics
from timeline_curves import correlation_profile


def separate(args):
    import soundfile as sf

    source = args.audio.resolve(strict=True)
    if source.suffix.lower() != ".wav":
        raise ValueError("Provide a source WAV to preserve the source sample clock")
    original = sf.info(source)
    work = args.work_dir.resolve()
    stem = work / "htdemucs" / source.stem / "vocals.wav"
    manifest = work / "separation.json"
    if stem.exists() or manifest.exists():
        raise FileExistsError(f"Separation output already exists: {work}")
    local = os.environ.get("LYRICVMD_DEMUCS_DIR")
    repo = ["--repo", local] if local else []
    subprocess.run([sys.executable, "-B", "-m", "demucs", *repo, "-n", "htdemucs", "-d", args.device,
                    "--float32", "--two-stems", "vocals", "-o", str(work), str(source)], check=True)
    result = sf.info(stem)
    reference_frames = round(original.duration * result.samplerate)
    if abs(result.frames - reference_frames) > int(original.samplerate != result.samplerate):
        raise ValueError(f"Vocal stem sample count differs from source clock: {result.frames} vs {reference_frames}")
    write_json(manifest, {"engine":"Demucs htdemucs", "source":str(source),
                          "vocals":str(stem), "audio_offset_samples":0,
                          "sample_rate":result.samplerate, "sample_count":result.frames})
    print(stem)


def key_report(qa, restored, names, eligible_frames, tolerance, error):
    first, last = qa["frame_range_inclusive"]
    closure_expected = [row for row in qa["per_event"] if row["closure_expected"]]
    closure_checks = [row for row in closure_expected if row.get("closure_assessable", True)]
    closure_misses = []
    vowels = [row for row in qa["per_event"] if row["expected_morph"] is not None]
    for row in vowels:
        frame = row["main_frame"]
        value = restored[frame] if frame is not None else None
        actual = names[int(np.argmax(value))] if value is not None and value.sum() > 1e-8 else None
        row.update(actual_morph=actual, main_matches=actual == row["expected_morph"])
    for row in closure_checks:
        row["closure_hit"] = any(restored[frame].sum() <= 1e-8 for frame in row["closure_frames"])
        if not row["closure_hit"]:
            closure_misses.append(row["id"])
    total = restored.sum(axis=1)
    qa.update(main_vowels_checked=len(vowels), main_vowels_matched=sum(row["main_matches"] for row in vowels),
              bilabials_checked=len(closure_checks), bilabials_hit=len(closure_checks)-len(closure_misses),
              bilabial_misses=closure_misses,
              bilabials_outside_window=[row["id"] for row in closure_expected
                                        if not row.get("closure_assessable", True)],
              bilabials_acoustic_placement=sum(
                  row["closure_hit"] and row["closure_method"] in {"phone_posterior", "ctc_peak", "energy_dip"}
                  for row in closure_checks),
              bilabial_hit_methods=dict(Counter(row["closure_method"] for row in closure_checks
                                                if row["closure_hit"])),
              max_weight_sum=float(total.max()), max_simultaneous_morphs=int((restored > 0).sum(axis=1).max()),
              no_vocal_open_frames=(np.flatnonzero(~eligible_frames[first:last+1] &
                                                   (total[first:last+1] > 0)) + first).tolist(),
              outside_range_open_frames=int(np.count_nonzero(total[:first]) + np.count_nonzero(total[last+1:])),
              measured_interpolation_l1_error=error, key_tolerance=tolerance)


def keys(args):
    with np.load(args.curves, allow_pickle=False) as f:
        curve, names = f["weights"], f["morphs"].tolist()
        level, fps = f["energy"], float(f["fps"])
        legacy = f["legacy_energy"]
        vocal_energy = f["vocal_energy"] if "vocal_energy" in f else None
        old_opening = f["reference_opening_curve"] if "reference_opening_curve" in f else None
        qa = json.loads(str(f["qa"]))
    tolerance = qa["key_tolerance"] if args.tolerance is None else args.tolerance
    if not 0 < tolerance < 1:
        raise ValueError("Key tolerance must lie between 0 and 1")
    first, last = qa["frame_range_inclusive"]
    # A support change at neighboring frames must remain explicit. This
    # prevents simplification from reviving extra morphs or a closed mouth.
    support_changes = np.flatnonzero(np.any((curve[1:] > 0) != (curve[:-1] > 0), axis=1)) + 1
    anchors = {first, last, *support_changes.tolist(), *(support_changes - 1).tolist()}
    anchors.update(qa.get("common_opening_keys", []))
    anchors.update(row["main_frame"] for row in qa["per_event"] if row["main_frame"] is not None)
    for row in qa["per_event"]:
        span = row.get("stable_frames")
        if span:
            anchors.update((span[0], span[-1]))
    selection = sparse_keys(curve, anchors, tolerance)
    tracks = make_tracks(names, selection, curve)
    restored = interpolate(tracks, names, len(curve))
    error = float(np.max(np.abs(restored - curve).sum(axis=1)))
    eligible = level > qa["energy_gate"]["normalized"]
    key_report(qa, restored, names, eligible, tolerance, error)
    clarity = stable_metrics(qa, restored, names, eligible) if "dominant_share_minimum" in qa else {
        "status": "descriptive opening statistics below", "violations": []}
    qa["stable_vowel_clarity"] = clarity
    qa["opening"] = opening_metrics(restored[first:last+1])
    qa["range_open_p90"] = qa["opening"]["opening_total"]["p90"]
    qa["breath_open_frames"] = [f for f in qa.get("breath_frames", []) if restored[f].sum() > 0]
    if (error > tolerance + 1e-6 or qa["max_weight_sum"] > 1 or
            qa["max_simultaneous_morphs"] > qa["max_shapes"] or qa["no_vocal_open_frames"] or
            qa["outside_range_open_frames"] or qa["breath_open_frames"]):
        raise ValueError("Sparse keys failed the linear-interpolation or gate invariant")
    qa["keys_per_morph"] = {name: len(rows) for name, rows in tracks.items()}
    zone = slice(first, last + 1)
    sum_of_morphs = restored.sum(axis=1)[zone]
    qa["morph_deformation"] = {
        name: {"max":float(np.max(channel)), "mean":float(np.mean(channel))}
        for name, channel in zip(names, restored[zone].T, strict=True)}
    if qa.get("preset") == "simplified":
        for name in names:
            if qa["morph_deformation"][name]["max"] > qa["morph_caps"][name]+1e-6:
                raise ValueError(f"Simplified morph exceeded its configured cap: {name}")
    qa["energy_sync"] = {
        "adaptive": correlation_profile(level[zone], sum_of_morphs),
        "legacy_gate_on_current_vocals": correlation_profile(legacy[zone], sum_of_morphs, 6),
        "measured_on_linear_vmd_readback": True
    }
    if vocal_energy is not None:
        qa["energy_sync"]["vocal_energy_pre_envelope"] = correlation_profile(vocal_energy[zone],sum_of_morphs,6)
    if old_opening is not None:
        qa["reference_opening_sync"] = correlation_profile(old_opening[zone],sum_of_morphs,6)
    write_json(args.output, {"schema_version":1, "fps":fps, "last_frame":len(curve)-1,
                             "tracks":tracks, "qa":qa})


def vmd(args):
    bundle = load_json(args.keys)
    if bundle["schema_version"] != 1:
        raise ValueError("Unsupported sparse key file")
    tracks = {name: [(int(f), float(w)) for f, w in rows]
              for name, rows in bundle["tracks"].items()}
    last = bundle["last_frame"]
    for name, rows in tracks.items():
        frames = [frame for frame, _ in rows]
        if (not rows or sorted(set(frames)) != frames or frames[0] < 0 or frames[-1] > last
                or any(not 0 <= value <= 1 for _, value in rows)):
            raise ValueError(f"Invalid sparse track: {name}")
    write_tracks_vmd(args.output, tracks)
    retrieved = read_vmd(args.output)
    if retrieved != tracks:
        raise ValueError("VMD failed exact float32 and frame readback")
    report = bundle["qa"]
    report["vmd_readback_ok"] = True
    report["vmd_morphs"] = list(retrieved)
    report["vmd_key_frame_range"] = [
        min(frame for track in retrieved.values() for frame, _ in track),
        max(frame for track in retrieved.values() for frame, _ in track)
    ]
    write_json(args.report, report)


def configure_stages(subs):
    p = subs.add_parser("separate", help="Separate one source WAV without trimming silence")
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.set_defaults(run=separate)
    p = subs.add_parser("keys", help="Compress sampled curves with a linear-error tolerance")
    p.add_argument("--curves", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tolerance", type=float)
    p.set_defaults(run=keys)
    p = subs.add_parser("vmd", help="Write and read back sparse morph-only VMD")
    for key in ("keys", "output", "report"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.set_defaults(run=vmd)
