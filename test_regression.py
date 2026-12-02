"""Offline regression for known syllables on a synthetic vocal WAV."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

from lyrics_lipsync import load_json, write_json
from event_timeline import estimated_events
from mouth import interpolate, read_vmd
from mouth_clarity import dominant_hold, match_opening, opening_metrics


ROOT = Path(__file__).resolve().parent


def fixture(work):
    sample_rate, duration = 16000, 3.4
    time = np.arange(round(sample_rate * duration)) / sample_rate
    sound = np.zeros(len(time))
    phones = np.zeros((len(time)//160, 4), dtype=np.float32)
    ticks = np.arange(len(phones)) / 100
    phones[:, 0] = 1
    tokens = []
    for i, (text, pinyin, phone, start, end, formants) in enumerate([
        ("白", "bai2", "b", .40, .99, [220, 660, 1320]),
        ("米", "mi3", "m", 1.22, 1.80, [220, 440, 2420]),
        ("跑", "pao3", "p", 1.86, 2.44, [220, 880, 1100]),
        ("安", "an1", None, 2.57, 3.03, [220, 660, 1320]),
    ]):
        voice = start + (.065 if phone else 0)
        mask = (time >= voice) & (time < end)
        relative = time[mask] - voice
        envelope = np.minimum(np.clip(relative/.04, 0, 1), np.clip((end-time[mask])/.07, 0, 1))
        sound[mask] = envelope * sum(.08*np.sin(2*np.pi*freq*relative) for freq in formants)
        core = [{"phone":"vowel", "start_sec":voice, "end_sec":end}]
        if phone:
            support = (ticks >= start) & (ticks < voice)
            phones[support, 0] = .04
            phones[support, ("SP","b","m","p").index(phone)] = .96
            core.insert(0, {"phone":phone,"start_sec":start,"end_sec":voice})
        tokens.append({"text":text,"pinyin":pinyin,"line_id":"L01","token_index":i,"singer":"fixture",
                       "start_sec":start,"end_sec":end,"confidence":.95,"low_confidence":False,
                       "phones":core,"method":"SOFA synthetic boundary fixture"})
    sf.write(work/"vocals.wav", sound, sample_rate, subtype="FLOAT")
    write_json(work/"alignment.json", {"fps":30,"last_frame":101,"aligner":"fixture",
                                      "lines":[{"id":"L01","low_confidence_tokens":[]}],"tokens":tokens})
    np.savez_compressed(work/"phones.npz", times=ticks, phone=phones, ctc=phones,
                        symbols=["SP","b","m","p"], duration=duration, chunk_sec=14.,
                        overlap_sec=1., backend="synthetic")


def run_cli(work, command, **flags):
    args = [sys.executable, "-B", str(ROOT/"lyrics_lipsync.py"), command]
    for flag, value in flags.items():
        args.extend([f"--{flag.replace('_','-')}", str(value)])
    subprocess.run(args, cwd=work, check=True)


def regression(work):
    fixture(work)
    options = {"audio":"vocals.wav", "alignment":"alignment.json", "evidence":"phones.npz"}
    run_cli(work, "events", **options, output="events.json")
    initial = load_json(work/"events.json")
    shapes = [e for e in initial["events"] if e["kind"] == "viseme"]
    assert [e["hold"] for e in shapes] == ["a","i","a","a"]
    assert [e["exit"] for e in shapes] == [["i"],[],["o"],[]]
    closures = [e for e in initial["events"] if e["kind"] == "closure"]
    assert len(closures) == 3 and all(row["closure_method"] == "phone_posterior" for row in closures)
    run_cli(work, "curves", events="events.json", audio="vocals.wav", output="curves.npz", preset="detailed")
    run_cli(work, "keys", curves="curves.npz", output="keys.json", tolerance="0.018")
    run_cli(work, "vmd", keys="keys.json", output="test.vmd", report="report.json")
    report = load_json(work/"report.json")
    assert report["vmd_readback_ok"]
    assert report["bilabials_checked"] == report["bilabials_hit"] == report["bilabials_acoustic_placement"] == 3
    assert report["main_vowels_matched"] == report["main_vowels_checked"] == 4
    assert report["stable_vowel_clarity"]["open_frames_tested"] > 12
    assert not report["stable_vowel_clarity"]["violations"]
    assert report["measured_interpolation_l1_error"] <= .018001
    assert report["max_weight_sum"] <= 1 and report["max_simultaneous_morphs"] <= 2
    assert report["no_vocal_open_frames"] == []
    tracks = read_vmd(work/"test.vmd")
    assert set(tracks) == set("あいうえお") and sum(map(len, tracks.values())) < 102 * 5 // 3
    assert report["vmd_key_frame_range"] == [0, 101]
    original = interpolate(tracks, list(tracks), 102)
    changed = shapes[1]
    changed.update(source="manual", hold="o", confidence=1)
    inserted = {"id":"manual-check","kind":"closure","source":"manual","confidence":1.,
                "start_sec":1.5,"end_sec":1.54}
    initial["events"].append(inserted)
    write_json(work/"manual.json",initial)
    run_cli(work, "events", **options, keep_manual="manual.json", output="merged.json")
    manual = [e for e in load_json(work/"merged.json")["events"] if e["source"] == "manual"]
    assert {e["id"]:e for e in manual} == {changed["id"]:changed,inserted["id"]:inserted}
    run_cli(work, "curves", events="merged.json", audio="vocals.wav", output="edited-curves.npz", preset="detailed")
    with np.load(work/"edited-curves.npz", allow_pickle=False) as file:
        weights, names = file["weights"], file["morphs"].tolist()
    assert weights[45].sum() == 0
    assert weights[48,names.index("お")] > .10 and original[48,names.index("い")] > .10


def estimated_gap():
    class ControlledSpectrum:
        def acoustic_scores(self, times):
            return ["a","i","o"], np.tile([.84,.21,.08], (len(times), 1))

    class ControlledPhones:
        def series(self, times, symbols):
            value = .84 if symbols == ["a"] else .025
            return np.full(len(times), value)

    rate, fps = 16000, 30
    time = np.arange(rate*2) / rate
    music = .15 * (np.sin(2*np.pi*210*time) + .5*np.sin(2*np.pi*420*time))
    voice = np.zeros(60)
    voice[12:27] = voice[42:54] = .8
    result = estimated_events(
        [{"line_id":"L01","start_sec":.4,"end_sec":.9}],
        [{"id":"L01"}], ControlledSpectrum(), ControlledPhones(),
        voice, music, rate, fps, load_json(ROOT/"language_zh.json")
    )
    assert len(result) == 1 and result[0]["source"] == "estimated"
    assert result[0]["start_sec"] == 1.4 and result[0]["hold"] == "a"


def clarity_and_amplitude():
    pose = np.array([.62,.32,0,0,0])
    pure = dominant_hold(pose,.825)
    assert np.isclose(pure.sum(),pose.sum()) and np.isclose(pure.max()/pure.sum(),.825)
    curve = np.arange(.1,.9,.01)[:,None] * (pure/pure.sum())
    reference = .05 + (curve.sum(axis=1) - .05)**1.3
    adjusted, _ = match_opening(curve,reference,slice(None))
    old = np.percentile(reference,[50,90])
    summary = opening_metrics(adjusted)
    assert np.allclose([summary["opening_total"]["p50"],summary["opening_total"]["p90"]],old,atol=1e-4)
    assert np.allclose(adjusted.max(axis=1)/adjusted.sum(axis=1),.825)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    root = parser.parse_args().work_dir.resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=root, prefix="lyrics-regression-") as temporary:
        work = Path(temporary).resolve(strict=True)
        if not work.is_relative_to(root):
            raise RuntimeError("Regression directory escaped its workspace")
        regression(work)
    estimated_gap()
    clarity_and_amplitude()
    print("PASS: mapping, acoustic closures, sparse keys, VMD readback, manual regeneration and estimated gaps")


if __name__ == "__main__":
    main()
