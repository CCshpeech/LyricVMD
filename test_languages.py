"""Offline G2P and core regression cases for all four packs."""

from collections import Counter
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from languages import adapter, poses_for, rules, validate_units
from lyrics_input import load_text, prepare_document, refresh_reading
from lyrics_lipsync import load_json, write_json
from mouth import read_vmd
from multilingual_align import priors, use_prior
from test_regression import run_cli


class LanguageRegression(unittest.TestCase):
    def export(self, lang, units, holds, closures, nasal=False):
        scratch = Path(os.environ["MMD_WORK_ROOT"]).resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix="lyrics-pack-",dir=scratch) as temp:
            folder = Path(temp)
            rate = 16000
            duration = 1.08 + len(units)*.52
            time = np.arange(round(rate*duration))/rate
            samples = np.zeros_like(time)
            rows = []
            for i,row in enumerate(validate_units(units,lang)):
                start = .28+i*.52
                attack, end = start+.065, start+.50
                mask = (time >= attack) & (time < end)
                relative = time[mask]-attack
                samples[mask] = (.15*np.sin(2*np.pi*220*relative) + .04*np.sin(2*np.pi*660*relative))
                rows.append(dict(row, line_id="L01", token_index=i, start_sec=start, end_sec=end,
                                 vowel_start_sec=attack, confidence=.95, phones=[], low_confidence=False))
            sf.write(folder/"vocals.wav",samples,rate)
            count = round(duration*30)
            write_json(folder/"alignment.json", {"aligner":"fixture", "language":lang,
                       "fps":30,"last_frame":count-1,"lines":[{"id":"L01","low_confidence_tokens":[]}],
                       "tokens":rows})
            run_cli(folder,"events",audio="vocals.wav",alignment="alignment.json",output="events.json")
            timeline = load_json(folder/"events.json")
            self.assertEqual([row["hold"] for row in timeline["events"] if row["kind"] == "viseme"],holds)
            config = Path(__file__).with_name("model_sees.json")
            model = load_json(config)
            if nasal:
                model["channels"]["n"] = {"morph":"ん","scale":1}
                model["nasal_channel"] = "n"
            write_json(folder/"model.json",model)
            run_cli(folder,"curves",audio="vocals.wav",model="model.json",events="events.json",
                    output="curves.npz",preset="detailed")
            run_cli(folder,"keys",curves="curves.npz",output="keys.json")
            run_cli(folder,"vmd",keys="keys.json",output="mouth.vmd",report="report.json")
            report = load_json(folder/"report.json")
            shape_keys = read_vmd(folder/"mouth.vmd")
            self.assertEqual(set(shape_keys),set("あいうえおん" if nasal else "あいうえお"))
            self.assertEqual(report["bilabials_hit"],closures)
            self.assertEqual(report["bilabials_checked"],closures)
            self.assertTrue(report["vmd_readback_ok"])
            self.assertLess(sum(map(len,shape_keys.values())),count*len(shape_keys)//2)
            self.assertLessEqual(report["measured_interpolation_l1_error"], model["key_tolerance"]+1e-6)
            self.assertEqual(report["no_vocal_open_frames"],[])
            self.assertEqual(report["stable_vowel_clarity"]["violations"],[])
            self.assertLessEqual(report["max_weight_sum"],1)
            if nasal:
                self.assertTrue(any(weight>0 for _,weight in shape_keys["ん"]))
            return timeline

    def test_mandarin(self):
        sample = adapter("cmn").units("白米跑安")
        self.assertEqual([p["reading"] for p in sample],["bai2","mi3","pao3","an1"])
        self.assertEqual(rules("cmn")["finals"]["en"]["hold"],"e")
        self.export("cmn",sample,["a","i","a","a"],3)

    def test_japanese(self):
        lang = adapter("jpn")
        text = lang.units("私は山へ魚を見に行く")
        self.assertIn("ワ",[p["reading"] for p in text])
        self.assertIn("エ",[p["reading"] for p in text])
        self.assertIn("o",next(p["phones"] for p in text if p["reading"] == "ヲ"))
        self.assertEqual([p["phones"] for p in lang.units("運命","さだめ")],[["s","a"],["d","a"],["m","e"]])
        sample=lang.units("読み","きゃっぱーん")
        self.assertEqual([p["phones"] for p in sample],[["ky","a"],["cl"],["p","a"],["a"],["N"]])
        self.export("jpn",sample,["a","closed","a","a","a"],1,nasal=True)

    def test_english(self):
        lang = adapter("eng")
        sample = lang.units("my boy who pays")
        self.assertEqual([p["viseme_final"] for p in sample],["AY","OY","UW","EY"])
        self.assertEqual(lang.units("about")[0]["viseme_final"],"AX")
        for value in ("AY","AW","OY","EY","OW"):
            self.assertTrue(rules("eng")["finals"][value]["exit"])
        self.export("eng",sample,["a","o","u","eh"],3)

    def test_korean(self):
        lang = adapter("kor")
        sample = lang.units("밥 먹고 문 앞에 와요.")
        self.assertEqual("".join(p["reading"] for p in sample),"밤먹꼬문아페와요")
        self.assertTrue(sample[0]["terminal_close"] and sample[3]["terminal_nasal"])
        self.assertTrue(sample[5]["viseme_initial"] == "ㅍ")
        self.assertEqual(len(rules("kor")["finals"]),21)
        events = self.export("kor",sample,["a","eo","o","u","a","eh","a","o"],4)
        self.assertGreater(Counter(e.get("closure_method") for e in events["events"])["terminal_labial"],0)

    def test_mixed_timed_and_edit(self):
        plain = prepare_document({"lines":[{"text":"白 {{運命|さだめ|jpn}} {{wow|W AW1|eng}} 문"}]},"cmn")
        units = plain["lines"][0]["tokens"]
        self.assertEqual([u["language"] for u in units],["cmn","jpn","jpn","jpn","eng","kor"])
        row = refresh_reading(dict(units[4],reading="W OW1"),"cmn")
        self.assertEqual(row["viseme_final"],"OW")
        for value in ("[00:01.00]<00:01.00>白<00:01.30>米<00:01.60>",
                      "[1000,600](1000,300,0)白(1300,300,0)米"):
            lyric = prepare_document(load_text(value),"cmn")
            bounds = priors(lyric["lines"],1.6)
            self.assertEqual(bounds,[(1.,1.3),(1.3,1.6)])
            row, warnings = use_prior(None,bounds[0],.3)
            self.assertEqual(row["timing"],"source_prior")
            self.assertTrue(warnings)
        for lang in ("cmn","jpn","eng","kor"):
            poses = poses_for([lang])
            self.assertTrue(all(item["hold"] in poses for item in rules(lang)["finals"].values()))

    def test_simplified_envelope_and_four_language_mapping(self):
        from simplified_curves import evaluate_simplified

        model = load_json(Path(__file__).with_name("model_sees.json"))
        fps, rate = 30,16000
        t = np.arange(rate*5)/rate
        signal = np.sin(440*np.pi*t)*(.095+.055*np.sin(9*t)) * ((t>.25) & (t<4.75))
        inputs = [("cmn","e","a"), ("cmn","apical","a"), ("cmn","v","u"), ("cmn","ai","a"),
                  ("jpn","o","o"), ("eng","AX","a"), ("eng","AY","a"), ("kor","ㅢ","i")]
        events = [{"id":str(i),"text":"test","kind":"viseme","source":"lyrics","language":language,
                   "timing":"aligned","confidence":.95,"start_sec":.38+i*.50,"end_sec":.77+i*.5,
                   "final":final,"onset_pose":"rounded","exit":["i"],"nasal":True}
                  for i,(language,final,_) in enumerate(inputs)]
        events[4]["timing"] = "estimated"
        doc = {"schema_version":1,"events":events,"language":"cmn","fps":fps,"last_frame":149}
        def sample(doc, color, glides=False):
            return evaluate_simplified(doc,model,signal,rate,0,149,.80,0,color,glides,None,None)
        names, light, _, _, report, _ = sample(doc,.35)
        _, strong, _, _, _, _ = sample(doc, .75)
        _, neutral, _, _, _, _ = sample(dict(doc,events=[]), .75)
        _, glide, _, _, _, _ = sample(doc,.75,True)
        self.assertEqual([e["color_family"] for e in report["simplified_rule_audit"]],
                         [item[2] for item in inputs])
        for lang in ("cmn","jpn","eng","kor"):
            self.assertEqual(set(rules(lang)["simplified"]["finals"]), set(rules(lang)["finals"]))
        self.assertTrue(np.any(np.abs(strong-light)>1e-5))
        self.assertTrue(np.any(np.abs(strong-glide)>1e-5))
        for weights in (light,strong,neutral,glide):
            self.assertTrue(np.allclose(weights.sum(axis=1),neutral.sum(axis=1),rtol=0,atol=1e-12))
            self.assertTrue(np.all((weights>0).sum(axis=1)<=2))
        self.assertGreater(neutral[81,names.index("あ")],0)
        self.assertEqual(strong[81,names.index("お")],0)
        self.assertLessEqual(strong[:,names.index("い")].max(),.26)
        self.assertLessEqual(strong[:,names.index("う")].max(),.23)

    def test_simplified_closure_is_a_dip(self):
        from simplified_curves import soft_lip_closures

        config = load_json(Path(__file__).with_name("model_sees.json"))["simplified"]
        opening = np.array([.5,.5,.25,.5,.5,.5,.5])
        closure = {"id":"x/c","kind":"closure","source":"lyrics","parent_id":"x",
                   "start_sec":2/30,"end_sec":3/30}
        quiet, audited = soft_lip_closures(opening,[closure],{"x":.8},30,len(opening),config)
        self.assertEqual(audited[0]["mode"],"acoustic_valley")
        self.assertAlmostEqual(quiet[2],.25*(1-config["closure_valley_depth"]))
        flat = np.full(7,.5)
        gentle, audited = soft_lip_closures(flat,[closure],{"x":.8},30,len(flat),config)
        self.assertEqual(audited[0]["mode"],"brief_soft")
        self.assertEqual(np.count_nonzero(gentle!=flat),1)
        self.assertGreater(gentle[2],.45)
        same, audited = soft_lip_closures(opening,[closure],{"x":0.},30,len(opening),config)
        self.assertTrue(np.array_equal(same,opening))
        self.assertEqual(audited,[])

    def test_simplified_opening_deadband_stabilizes_ripple(self):
        from simplified_curves import stabilize_opening

        # Silence -> crisp onset -> sustained note with ±0.05 vibrato ripple -> accent -> silence
        x = np.array(
            [0.0, 0.0, 0.25, 0.55]
            + [0.50, 0.55, 0.46, 0.54, 0.47, 0.53, 0.48, 0.52, 0.47, 0.53]
            + [0.70, 0.72, 0.69, 0.71, 0.68, 0.70]
            + [0.20, 0.0, 0.0],
            dtype=float,
        )
        # deadband=0 is bit-for-bit identity
        self.assertTrue(np.array_equal(stabilize_opening(x, 0.0), x))
        y = stabilize_opening(x, 0.16)
        # Silence stays strictly closed
        self.assertEqual(y[0], 0.0)
        self.assertEqual(y[1], 0.0)
        self.assertEqual(y[-1], 0.0)
        self.assertEqual(y[-2], 0.0)
        # Sustained ripple interior [4:13] has zero direction reversals
        interior = y[4:13]
        d = np.diff(interior)
        nz = np.sign(d[np.abs(d) > 1e-6])
        flips = int(np.sum(nz[1:] * nz[:-1] < 0)) if len(nz) > 1 else 0
        self.assertEqual(flips, 0)
        # Large accent jump (0.50 -> 0.70) is preserved
        self.assertGreater(y[15:19].mean(), 0.65)
        self.assertLess(y[5:12].mean(), 0.56)


if __name__ == "__main__":
    unittest.main()
