"""Integration tests for the loopback API, real PMX inspection, and export readback.

Set LYRICVMD_TEST_CONFIG to a JSON file with existing local models,
LYRICVMD_TEST_PMX to a SEES 2.55 PMX, and MMD_WORK_ROOT to the D: scratch root.
Optionally set LYRICVMD_TEST_SESSION to exercise an already running portable EXE.
"""

import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse
import urllib.request
import wave

from app.server import Studio
from mouth import read_vmd


def create_audio(path):
    rate = 16000
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        samples = bytearray()
        for index in range(rate * 3):
            ts = index / rate
            level = (.46 if .33 < ts < 1.10 else .32 if 1.39 < ts < 2.33 else 0)
            tone = level * (math.sin(ts*440*math.pi) + .21 * math.sin(ts*1320*math.pi))
            samples.extend(struct.pack("<h", int(tone * 32767)))
        output.writeframes(samples)


class LyricsSearchTests(unittest.TestCase):
    def test_authenticated_search_and_upstream_failures_without_network(self):
        title, artist = "试唱 + 歌", "テスト & Artist"
        synced = "[00:05.00]はじめ\n[00:07.00]試唱"
        fixture = [
            {"trackName": title, "artistName": artist, "duration": 138, "syncedLyrics": synced,
             "plainLyrics": "unused"},
            {"name": "Alternate", "artistName": None, "duration": "invalid", "syncedLyrics": "  ",
             "plainLyrics": "optional text"},
            {"trackName": "Instrumental", "instrumental": True, "plainLyrics": "irrelevant field"},
            {"trackName": "Missing lyrics"},
            None,
        ]
        mock_error = urllib.error.HTTPError("https://lrclib.net/api/search", 429, "Busy", {"Retry-After": "17"}, None)
        responses = [io.BytesIO(json.dumps(fixture).encode()), urllib.error.URLError("offline"), mock_error,
                     io.BytesIO(b'{"unexpected": true}')]
        with tempfile.TemporaryDirectory(prefix="lrclib-test-", dir=os.environ["MMD_WORK_ROOT"]) as temp, \
                patch.dict(os.environ), patch("app.lrclib.urlopen", side_effect=responses) as upstream, Studio(Path(temp)) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = server.origin + "/api/lyrics/search?" + urllib.parse.urlencode({"title": title, "artist": artist})
                request = urllib.request.Request(url, headers={"X-LyricVMD-Token": server.token})
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(url, timeout=10)
                self.assertEqual(error.exception.code, 401)
                upstream.assert_not_called()
                with urllib.request.urlopen(request, timeout=10) as response:
                    rows = json.load(response)["results"]
                self.assertEqual(rows, [
                    {"title": title, "artist": artist, "duration": 138, "synced": True, "lyrics": synced},
                    {"title": "Alternate", "artist": "", "duration": None, "synced": False, "lyrics": "optional text"},
                ])
                sent, = upstream.call_args.args
                query = urllib.parse.urlsplit(sent.full_url)
                self.assertEqual((query.netloc, query.path), ("lrclib.net", "/api/search"))
                self.assertEqual(urllib.parse.parse_qs(query.query), {"track_name": [title], "artist_name": [artist]})
                self.assertGreater(upstream.call_args.kwargs["timeout"], 0)
                self.assertIn("LyricVMD", sent.get_header("User-agent"))
                for status, code in [(503, "lyricsOffline"), (429, "lyricsRetry"), (502, "lyricsUnavailable")]:
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        urllib.request.urlopen(request, timeout=10)
                    with error.exception as response:
                        self.assertEqual(response.code, status)
                        self.assertEqual(json.load(response)["code"], code)
                        if status == 429:
                            self.assertEqual(response.headers["Retry-After"], "17")
            finally:
                server.shutdown()
                thread.join()


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = Path(os.environ["MMD_WORK_ROOT"])
        cls.scratch = tempfile.TemporaryDirectory(prefix="app-test-", dir=work)
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.root = Path(cls.scratch.name) / "中文 テスト 路径"
        cls.root.mkdir()
        cls.config = json.loads(Path(os.environ["LYRICVMD_TEST_CONFIG"]).read_text(encoding="utf-8-sig"))
        session = os.environ.get("LYRICVMD_TEST_SESSION")
        if session:
            state = json.loads(Path(session).read_text(encoding="utf-8"))
            cls.origin, cls.token = state["url"], state["token"]
            for key, path in cls.config["models"].items():
                cls.call(f"/api/models/{key}/import", {"path": path})
        else:
            (cls.root / "config.json").write_text(json.dumps(cls.config), encoding="utf-8")
            server = Studio(cls.root)
            cls.origin, cls.token = server.origin, server.token
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def close():
                server.shutdown()
                server.cleanup()
                server.server_close()
                thread.join()

            cls.addClassCleanup(close)
        cls.call("/api/config", {"work_dir": str(cls.root / "仕事 档"), "output_dir": str(cls.root / "交付 測試")})

    @classmethod
    def request(cls, path, data=None, raw=False, *, headers=None, auth=True):
        options = {"X-LyricVMD-Token": cls.token} if auth else {}
        options.update(headers or {})
        if data is not None and not raw:
            data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            options["Content-Type"] = "application/json"
        request = urllib.request.Request(cls.origin + path, data=data, headers=options)
        return urllib.request.urlopen(request, timeout=30)

    @classmethod
    def call(cls, path, data=None, **kwargs):
        with cls.request(path, data, **kwargs) as response:
            return json.load(response)

    def send_file(self, path):
        return self.call("/api/upload?name=" + urllib.parse.quote(path.name), path.read_bytes(), raw=True)["id"]

    def poll(self, initial, timeout=180):
        started = time.monotonic()
        current = initial
        while current["state"] == "running" and time.monotonic() - started < timeout:
            time.sleep(.15)
            current = self.call("/api/jobs/" + initial["id"])
        self.assertEqual(current["state"], "done", current)
        return current

    def test_health_security_languages(self):
        health = self.call("/api/health")
        self.assertEqual(health["status"], "ok")
        self.assertEqual(len(health["stages"]), 8)
        for locale, expected in {"zh": "生成口型", "ja": "リップ生成", "en": "Generate"}.items():
            self.assertEqual(self.call("/api/i18n/" + locale)["generate"], expected)
            self.call("/api/config", {"language": locale})
            self.assertEqual(self.call("/api/config")["language"], locale)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call("/api/models", auth=False)
        self.assertEqual(error.exception.code, 401)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call("/api/heartbeat", {}, headers={"Origin": "https://example.org"})
        self.assertEqual(error.exception.code, 403)
        with self.request("/") as response:
            self.assertEqual(response.status, 200)
            self.assertIn(b"LyricVMD", response.read())
        for script in ("/style.css", "/studio.js", "/favicon.ico"):
            with self.request(script) as response:
                self.assertEqual(response.status, 200)

    def test_models(self):
        rows = self.call("/api/models")
        self.assertEqual({r["id"] for r in rows},
                         {"ffmpeg", "demucs", "sofa", "sofa-cmn", "sofa-jpn", "mms", "cmudict", "whisper"})
        for row in rows:
            self.assertTrue(row["ready"], row)
            self.assertTrue(Path(row["path"]).exists())
            self.assertTrue(row["license"])
        # Exercise directory discovery, read-only offline validation and persistence.
        d = Path(self.config["models"]["cmudict"])
        folder = d.parent.parent if d.is_file() else d
        imported = self.call("/api/models/cmudict/import", {"path": str(folder)})
        self.assertEqual(Path(imported["path"]).name, "cmudict.zip")

    def test_pmx_read_only(self):
        pmx = Path(os.environ["LYRICVMD_TEST_PMX"])
        before = hashlib.sha256(pmx.read_bytes()).hexdigest()
        result = self.call("/api/pmx", {"upload": self.send_file(pmx)})
        self.assertGreater(result["morph_count"], 20)
        self.assertEqual(result["mouths"], dict.fromkeys("あいうえお", True) | {"ん": False}, result)
        self.assertEqual(hashlib.sha256(pmx.read_bytes()).hexdigest(), before)

    def test_generate_edit_and_readback(self):
        audio = self.root / "中文 日本語 试听.wav"
        create_audio(audio)
        lyric = self.root / "字幕 歌詞 测试.json"
        document = {"lines": [{"text": "啊呀", "start_sec": 0.20, "end_sec": 2.75, "segments": [
            {"text":"啊", "start_sec":.30, "end_sec":1.12},
            {"text":"呀", "start_sec":1.38, "end_sec":2.36}]}]}
        lyric.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        generated = self.poll(self.call("/api/jobs", {"audio": self.send_file(audio),
                              "lyric_file": self.send_file(lyric), "stem": True, "device": "cpu", "backend":"sofa"}))
        route = "/api/jobs/" + generated["id"]
        preview = self.call(route + "/preview")
        self.assertGreater(preview["qa"]["keys"], 10)
        self.assertEqual(preview["fps"], 30)
        self.assertGreater(len(preview["events"]), 0)
        self.assertTrue(preview["qa"]["readback"])
        with self.request(route + "/audio", headers={"Range":"bytes=0-43"}) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read()[:4], b"RIFF")
        before = Path(generated["result"]["output"])
        tracks = read_vmd(before)
        self.assertEqual(set(tracks), set("あいうえお"))
        self.assertIn("中文 日本語 试听", before.name)

        first = preview["events"][0]
        category = "i" if first["color_family"] != "i" else "e"
        update = {"id": first["id"], "color_family": category, "start_sec":first["start_sec"] + .04}
        started = time.monotonic()
        revised = self.poll(self.call(route + "/edit", {"events":[update]}), timeout=35)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 35)
        self.assertEqual(revised["stage"], "vmd")
        self.assertNotIn("[align]", revised["log"])
        output = Path(revised["result"]["output"])
        self.assertNotEqual(output, before)
        self.assertNotEqual(read_vmd(output), tracks)
        after = self.call("/api/jobs/" + revised["id"] + "/preview")
        edited = next(item for item in after["events"] if item["id"] == first["id"])
        self.assertEqual(edited["color_family"], category)
        self.assertAlmostEqual(edited["start_sec"], update["start_sec"])
        print(f"App VMD: {preview['qa']['keys']} keys, edited in {elapsed:.2f}s, {output.name}", flush=True)

    def test_energy_only_opens_neutrally_with_silent_gaps(self):
        audio = self.root / "无歌词 歌詞なし.wav"
        create_audio(audio)
        generated = self.poll(self.call("/api/jobs", {
            "audio": self.send_file(audio), "stem": True, "no_lyrics": True,
            "language": "eng", "backend": "sofa", "preset": "detailed", "opening_deadband": .12,
        }))
        self.assertEqual(generated["kind"], "energy")
        self.assertEqual(generated["result"]["settings"]["preset"], "simplified")
        for stage in ("prepare", "align", "evidence"):
            self.assertNotIn(f"[{stage}]", generated["log"])
        view = self.call(f"/api/jobs/{generated['id']}/preview")
        self.assertEqual((view["fps"], view["duration"]), (30, 3))
        self.assertEqual(view["qa"]["lead_frames"], 0)
        self.assertEqual(view["qa"]["energy"]["lag_frames"], 0)
        self.assertEqual(view["qa"]["false_open"], 0)
        self.assertTrue(view["qa"]["readback"])
        self.assertEqual(view["events"], [])
        self.assertTrue(all(v == 0 for v in view["opening"][35:40]))
        self.assertGreater(min(view["opening"][18:25]), .1)
        self.assertGreater(min(view["opening"][50:62]), .1)
        tracks = read_vmd(Path(generated["result"]["output"]))
        self.assertTrue(any(weight > 0 for _, weight in tracks["あ"]))
        self.assertTrue(all(weight == 0 for mouth in "いうえお" for _, weight in tracks[mouth]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
