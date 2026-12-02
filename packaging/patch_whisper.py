"""Make PyAV optional in the pinned MIT faster-whisper wheel for the WAV-based desktop app."""
import base64
import csv
import hashlib
from pathlib import Path
import sys

site = Path(sys.argv[1])
audio = site / "faster_whisper/audio.py"
dist = site / "faster_whisper-1.2.1.dist-info"
metadata = dist / "METADATA"
source = audio.read_text(encoding="utf-8")
assert source.count("\nimport av\n") == 1, "Unexpected faster-whisper audio.py"
source = source.replace("\nimport av\n", "\n")
for beginning in ("    resampler = av.", "    iterator = iter(frames)", "    fifo = av."):
    assert source.count(beginning) == 1, f"Unexpected faster-whisper audio function: {beginning}"
    source = source.replace(beginning, "    import av\n\n" + beginning)
audio.write_bytes(source.encode("utf-8"))
description = metadata.read_text(encoding="utf-8")
assert description.count("Requires-Dist: av>=11\n") == 1, "Unexpected faster-whisper metadata"
description = description.replace("Requires-Dist: av>=11\n",
                                  'Provides-Extra: av\nRequires-Dist: av>=11; extra == "av"\n')
metadata.write_bytes(description.encode("utf-8"))

record = dist / "RECORD"
with record.open(encoding="utf-8", newline="") as stream:
    entries = list(csv.reader(stream))
updated = {path.relative_to(site).as_posix(): path.read_bytes() for path in (audio, metadata)}
with record.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    for filename, digest, size in entries:
        if filename in updated:
            data = updated[filename]
            digest = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            size = str(len(data))
        writer.writerow((filename, digest, size))
