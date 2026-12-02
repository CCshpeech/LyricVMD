"""Language packs produce timed units. The renderer consumes their pose rules."""

from functools import lru_cache
import importlib
import json
from pathlib import Path
import unicodedata


PACKS = {"cmn":"mandarin", "jpn":"japanese", "eng":"english", "kor":"korean"}
ALIASES = {"zh":"cmn", "ja":"jpn", "en":"eng", "ko":"kor"}
LEGACY = Path(__file__).resolve().parents[1]/"language_zh.json"
SHARED = LEGACY.with_name("poses_mmd.json")


def code(language):
    normalized = ALIASES.get(language, language)
    if normalized not in PACKS:
        raise ValueError(f"Unknown lyric language: {language}")
    return normalized


@lru_cache
def rules(language):
    path = LEGACY if code(language) == "cmn" else Path(__file__).with_name(f"{code(language)}.json")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def adapter(language):
    return importlib.import_module(f".{PACKS[code(language)]}", __package__)


def script(char, main):
    cp = ord(char)
    if 0x3040 <= cp <= 0x30ff or 0xff66 <= cp <= 0xff9f:
        return "jpn"
    if 0xac00 <= cp <= 0xd7a3 or 0x1100 <= cp <= 0x11ff or 0x3130 <= cp <= 0x318f:
        return "kor"
    if "LATIN" in unicodedata.name(char, ""):
        return "eng"
    if 0x3400 <= cp <= 0x9fff or char.isdecimal():
        return main
    return None


@lru_cache
def romanizer():
    import uroman
    return uroman.Uroman()


def roman(text, language):
    from string import ascii_lowercase
    raw = romanizer().romanize_string(text, lcode=language).lower()
    return "".join(c for c in raw if c in ascii_lowercase)


def unit(text, reading, *, phones=None, spelling=None, initial="", final=None, **control):
    row = {"text":text, "pinyin":reading, "reading":reading,
           "phones":phones or [], "mms_spelling":spelling, **control}
    if final is not None:
        row.update(viseme_initial=initial, viseme_final=final)
    return row


def validate_units(rows, language):
    if not rows:
        raise ValueError("Explicit lyric segment has no pronounceable units")
    for row in rows:
        row["language"] = code(language)
        row.setdefault("generated_reading", row["reading"])
        if not row.get("mms_spelling"):
            raise ValueError(f"No alignable spelling for {row.get('text')!r}; supply a pronunciation override")
    return rows


def poses_for(languages):
    result = json.loads(SHARED.read_text(encoding="utf-8-sig"))
    custom = {}
    for language in sorted(set(languages)):
        incoming = rules(language).get("poses", {})
        for name, pose in incoming.items():
            if name in custom and custom[name] != pose:
                raise ValueError(f"Conflicting definition for shared pose {name}")
            custom[name] = pose
    return {**result, **custom}
