import re
import unicodedata

from . import roman, rules, unit


def kana_runs(kana):
    katakana = "".join(chr(ord(c)+0x60) if "ぁ" <= c <= "ゖ" else c for c in kana)
    return re.findall(r"[ァ-ヺー][ァィゥェォャュョヮ]?", katakana)


def units(text, reading=None):
    import pyopenjtalk

    raw = unicodedata.normalize("NFKC", reading or text)
    kana = raw if reading else pyopenjtalk.g2p(raw, kana=True)
    chunks = kana_runs(kana)
    if not chunks:
        return []
    results = []
    last = "u"
    known = rules("jpn")
    closures = set(known["acoustic"]["closure_phones"])
    for i, mora in enumerate(chunks):
        extra = {}
        if mora == "ー":
            phones = [last]
        else:
            phones = pyopenjtalk.g2p(mora).lower().split()
        if mora == "ッ":
            upcoming = pyopenjtalk.g2p(chunks[i+1]).split() if i+1<len(chunks) else []
            extra["settle_previous"] = .30 if upcoming and upcoming[0] not in closures else None
            results.append(unit(mora, mora, phones=["cl"], spelling=(upcoming or ["t"])[0][:1],
                                final="cl", previous_hold=known["finals"][last]["hold"], **extra))
            continue
        if mora == "ン":
            results.append(unit(mora,mora,phones=["N"],spelling="n", final=last, nasal_hold=True))
            continue
        if not phones or phones[-1] not in "aiueo" or len(phones[-1]) != 1:
            raise ValueError(f"Unrecognized Japanese mora {mora!r} in {kana!r}")
        vowel = phones[-1]
        first = phones[0] if len(phones)>1 else ""
        results.append(unit(mora,mora,phones=phones,
                            spelling=roman(mora,"jpn") if mora!="ー" else vowel,
                            initial=first, final=vowel))
        last = vowel
    return results
