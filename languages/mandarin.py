import re

from . import unit


def units(text, reading=None):
    from pypinyin import lazy_pinyin, Style

    chars = re.findall(r"[\u3400-\u9fff0-9]", text)
    literals = dict(zip("0123456789", "零一二三四五六七八九", strict=True))
    if reading:
        pronunciations = reading.split()
    else:
        pronunciations = lazy_pinyin("".join(literals.get(c,c) for c in chars),
                                     style=Style.TONE3, neutral_tone_with_five=True)
    if reading and len(chars) != len(pronunciations):
        chars = [text] + [""] * (len(pronunciations)-1)
    return [unit(char, syllable, spelling=re.sub(r"[1-5]$","",syllable).replace("ü","v").replace("u:","v"))
            for char, syllable in zip(chars, pronunciations, strict=True)]
