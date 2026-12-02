from functools import lru_cache
import re

from . import roman, rules, unit


INITIAL = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWEL = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
CODA = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"


@lru_cache
def engine():
    import nltk
    from mecab import MeCab
    try:
        nltk.data.find("corpora/cmudict.zip")
    except LookupError as error:
        raise RuntimeError("Install NLTK cmudict in the D-drive NLTK_DATA directory first") from error
    from g2pk2 import G2p

    class LocalG2p(G2p):
        # g2pk2's Windows default is eunjeon. Inject the tested official
        # CPython 3.11 MeCab wheel and avoid its implicit installer.
        def check_mecab(self):
            pass

        def get_mecab(self):
            return MeCab()
    return LocalG2p()


def syllable(char):
    offset=ord(char)-0xac00
    first,vowel=divmod(offset//28,21)
    return INITIAL[first], VOWEL[vowel], CODA[offset%28]


def units(text, reading=None):
    known=rules("kor")
    surface=reading if reading is not None else engine()(text)
    actual=re.findall("[가-힣]",surface)
    written=re.findall("[가-힣]",text)
    match_written=len(actual)==len(written)
    rows=[]
    for i,pron in enumerate(actual):
        raw=written[i] if match_written else pron
        onset,vowel,coda=syllable(pron)
        spelling=roman(raw,"kor") or roman(pron,"kor")
        rows.append(unit(raw,pron,spelling=spelling,initial=onset,final=vowel,
                         terminal_nasal=coda in known["terminal_nasal"],
                         terminal_close=coda in known["terminal_close"],
                         onset_letters=min(1,len(spelling)-1) if onset!="ㅇ" and spelling else 0))
    return rows
