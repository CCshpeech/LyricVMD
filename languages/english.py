from functools import lru_cache
import re

from . import rules, unit


@lru_cache
def dictionary():
    import cmudict
    return cmudict.dict()


def syllables(phones):
    centers = [i for i,p in enumerate(phones) if re.search(r"[012]$",p)]
    if not centers:
        raise ValueError(f"ARPABET pronunciation requires marked vowel stress: {phones!r}")
    # Place inter-vocalic consonants on the following onset, preserving
    # ordered dictionary phonemes and a single terminal consonant cluster.
    cuts = [0, *(index+1 for index in centers[:-1]), len(phones)]
    return [phones[a:b] for a,b in zip(cuts,cuts[1:])]


def spellings(word, count):
    vowels = [m.end() for m in re.finditer(r"[aeiouy]+",word)]
    if len(word) < count:
        return []
    last = 0
    parts = []
    for i in range(1,count):
        expected = len(word)*i/count
        options = range(last+1,len(word)-(count-i)+1)
        end = min(options,key=lambda k:(abs(k-expected)-.6*(k in vowels),k))
        parts.append(word[last:end])
        last = end
    return parts+[word[last:]]


def units(text, reading=None):
    known = rules("eng")
    regex = r"[a-z]+(?:['’][a-z]+)*|\d+"
    words = re.findall(regex,text.lower())
    if reading and len(words)!=1:
        words=[text.lower()]
    digits = dict(zip("0123456789",("zero","one","two","three","four","five","six","seven","eight","nine"),
                      strict=True))
    expanded = [piece for w in words for piece in ([digits[c] for c in w] if w.isascii() and w.isdecimal()
                                                  and not reading else [w])]
    output=[]
    for word in expanded:
        key=word.replace("’","'")
        if reading:
            phone_list=reading.upper().split()
        else:
            choices=dictionary().get(key)
            if not choices:
                raise ValueError(f"No CMUdict pronunciation for {word!r}; use ARPABET override")
            phone_list=choices[0]
        chunks=syllables(phone_list)
        letters="".join(c for c in key if "a"<=c<="z")
        writing=spellings(letters,len(chunks))
        if not writing:
            # An explicit reading may expand a symbol into several syllables.
            writing=[next(p for p in chunk if p[-1:].isdigit()).rstrip("012").lower() for chunk in chunks]
        for idx,(chunk,spelling) in enumerate(zip(chunks,writing,strict=True)):
            v=next(i for i,p in enumerate(chunk) if p[-1:].isdigit())
            target,stress=chunk[v][:-1],chunk[v][-1]
            if stress=="0":
                target=known["weak_final_alias"].get(target,target)
            phone=chunk[v][:-1].lower()
            if target=="AX":
                phone="ax"
            model_phones=[p.lower() for p in chunk[:v]]+[phone]+[p.lower() for p in chunk[v+1:]]
            output.append(unit(word, " ".join(chunk), phones=model_phones,
                               spelling=spelling,initial=chunk[0] if v else "",final=target,
                               word=word, stress=int(stress), gain=known["stress_gain"][stress],
                               vowel_phone_index=v,
                               onset_letters=min(1,len(spelling)-1) if v else 0))
    return output
