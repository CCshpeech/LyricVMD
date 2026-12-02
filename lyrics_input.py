"""Plain, LRC, enhanced LRC and user-provided plain-text YRC readers."""

import re
import unicodedata

from languages import adapter, code, rules, script, validate_units


LRC = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]")
ENHANCED = re.compile(r"<(\d+):(\d+(?:[.:]\d+)?)>")
YRC = re.compile(r"^\[(\d+),(\d+)\](.*)$")
YRC_TOKEN = re.compile(r"\((\d+),(\d+),(-?\d+)\)")
OVERRIDE = re.compile(r"\{\{([^{}|]+)\|([^{}|]+)(?:\|([^{}|]+))?\}\}")


def timestamp(match):
    return 60*int(match[1]) + float(match[2].replace(":","."))


def marked_segments(body, pattern, parse):
    marks = list(pattern.finditer(body))
    segments = []
    for i, mark in enumerate(marks):
        next_mark = marks[i+1] if i+1 < len(marks) else None
        text = body[mark.end():next_mark.start() if next_mark else len(body)].strip()
        if text:
            lo, hi = parse(mark, next_mark)
            segment={"text":text,"start_sec":lo}
            if hi is not None:
                segment["end_sec"]=hi
            segments.append(segment)
    return segments


def load_text(text):
    lines = []
    if "\x00" in text:
        raise ValueError("Supply unencrypted UTF-8 plaintext lyrics")
    shift = re.search(r"(?im)^\[offset:([+-]?\d+)\]\s*$", text)
    offset = int(shift[1]) / 1000 if shift else 0.
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        if match := YRC.fullmatch(raw):
            lo, dur, body = float(match[1])/1000,float(match[2])/1000,match[3]
            segments = marked_segments(body,YRC_TOKEN,lambda mark,_:
                                       (int(mark[1])/1000,(int(mark[1])+int(mark[2]))/1000))
            if not segments:
                raise ValueError("YRC line has no readable timed tokens")
            lines.append({"text":"".join(p["text"] for p in segments),
                          "start_sec":lo,"end_sec":lo+dur,"segments":segments})
            continue
        labels = list(LRC.finditer(raw))
        body = raw[labels[-1].end():].strip() if labels else raw
        if not body or re.fullmatch(r"\[[A-Za-z]+:.*\]",body):
            continue
        for label in labels or [None]:
            segments = marked_segments(body,ENHANCED,lambda mark,next_:
                                      (timestamp(mark)+offset,timestamp(next_)+offset if next_ else None))
            row = {"text":ENHANCED.sub("",body),"singer":"未标注"}
            if label:
                row["start_sec"] = timestamp(label)+offset
            if segments:
                if len(labels)>1:
                    raise ValueError("Enhanced LRC line may carry one line timestamp")
                row["segments"] = segments
                row.setdefault("start_sec",segments[0]["start_sec"])
                if "end_sec" in segments[-1]:
                    row["end_sec"] = segments[-1]["end_sec"]
            lines.append(row)
    if lines and all("start_sec" in row for row in lines):
        lines.sort(key=lambda row:row["start_sec"])
    return {"lines":lines}


def parts(text, main):
    cursor = 0
    for mark in OVERRIDE.finditer(text):
        yield from script_runs(text[cursor:mark.start()],main)
        yield {"text":mark[1],"reading":mark[2],"language":code(mark[3] or main)}
        cursor = mark.end()
    yield from script_runs(text[cursor:],main)


def script_runs(text, main):
    buffer = []
    lang = None
    for c in unicodedata.normalize("NFKC",text):
        owner = script(c,main)
        if owner is None:
            if buffer and (c.isspace() or c in "’'-"):
                buffer.append(c)
                continue
            if buffer:
                yield {"text":"".join(buffer).strip(),"language":lang}
                buffer = []
            lang = None
            continue
        if buffer and owner != lang:
            yield {"text":"".join(buffer).strip(),"language":lang}
            buffer = []
        lang = owner
        buffer.append(c)
    if buffer:
        yield {"text":"".join(buffer).strip(),"language":lang}


def prepare_document(document, main):
    primary = code(document.get("language",main))
    document["language"] = primary
    for number,line in enumerate(document["lines"],1):
        line.setdefault("id",f"L{number:02}")
        line_language = code(line.get("language",primary))
        if line.get("tokens"):
            expanded = []
            for row in line["tokens"]:
                lang = code(row.get("language",line_language))
                if "pinyin" in row or "viseme_final" in row:
                    expanded.append(dict(row, language=lang))
                else:
                    generated = validate_units(adapter(lang).units(row["text"],row.get("reading")),lang)
                    expanded.extend(generated)
            line["tokens"] = expanded
            continue
        source = line.get("segments") or list(parts(line["text"],line_language))
        all_tokens = []
        for seg in source:
            chunks = [seg] if "language" in seg or "reading" in seg else list(parts(seg["text"],line_language))
            tokens = []
            for part in chunks:
                lang = code(part.get("language",line_language))
                units = validate_units(adapter(lang).units(part["text"],part.get("reading")),lang)
                if "reading" in part:
                    for row in units:
                        row["written_override"] = part["text"]
                        row["pronunciation_source"] = "override"
                tokens.extend(units)
            if "start_sec" in seg and tokens:
                lo, hi = seg["start_sec"], seg.get("end_sec")
                for idx,row in enumerate(tokens):
                    row["prior"] = {"group_start_sec":lo, "group_end_sec":hi,
                                    "index":idx, "size":len(tokens)}
            all_tokens.extend(tokens)
        line["tokens"] = all_tokens
    return document


def refresh_reading(row, language):
    generated = row.get("generated_reading")
    if generated is None or generated == row.get("reading"):
        return row
    lang = code(row.get("language",language))
    units = validate_units(adapter(lang).units(row["text"],row["reading"]),lang)
    if len(units) != 1:
        raise ValueError(f"Edit the lyric segment when changing the number of units: {row['text']!r}")
    control = {k:v for k,v in row.items() if k in {"prior","written_override","word"}}
    if rules(lang).get("mms_preserve_written_spelling") and row.get("mms_spelling"):
        control["mms_spelling"] = row["mms_spelling"]
    return {**units[0], **control, "pronunciation_source":"override"}
