"""Select timetags with acoustic support and retain both forced-alignment traces."""

from collections import defaultdict
import math
import re
from statistics import median

from sofa_backend import dictionary_key


def repeated_evidence(grouped, windows):
    repeats = defaultdict(list)
    for window in windows:
        sequence = tuple(dictionary_key(t["pinyin"]) for t in grouped[window["id"]])
        repeats[sequence].append(window)
    confirmed = {}
    for group in repeats.values():
        for i, first in enumerate(group[:-1]):
            for second in group[i + 1:]:
                pairs = list(zip(first["words"], second["words"], strict=True))
                offsets = [right["start"] - left["start"] for left, right in pairs
                           if min(left["mean_score"], right["mean_score"]) >= .10]
                if len(offsets) < 5:
                    continue
                offset = median(offsets)
                if median(abs(shift - offset) for shift in offsets) > .085:
                    continue
                for j, (left, right) in enumerate(pairs):
                    error = abs(right["start"] - left["start"] - offset)
                    if error <= .105 and min(left["mean_score"], right["mean_score"]) >= .10:
                        confirmed[first["id"], j] = {"line_id": second["id"], "onset_error_sec": error}
                        confirmed[second["id"], j] = {"line_id": first["id"], "onset_error_sec": error}
    return confirmed


def refine(aligned, mms):
    fps = aligned["fps"]
    last_frame = aligned["last_frame"]
    grouped = defaultdict(list)
    for row in aligned["tokens"]:
        grouped[row["line_id"]].append(row)
    repetitions = repeated_evidence(grouped, mms)
    for window in mms:
        line = grouped[window["id"]]
        for index, (token, reference) in enumerate(zip(line, window["words"], strict=True)):
            source = {key: token[key] for key in ("start_sec", "end_sec", "confidence", "phones")}
            token["sofa"] = source
            token["mms"] = reference
            start, end, score = source["start_sec"], source["end_sec"], source["confidence"]
            m0, m1, mms_score = reference["start"], reference["end"], reference["mean_score"]
            repetition = repetitions.get((window["id"], index))
            if repetition is not None:
                token["repeat_timing_evidence"] = repetition
            agreeing = (start is not None and end - start >= .045
                        and abs(start - m0) <= .18 and start - .03 <= (m0 + m1) / 2 <= end + .07)
            supported = agreeing and ((score >= .050 and mms_score >= .10)
                                     or (score >= .095 and mms_score >= .045)
                                     or mms_score >= .28)
            using_sofa = supported or (
                start is not None and .045 <= end - start <= 3.0 and score >= .26
                and (mms_score < .10 or agreeing)
            )
            if using_sofa:
                token.update(method="SOFA (MMS checked)", low_confidence=False, issues=[])
            elif (mms_score >= .24 or repetition is not None) and m1 - m0 >= .055:
                # With acoustic evidence for the spelling but disagreement on
                # duration, retain only the supported CTC interval.
                method = "MMS_FA (repeat corroborated)" if mms_score < .24 else "MMS_FA"
                token.update(start_sec=m0, end_sec=m1,
                             confidence=mms_score, method=method, low_confidence=False,
                             issues=["SOFA_phone_boundaries_disagreed"])
                letters = reference.get("letters", [])
                if letters:
                    onset = re.match(r"^(zh|ch|sh|[bpmfdtnlgkhjqxrzcs])(?=[aeiouyv])", token["pinyin"])
                    vowel_start = letters[len(onset[0])]["start_sec"] if onset else m0
                else:
                    vowel_start = m0
                token["phones"] = [{"phone": "final_anchor", "start_sec": vowel_start,
                                    "end_sec": m1,
                                    "source": "MMS voiced spelling" if letters else "MMS syllable anchor"}]
            else:
                token.update(method="unresolved", low_confidence=True,
                             issues=[*token["issues"], "SOFA_MMS_insufficient_agreement"])
        # Prefer the next accepted onset over assigning across a syllable boundary.
        for index, token in enumerate(line[:-1]):
            following = line[index + 1]
            if (not token["low_confidence"] and not following["low_confidence"]
                    and token["end_sec"] > following["start_sec"]):
                end = following["start_sec"]
                if end - token["start_sec"] >= .045:
                    token["end_sec"] = end
                    token["phones"] = [dict(phone, end_sec=min(phone["end_sec"], end))
                                       for phone in token["phones"] if phone["start_sec"] < end]
                    token["issues"].append("trimmed_to_next_observed_onset")
                else:
                    token.update(low_confidence=True, issues=["unresolved_overlap"])
        for token in line:
            if token["start_sec"] is not None:
                token["start_frame"] = max(0, min(last_frame, round(token["start_sec"] * fps)))
                token["end_frame"] = max(0, min(last_frame, math.ceil(token["end_sec"] * fps) - 1))
    for line in aligned["lines"]:
        tokens = grouped[line["id"]]
        line.update(low_confidence_tokens=[token["token_index"] for token in tokens
                                          if token["low_confidence"]],
                    start_sec=tokens[0]["start_sec"], end_sec=tokens[-1]["end_sec"])
    aligned["aligner"] = "SOFA v1.0.3 Mandarin singing + TorchAudio 2.5.1 MMS_FA"
    aligned["confidence_method"] = (
        "SOFA: geometric mean of unmasked peak phone posteriors; MMS_FA: mean aligned letter posterior. "
        "Each token retains both signals and the decision. These scores are not calibrated boundary probabilities."
    )
    return aligned
