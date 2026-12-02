"""Optional independent grapheme timing with TorchAudio 2.5.1 MMS_FA."""

import numpy as np
import os

from sofa_backend import dictionary_key


class Mms:
    rate = 16000

    def __init__(self, device):
        import torch
        import torchaudio

        self.torch = torch
        bundle = torchaudio.pipelines.MMS_FA
        model_dir = os.environ.get("LYRICVMD_MMS_DIR")
        if not model_dir and os.environ.get("LYRICVMD_OFFLINE"):
            raise ValueError("Mixed-language alignment requires a local MMS_FA model")
        options = {"model_dir": model_dir, "weights_only": True} if model_dir else None
        self.model = bundle.get_model(with_star=False, dl_kwargs=options).to(device).eval()
        self.tokenize = bundle.get_tokenizer()
        self.force = bundle.get_aligner()
        self.device = device

    def align(self, audio, begin, end, tokens):
        # uroman's Mandarin spelling omits tones. A token may override spelling
        # when aligning an explicit sung foreign-language pronunciation.
        words = [row.get("mms_spelling") or dictionary_key(row["pinyin"]) for row in tokens]
        ids = self.tokenize(words)
        start_sample, end_sample = round(begin * self.rate), round(end * self.rate)
        waveform = audio[start_sample:end_sample]
        if len(waveform) < 400:
            raise ValueError("MMS window is shorter than one feature hop")
        # MMS wav2vec2 features start every 320 samples. Keep a second of
        # context on either side of each central 12-second block.
        hop = 320
        context = 50 * hop
        step = 600 * hop
        blocks = []
        with self.torch.inference_mode():
            for first in range(0, len(waveform), step):
                past = min(first+step, len(waveform))
                lo, hi = max(0, first-context), min(len(waveform), past+context)
                if past-first < 400 and first:
                    break
                wav = self.torch.from_numpy(waveform[lo:hi]).unsqueeze(0)
                scores, _ = self.model(wav.to(self.device))
                blocks.append(scores[:, (first-lo)//hop:(past-lo)//hop])
            scores = self.torch.cat(blocks, dim=1)
            aligned = self.force(scores[0], ids)
        period = hop / self.rate
        offset = start_sample / self.rate
        return [
            {
                "start": offset + word[0].start * period,
                "end": offset + word[-1].end * period,
                "mean_score": float(np.mean([span.score for span in word])),
                "letters": [
                    {"text": letter, "start_sec": offset + span.start * period,
                     "end_sec": offset + span.end * period}
                    for letter, span in zip(spelling, word, strict=True)
                ],
            }
            for spelling, word in zip(words, aligned, strict=True)
        ]
