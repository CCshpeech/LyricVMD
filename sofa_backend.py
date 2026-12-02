"""SOFA v1.0.3 adapter. Lyrics supply the phone sequence; the model supplies times."""

import math
import inspect
import re
import sys

import numpy as np


def dictionary_key(pinyin):
    return re.sub(r"[1-5]$", "", pinyin.lower()).replace("u:", "v").replace("ü", "v")


class Sofa:
    def __init__(self, source, checkpoint, device, threads):
        sys.path.insert(0, str(source.resolve(strict=True)))
        import torch
        from modules.task.forced_alignment import LitForcedAlignmentTask
        from modules.utils.get_melspec import MelSpecExtractor

        self.dictionary = {
            key: phones.split()
            for key, phones in (
                row.split("\t", 1)
                for row in (source / "dictionary/opencpop-extension.txt")
                .read_text(encoding="utf-8-sig").splitlines()
                if row.strip()
            )
        }
        torch.set_num_threads(threads)
        # The official archive contains the optimizer as well as model tensors.
        # Load tensors and simple types only, and instantiate the upstream class.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = LitForcedAlignmentTask(**state["hyper_parameters"])
        model.load_state_dict(state["state_dict"], strict=True)
        self.model = model.to(device).eval()
        self.takes_duration = "wav_length" in inspect.signature(self.model._infer_once).parameters
        del state
        self.model.set_inference_mode("force")
        self.features = MelSpecExtractor(**model.melspec_config, device=device)
        self.run_device = device
        self.torch = torch
        self.rate = model.melspec_config["sample_rate"]
        self.scale = model.melspec_config["scale_factor"]
        self.period = model.melspec_config["hop_length"] / (self.rate * self.scale)
        self.posterior = None
        self.model.head.register_forward_hook(self._capture_posterior)

    def _capture_posterior(self, module, args, output):
        self.posterior = output[0, :, 2:].float().softmax(dim=-1).cpu().numpy()

    def mel(self, samples):
        wave = self.torch.from_numpy(samples).to(self.run_device)
        mel = self.features(wave).unsqueeze(0)
        mel = (mel - mel.mean()) / mel.std().clamp_min(1e-6)
        return mel.repeat_interleave(self.scale, dim=-1)

    def acoustic_posteriors(self, samples):
        with self.torch.inference_mode():
            mel = self.mel(samples)
            frame, _, ctc = self.model.forward(mel.transpose(1, 2))
            limit = round(len(samples) / self.rate / self.period)
            dense = frame[0, :limit].float().softmax(dim=-1).cpu().numpy()
            spikes = ctc[0, :limit].float().softmax(dim=-1).cpu().numpy()
        self.posterior = None
        return dense, spikes

    def phones(self, token):
        if token.get("phones"):
            result = token["phones"]
        else:
            key = dictionary_key(token["pinyin"])
            result = self.dictionary.get(key, self.dictionary.get(key.replace("v", "u")))
        if not result or any(p == "SP" or p not in self.model.vocab for p in result):
            raise ValueError(f"SOFA phone sequence unavailable for {token!r}")
        return result

    def align(self, samples, offset, tokens):
        if not len(samples) or not tokens:
            raise ValueError("Empty SOFA window or transcript")
        phones = ["SP"]
        indices = [-1]
        phone_groups = [self.phones(token) for token in tokens]
        for index, group in enumerate(phone_groups):
            phones.extend([*group, "SP"])
            indices.extend([*([index] * len(group)), -1])
        ids = [str(i) for i in range(len(tokens))]
        with self.torch.inference_mode():
            mel = self.mel(samples)
            decoder_args = (len(samples)/self.rate, phones, ids, np.array(indices)) if self.takes_duration else (
                phones, ids, np.array(indices))
            result = self.model._infer_once(mel, *decoder_args)
        phone_labels, phone_times, word_ids, word_times = result[:4]
        window_score = float(result[4]) if self.takes_duration else None
        if list(word_ids) != ids or list(phone_labels) != [p for g in phone_groups for p in g]:
            raise ValueError("SOFA output did not preserve the complete target phone sequence")
        words = []
        pos = 0
        for group, (lo, hi) in zip(phone_groups, word_times, strict=True):
            intervals = []
            for phone in group:
                begin, end = map(float, phone_times[pos])
                first = min(len(self.posterior) - 1, max(0, round(begin / self.period)))
                past = min(len(self.posterior), max(first + 1, round(end / self.period)))
                posterior = self.posterior[first:past, self.model.vocab[phone]]
                if not np.isfinite(posterior).all():
                    raise ValueError("Non-finite SOFA posterior")
                intervals.append({
                    "phone": phone, "start_sec": begin + offset, "end_sec": end + offset,
                    "mean_posterior": float(posterior.mean()),
                    "peak_posterior": float(posterior.max())
                })
                pos += 1
            # Acoustic support, not a calibrated probability that a boundary is correct.
            score = math.exp(np.mean([math.log(max(p["peak_posterior"], 1e-6))
                                      for p in intervals]))
            words.append({
                "start_sec": float(lo) + offset, "end_sec": float(hi) + offset,
                "confidence": score, "phones": intervals
            })
        self.posterior = None
        return words, window_score
