import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import numpy as np


class JapaneseForcedAligner:
    def __init__(self, model_path: str, device="cpu"):
        # model_id = "vumichien/wav2vec2-large-xlsr-japanese-hiragana"
        print(f"Loading model from: {model_path}...")
        self.processor = Wav2Vec2Processor.from_pretrained(model_path)
        self.model = Wav2Vec2ForCTC.from_pretrained(
            model_path,
        )
        self.model.eval().to(device)

    def align(
        self,
        audio_data,
        transcript,
    ):
        """
        Aligns audio to a Hiragana transcript using CTC Forced Alignment.

        Args:
            audio_data (tuple): A tuple containing (waveform, sample_rate)
                                typically loaded via torchaudio.
            transcript (str): The transcript in kanji.
        """
        waveform, sample_rate = audio_data

        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # 1. Get Emissions (Logits)
        input_values = self.processor(
            waveform.squeeze().numpy(), return_tensors="pt", sampling_rate=16000
        ).input_values

        with torch.no_grad():
            logits = self.model(input_values).logits

        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        emission = log_probs[0].exp().cpu()  # Convert back to prob for plotting

        # 2. Prepare Targets
        targets = self.processor.tokenizer(
            transcript, add_special_tokens=False, return_tensors="pt"
        ).input_ids
        blank_id = self.processor.tokenizer.pad_token_id

        # 3. Forced Alignment
        alignments, scores = torchaudio.functional.forced_align(
            log_probs, targets, blank=blank_id
        )
        print(alignments)
        print(scores)

        # 4. Merge Tokens (Token-level alignments)
        token_spans = torchaudio.functional.merge_tokens(alignments[0], scores[0])
        id2vocab = {value: key for key, value in self.processor.tokenizer.vocab.items()}

        # TODO: check if tokenization removes char
        target_tokens = self.processor.tokenizer.convert_ids_to_tokens(
            targets[0].tolist()
        )

        num_frames = emission.size(0)
        ratio = waveform.size(1) / num_frames
        print(ratio)

        # 5. Extract Raw Spans directly from merge_tokens
        raw_spans = []
        for i, span in enumerate(token_spans):
            start_time = span.start * ratio / sample_rate
            end_time = span.end * ratio / sample_rate
            char = id2vocab[int(span.token)]
            print(
                f"{char} with score {span.score} : Spans ({span.start}, {span.end}), In wav space ({start_time * sample_rate}:{end_time * sample_rate}), in Time ({start_time}:{end_time})"
            )

            raw_spans.append(
                {
                    "char": char,
                    "start": start_time,
                    "end": end_time,
                    "score": span.score,
                }
            )

        return raw_spans

    def _naive_alignment(self, pred_ids, time_per_frame):
        """
        Converts token IDs to timestamps.
        """
        tokens = self.processor.tokenizer.convert_ids_to_tokens(pred_ids)

        alignment = []
        last_char = None
        start_time = 0

        for i, token in enumerate(tokens):
            # Wav2Vec2 uses <pad> or | for silence/CTC blank
            if token in ["<pad>", "<s>", "</s>", "|", "[PAD]"]:
                if last_char:
                    end_time = i * time_per_frame
                    alignment.append(
                        {"char": last_char, "start": start_time, "end": end_time}
                    )
                    last_char = None
                continue

            if token != last_char:
                if last_char is not None:
                    end_time = i * time_per_frame
                    alignment.append(
                        {"char": last_char, "start": start_time, "end": end_time}
                    )

                start_time = i * time_per_frame
                last_char = token

        return alignment

    def group_into_moras(self, raw_spans: list[dict]) -> list[dict]:
        """
        Groups character-level alignment spans into mora-level spans.
        Merges small kana (ゃ, ゅ, ょ, ぁ, ぃ, ぅ, ぇ, ぉ) with the
        preceding character.
        """
        small_kana = set(
            [
                "ゃ",
                "ゅ",
                "ょ",
                "ぁ",
                "ぃ",
                "ぅ",
                "ぇ",
                "ぉ",
                "ャ",
                "ュ",
                "ョ",
                "ァ",
                "ィ",
                "ゥ",
                "ェ",
                "ォ",
            ]
        )

        mora_spans = []
        for span in raw_spans:
            char = span["char"]

            # If it's a small kana and we have a previous mora, merge them
            if char in small_kana and mora_spans:
                prev_mora = mora_spans[-1]
                prev_mora["char"] += char
                prev_mora["end"] = span["end"]
                prev_mora["score"] = (prev_mora["score"] + span["score"]) / 2.0
            else:
                mora_spans.append(
                    {
                        "char": char,
                        "start": span["start"],
                        "end": span["end"],
                        "score": span["score"],
                    }
                )

        return mora_spans
