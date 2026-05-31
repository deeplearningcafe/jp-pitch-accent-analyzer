import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import numpy as np


class JapaneseForcedAligner:
    def __init__(self, model_path: str):
        # model_id = "vumichien/wav2vec2-large-xlsr-japanese-hiragana"
        print(f"Loading model from: {model_path}...")
        self.processor = Wav2Vec2Processor.from_pretrained(model_path)
        self.model = Wav2Vec2ForCTC.from_pretrained(
            model_path,
        )
        self.model.eval()

    def align(self, audio_data, transcript_kana, filter_padding: bool = True):
        """
        Aligns audio to a Hiragana transcript using CTC Forced Alignment.

        Args:
            audio_data (tuple): A tuple containing (waveform, sample_rate)
                                typically loaded via torchaudio.
            transcript_kana (str): The transcript in HIRAGANA.
        """
        waveform, sample_rate = audio_data

        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Get Logits (Frame-wise probabilities)
        input_values = self.processor(
            waveform.squeeze().numpy(), return_tensors="pt", sampling_rate=16000
        ).input_values

        with torch.no_grad():
            logits = self.model(input_values).logits

        # torchaudio.functional.forced_align expects log probabilities
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

        clean_transcript = transcript_kana.replace(" ", "").replace("　", "")

        # add_special_tokens=False ensures we don't add <s> or </s>
        targets = self.processor.tokenizer(
            clean_transcript, add_special_tokens=False, return_tensors="pt"
        ).input_ids

        blank_id = self.processor.tokenizer.pad_token_id

        # Computes the optimal alignment path using the Viterbi algorithm
        alignments, scores = torchaudio.functional.forced_align(
            log_probs, targets, blank=blank_id
        )

        alignments = alignments[0]
        scores = scores[0].exp()

        # Groups repeated tokens into a single span with start/end frames
        token_spans = torchaudio.functional.merge_tokens(alignments, scores)

        target_tokens = self.processor.tokenizer.convert_ids_to_tokens(
            targets[0].tolist()
        )
        mapped_chars = []
        text_idx = 0

        for token in target_tokens:
            clean_tok = token.replace(" ", "").replace(" ", "")

            if clean_tok == "[UNK]":
                # If the model lost the character (like 'お'), grab it from the transcript
                if text_idx < len(clean_transcript):
                    mapped_chars.append(clean_transcript[text_idx])
                    text_idx += 1
                else:
                    mapped_chars.append("")
            elif clean_tok:
                mapped_chars.append(clean_tok)
                idx = clean_transcript.find(clean_tok, text_idx)
                if idx != -1:
                    text_idx = idx + len(clean_tok)
                else:
                    text_idx += len(clean_tok)
            else:
                mapped_chars.append("")

        # audio_duration = waveform.shape[1] / sample_rate
        # num_frames = logits.shape[1]
        # time_per_frame = audio_duration / num_frames
        ratio = self.model.config.inputs_to_logits_ratio
        time_per_frame = ratio / 16000

        result = []
        for i, span in enumerate(token_spans):
            if i < len(mapped_chars):
                char = mapped_chars[i]
            else:
                continue

            start_time = span.start * time_per_frame
            end_time = span.end * time_per_frame

            result.append(
                {
                    "char": char,
                    "start": start_time,
                    "end": end_time,
                    "score": span.score,
                }
            )

        if filter_padding:
            result = [item for item in result if item["char"] not in ["[PAD]", "[UNK]"]]

        # Japanese Pitch Accent is Mora-based. "ち" and "ょ" must be grouped.
        small_kana = ["ゃ", "ゅ", "ょ", "ぁ", "ぃ", "ぅ", "ぇ", "ぉ"]
        mora_result = []

        for item in result:
            char = item["char"]
            # If current char is a small kana and we have a previous char
            if char in small_kana and mora_result:
                # Append to the previous character to form a single Mora
                mora_result[-1]["char"] += char
                # Extend the end time of the previous character
                mora_result[-1]["end"] = item["end"]
            else:
                mora_result.append(item)

        return mora_result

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
