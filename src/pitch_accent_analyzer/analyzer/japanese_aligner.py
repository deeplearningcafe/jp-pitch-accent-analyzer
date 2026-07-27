import torch
import torchaudio
import numpy as np

try:
    import pydomino
except ImportError:
    pydomino = None

import pyopenjtalk


class JapaneseForcedAligner:
    """
    Handles temporal alignment of Japanese audio to Hiragana transcripts.
    Supports both Wav2Vec2 CTC spikes and pydomino ONNX transition-event alignments.
    """

    def __init__(self, model_path: str, device="cpu"):
        """
        Initializes the aligner. Detects model format dynamically.
        """
        self.model_path = model_path
        self.device = device
        self.is_pydomino = False
        self.sample_rate = 16000

        if model_path and model_path.endswith(".onnx"):
            if pydomino is None:
                raise ImportError(
                    "The 'pydomino' library is required to load an ONNX "
                    "alignment model, but it is not installed."
                )
            print(f"Loading pydomino ONNX model from: {model_path}...")
            self.pydomino_aligner = pydomino.Aligner(model_path)
            self.is_pydomino = True
        else:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

            print(f"Loading Wav2Vec2 model from: {model_path}...")
            self.processor = Wav2Vec2Processor.from_pretrained(model_path)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_path)
            self.model.eval().to(device)

    def align(self, audio_data, transcript):
        """
        Aligns audio to a transcript. Automatically delegates based on model.

        Args:
            audio_data (tuple): (waveform_tensor, sample_rate)
            transcript (str): Original Kanji/mixed transcript.
        """
        waveform, sample_rate = audio_data

        if sample_rate != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.sample_rate)
            waveform = resampler(waveform)
            sample_rate = self.sample_rate

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        clean_transcript = transcript.replace(" ", "").replace("　", "")

        if self.is_pydomino:
            return self._align_pydomino(waveform, clean_transcript)

        return self._align_wav2vec2(waveform, clean_transcript)

    def _align_pydomino(self, waveform, transcript):
        """
        Internal aligner for the pydomino transition-event model.
        """
        y = waveform.squeeze(0).numpy().astype(np.float32)

        # Retrieve standard 39 JEIDA phonetic tokens from text
        valid_phonemes = {
            "pau",
            "ry",
            "r",
            "my",
            "m",
            "ny",
            "n",
            "j",
            "z",
            "by",
            "b",
            "dy",
            "d",
            "gy",
            "g",
            "ky",
            "k",
            "ch",
            "ts",
            "sh",
            "s",
            "hy",
            "h",
            "v",
            "f",
            "py",
            "p",
            "t",
            "y",
            "w",
            "N",
            "a",
            "i",
            "u",
            "e",
            "o",
            "I",
            "U",
            "cl",
        }
        raw_ph = pyopenjtalk.g2p(transcript).split()
        phonemes = [p for p in raw_ph if p in valid_phonemes]
        phoneme_sequence = "pau " + " ".join(phonemes) + " pau"

        print(f"[pydomino] Aligning sequence: {phoneme_sequence}")

        #  minimum frame allocation of 3 (30ms) for Viterbi stability
        raw_alignment = self.pydomino_aligner.align(y, phoneme_sequence, 3)

        alignment_data = []
        for start, end, ph in raw_alignment:
            alignment_data.append(
                {"char": ph, "start": start, "end": end, "score": 1.0}
            )

        return alignment_data

    def _align_wav2vec2(self, waveform, transcript):
        """
        Original Hugging Face Wav2Vec2 forced alignment.
        """
        # 1. Get Emissions (Logits)
        input_values = self.processor(
            waveform.squeeze().numpy(),
            return_tensors="pt",
            sampling_rate=self.sample_rate,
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
            start_time = span.start * ratio / self.sample_rate
            end_time = span.end * ratio / self.sample_rate
            char = id2vocab[int(span.token)]
            print(
                f"{char} with score {span.score} : Spans ({span.start}, {span.end}), In wav space ({start_time * self.sample_rate}:{end_time * self.sample_rate}), in Time ({start_time}:{end_time})"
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

    # TODO: remove as logic included in decompose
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
