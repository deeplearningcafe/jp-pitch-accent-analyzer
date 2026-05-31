import os
import tempfile
import torchaudio
import torch

from silero_vad import (
    collect_chunks,
    get_speech_timestamps,
    load_silero_vad,
)
from audio_separator.separator import Separator
from .audio_loader import AudioLoader


class AudioPreprocessor:
    """
    Handles audio preprocessing by applying Voice Activity Detection (VAD)
    to remove long pauses, and Ultimate Vocal Remover (UVR) to extract
    clean vocals from noisy anime audio.
    """

    def __init__(self, uvr_model_dir: str, uvr_model_filename: str):
        """
        Initializes VAD and UVR models to avoid reloading on every call.

        Args:
            uvr_model_dir (str): Directory where the UVR model is stored.
            uvr_model_filename (str): The specific UVR model filename.
        """
        print("Loading Silero VAD model...")
        self.vad_model = load_silero_vad(onnx=True)

        print(f"Loading UVR model: {uvr_model_filename}...")
        self.separator = Separator(
            log_level=10,
            model_file_dir=uvr_model_dir,
            output_single_stem="Vocals",
            output_dir="data",
        )
        self.separator.load_model(model_filename=uvr_model_filename)

    def _apply_vad(self, audio_path: str) -> str:
        """
        Applies VAD to trim long silences and saves the result temporarily.
        """
        loader = AudioLoader(audio_path)
        orig_waveform, orig_sr, waveform, sampling_rate = loader.load_torchaudio(
            sampling_rate=16000,
            mono=True,
            return_original=True,
        )
        # silero vad requires no channels
        waveform = waveform.squeeze(0)

        # speech_pad_ms=30 provides <50ms padding for Praat
        timestamps_16k = get_speech_timestamps(
            waveform,
            self.vad_model,
            sampling_rate=16000,
            speech_pad_ms=50,
            min_silence_duration_ms=100,
        )

        if not timestamps_16k:
            print("No speech detected by VAD. Returning original audio.")
            return audio_path

        vad_waveform = collect_chunks(
            timestamps_16k, torch.mean(waveform, dim=0, keepdim=True).squeeze(0)
        )

        temp_fd, temp_path = tempfile.mkstemp(suffix="_vad.wav")
        os.close(temp_fd)

        # save with original SR, because it gets upsampled?
        torchaudio.save(temp_path, vad_waveform, orig_sr)
        return temp_path

    def _extract_vocals(self, audio_path: str) -> str:
        """
        Extracts only the vocal stem from the audio file using UVR.
        """
        output_files = self.separator.separate(audio_path)

        if not output_files:
            raise RuntimeError("UVR separation failed to return files.")

        vocal_filename = output_files[0]
        vocal_path = os.path.join(self.separator.output_dir, vocal_filename)

        return vocal_path

    def preprocess(self, audio_path: str, include_vad: bool = False) -> str:
        """
        Main pipeline: Applies VAD then extracts vocals.

        Args:
            audio_path (str): Path to the original audio file.

        Returns:
            str: Path to the processed clean vocal audio file.
        """
        print(f"[Preprocess] 1. Extracting vocals from: {audio_path}")
        loader = AudioLoader(audio_path)
        # it seems to work only with wav files
        vocal_path = self._extract_vocals(loader.wav_path)

        final_path = vocal_path
        if include_vad:
            print(f"[Preprocess] 2. Applying VAD to: {vocal_path}")
            # the output is 16K SR so quality is low
            final_path = self._apply_vad(vocal_path)

        print(f"[Preprocess] Done. Clean vocals saved at: {vocal_path}")
        return final_path
