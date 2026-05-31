import os
import tempfile
import parselmouth
import torchaudio
import torch
from pydub import AudioSegment


class AudioLoader:
    """
    Handles the ingestion of audio files for the Japanese Pitch Accent project.
    Ensures all audio is converted to WAV format for compatibility with Parselmouth
    and provides unified loading methods for different libraries.
    """

    def __init__(self, file_path):
        """
        Initialize the loader with a source file path.

        Args:
            file_path (str): Path to the input audio file (mp3, wav, m4a, etc.)
        """
        self.original_path = file_path
        self.wav_path = self._convert_to_wav(file_path)

    def _convert_to_wav(self, file_path):
        """
        Checks if file is WAV; if not, converts it using pydub and saves to a temp file.
        """
        _, ext = os.path.splitext(file_path)
        if ext.lower() == ".wav":
            return file_path

        print(f"Converting {ext} to .wav for processing...")
        try:
            audio = AudioSegment.from_file(file_path)
        except Exception as e:
            raise ValueError(f"Failed to load audio with pydub: {e}")

        # Create a temporary file with .wav suffix
        temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_wav.close()

        audio.export(temp_wav.name, format="wav")
        return temp_wav.name

    def load_parselmouth(self):
        """
        Loads the audio into a parselmouth.Sound object.
        """
        return parselmouth.Sound(self.wav_path)

    # TODO: replace with load_with_torchcodec
    def load_torchaudio(
        self,
        sampling_rate: int = None,
        mono: bool = False,
        return_original: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """
        Loads the audio using torchaudio.

        Args:
            sampling_rate (int): sampling rate to resample to.

        Returns:
            tuple: (waveform, sample_rate)
        """
        orig_waveform, orig_sr = torchaudio.load(self.wav_path)

        target_sr = sampling_rate if sampling_rate is not None else orig_sr

        waveform = orig_waveform
        if mono:
            waveform = torch.mean(orig_waveform, dim=0, keepdim=True)
        if orig_sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_sr, target_sr)
            waveform = resampler(waveform)

        if return_original:
            return orig_waveform, orig_sr, waveform, target_sr
        return waveform, target_sr
