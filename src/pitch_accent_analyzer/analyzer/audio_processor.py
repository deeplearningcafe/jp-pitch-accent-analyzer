import parselmouth
import numpy as np
import pandas as pd
import scipy.signal


class AudioProcessor:
    """
    Handles pitch extraction and normalization for Japanese Pitch Accent comparison.
    """

    def __init__(self, pitch_floor=75.0, pitch_ceiling=1000.0):
        """
        Initialize the processor with frequency constraints.

        Args:
            pitch_floor (float): Minimum frequency (Hz) to detect.
                                 75Hz covers deep male voices.
            pitch_ceiling (float): Maximum frequency (Hz) to detect.
                                   1000Hz covers high female/anime voices
                                   600Hz seemed to be too low.
        """
        self.pitch_floor = pitch_floor
        self.pitch_ceiling = pitch_ceiling

    def _hz_to_semitones(self, frequencies):
        """
        Converts a NumPy array of frequencies (Hz) to Semitones relative
        to the mean pitch of the speaker.

        Formula: 12 * log2(freq / mean_freq)

        This aligns high/low voices to a common center (0) while preserving
        the magnitude of pitch changes (intonation).
        """
        mean_f0 = np.nanmean(frequencies)

        if mean_f0 == 0 or np.isnan(mean_f0):
            return frequencies

        semitones = np.copy(frequencies)
        valid_mask = ~np.isnan(frequencies)

        # Apply conversion
        semitones[valid_mask] = 12 * np.log2(frequencies[valid_mask] / mean_f0)

        return semitones

    def extract_pitch_data(self, sound):
        """
        Main pipeline: Extracts pitch and normalizes it from a Parselmouth Sound object.

        Args:
            sound (parselmouth.Sound): The pre-loaded sound object.

        Returns:
            dict: Contains 'time', 'original_pitch', 'normalized_pitch',
                  'normalized_time'.
        """
        pitch_obj = sound.to_pitch(
            pitch_floor=self.pitch_floor, pitch_ceiling=self.pitch_ceiling
        )

        # 0 values indicate unvoiced segments.
        pitch_values = pitch_obj.selected_array["frequency"]

        # 0 (unvoiced) to NaN so Matplotlib doesn't plot them
        pitch_values[pitch_values == 0] = np.nan

        time_axis = pitch_obj.xs()

        # Normalization
        semitones = self._hz_to_semitones(pitch_values)

        return {
            "time": time_axis,
            "normalized_pitch": semitones,
            "duration": sound.get_total_duration(),
        }

    def get_mora_pitches(self, pitch_data: dict, mora_spans: list) -> list:
        """
        Calculates the median pitch (in semitones) for each mora span.
        """
        mora_pitches = []
        for mora in mora_spans:
            start, end = mora["start"], mora["end"]

            # Create a boolean mask for the time window of this mora
            mask = (pitch_data["time"] >= start) & (pitch_data["time"] <= end)
            window_pitch = pitch_data["normalized_pitch"][mask]

            # Remove NaNs (unvoiced frames)
            voiced_pitch = window_pitch[~np.isnan(window_pitch)]

            if len(voiced_pitch) > 0:
                median_pitch = float(np.median(voiced_pitch))
            else:
                # Completely devoiced mora
                median_pitch = np.nan

            mora_pitches.append(median_pitch)

        return mora_pitches
