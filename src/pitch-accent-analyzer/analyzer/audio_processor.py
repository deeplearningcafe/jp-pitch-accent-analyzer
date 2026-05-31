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

        # 3. Normalization
        semitones = self._hz_to_semitones(pitch_values)

        series = pd.Series(semitones)
        series_interp = series.interpolate(method="linear", limit_area="inside")
        smoothed = series_interp.to_numpy().copy()

        valid_mask = ~np.isnan(smoothed)
        if valid_mask.any():
            first_valid = valid_mask.argmax()
            last_valid = len(valid_mask) - valid_mask[::-1].argmax()
            segment = smoothed[first_valid:last_valid]

            if len(segment) > 5:
                # Median Filter to kill Octave Jumps (ん, み spikes)
                # Kernel size 5 represents ~50ms of audio
                segment = scipy.signal.medfilt(segment, kernel_size=5)

                win_len = min(5, len(segment))
                win_len = win_len - 1 if win_len % 2 == 0 else win_len
                if win_len > 3:
                    segment = scipy.signal.savgol_filter(
                        segment, window_length=win_len, polyorder=2
                    )

            smoothed[first_valid:last_valid] = segment

        # Time Normalization
        if len(time_axis) > 0:
            max_time = time_axis[-1]
            norm_time = time_axis / max_time if max_time > 0 else time_axis
        else:
            norm_time = time_axis

        print("[Process] Done. Pitch extracted.")
        return {
            "time": time_axis,
            "normalized_time": norm_time,
            "original_pitch": pitch_values,
            "normalized_pitch": smoothed,
            "duration": sound.get_total_duration(),
        }


if __name__ == "__main__":
    processor = AudioProcessor()

    data = processor.extract_pitch_data("ref_sample2.wav")
    print(f"Extracted {len(data['time'])} frames.")
