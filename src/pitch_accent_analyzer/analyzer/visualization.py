import matplotlib.pyplot as plt
import numpy as np
import matplotlib_fontja

matplotlib_fontja.japanize()


class PitchVisualizer:
    """
    Manages the visualization of pitch contours and text alignment
    for Japanese Pitch Accent study.
    """

    def __init__(self):
        """
        Initializes the visualizer with default plotting styles.
        """
        try:
            plt.style.use("seaborn-v0_8-darkgrid")
        except OSError:
            plt.style.use("ggplot")

        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [
            "Noto Sans CJK JP",
            "Noto Sans JP",
            "IPAexGothic",
            "IPAGothic",
            "VL Gothic",
            "TakaoGothic",
            "Meiryo",
            "MS Gothic",
            "Hiragino Sans",
            "sans-serif",
        ]

        plt.rcParams["axes.unicode_minus"] = False

    def plot_mora_pitch(
        self,
        mora_spans: list,
        ref_mora_pitches: list,
        user_mora_pitches: list = None,
        predictions_jtalk: list = None,
        predictions_tdmelodic: list = None,
    ):
        """
        Generates an OJAD-style discrete pitch plot anchored by Moras.
        """
        fig, ax = plt.subplots(figsize=(12, 5))

        # X-axis is just the index of the mora
        x_axis = np.arange(len(mora_spans))
        mora_chars = [f"{m['char']}\n{m['kanji']}" for m in mora_spans]

        # Plot Marine Predictions
        if predictions_jtalk:
            pred_len = min(len(predictions_jtalk), len(x_axis))
            pred_y = [4.0 if p else -4.0 for p in predictions_jtalk[:pred_len]]

            ax.step(
                x_axis[:pred_len],
                pred_y,
                where="mid",
                color="#2ca02c",
                alpha=0.15,
                linewidth=15,
                label="JTalk + Marine Pitch",
            )

        # tdmelodic Predictions
        if predictions_tdmelodic:
            pred_len = min(len(predictions_tdmelodic), len(x_axis))
            pred_y = [5.0 if p else -5.0 for p in predictions_tdmelodic[:pred_len]]

            ax.step(
                x_axis[:pred_len],
                pred_y,
                where="mid",
                color="#9467bd",
                alpha=0.15,
                linewidth=15,
                label="tdmelodic Pitch",
            )

        # 2. Plot Reference Audio
        # Interpolate NaNs just for the visual connecting line, but
        # keep the markers strictly on the real data points.
        ref_clean = np.array(ref_mora_pitches)
        valid_ref = ~np.isnan(ref_clean)

        if valid_ref.any():
            ax.plot(
                x_axis[valid_ref],
                ref_clean[valid_ref],
                color="#1f77b4",
                marker="o",
                markersize=10,
                linewidth=2.5,
                label="アニメ (Target)",
            )

        # 3. Plot User Audio
        if user_mora_pitches:
            user_clean = np.array(user_mora_pitches)
            valid_user = ~np.isnan(user_clean)

            if valid_user.any():
                ax.plot(
                    x_axis[valid_user],
                    user_clean[valid_user],
                    color="#ff7f0e",
                    marker="o",
                    markersize=10,
                    linestyle="--",
                    linewidth=2.5,
                    label="User (Recording)",
                )

        ax.axhline(0, color="black", linewidth=1, alpha=0.5)

        # Set X-axis to show the Mora characters directly
        ax.set_xticks(x_axis)
        ax.set_xticklabels(mora_chars, fontsize=16, fontweight="bold")

        ax.set_title("Mora-Synchronous Pitch Accent Comparison", fontsize=16)
        ax.set_xlabel("Syllables (Moras)", fontsize=12)
        ax.set_ylabel("Relative Pitch (Semitones)", fontsize=12)

        all_pitches = [p for p in ref_mora_pitches if not np.isnan(p)]
        if user_mora_pitches:
            all_pitches += [p for p in user_mora_pitches if not np.isnan(p)]

        if all_pitches:
            y_min, y_max = min(all_pitches), max(all_pitches)
            ax.set_ylim(min(-6, y_min - 3), max(6, y_max + 3))

        ax.legend(loc="lower right", fontsize=12)
        fig.tight_layout()

        return fig

    def plot_spectrogram_with_pitch(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        pitch_times: np.ndarray,
        pitch_values: np.ndarray,
        mora_spans: list,
    ):
        """
        Plots a high-resolution spectrogram of the waveform, overlays
        un-smoothed raw absolute pitch (Hz), and marks mora transitions.

        Args:
            waveform (np.ndarray): 1D array representing mono audio signal.
            sample_rate (int): Sample rate of the audio.
            pitch_times (np.ndarray): Timing axis of extracted pitch points.
            pitch_values (np.ndarray): Extracted pitch frequency values in Hz.
            mora_spans (list[dict]): Mora timing boundary definitions.
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        # Render background spectrogram up to 1.2kHz for speech clarity
        ax.specgram(waveform, Fs=sample_rate, cmap="viridis")
        ax.set_ylim(0, 1200)
        ax.set_title("Spectrogram & F0 Pitch Contour (Hz)", fontsize=16)
        ax.set_ylabel("Frequency [Hz]", fontsize=12)
        ax.set_xlabel("Time [seconds]", fontsize=12)

        # raw absolute pitch
        valid_pitch = np.copy(pitch_values)
        valid_pitch[valid_pitch == 0] = np.nan
        ax.plot(
            pitch_times,
            valid_pitch,
            color="cyan",
            linewidth=2.5,
            label="F0 Pitch (Un-smoothed)",
        )

        for mora in mora_spans:
            t0, t1 = mora["start"], mora["end"]
            char = mora["char"]

            ax.axvspan(
                t0,
                t1,
                facecolor="white",
                alpha=0.15,
                edgecolor="red",
                linestyle="--",
            )
            ax.text(
                (t0 + t1) / 2,
                1000,
                char,
                color="white",
                fontsize=14,
                ha="center",
                fontweight="bold",
            )

        ax.legend(loc="upper right")
        fig.tight_layout()
        return fig

    def plot_selected_mora_pitch(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        pitch_times: np.ndarray,
        pitch_values: np.ndarray,
        selected_spans: list,
    ):
        """
        Renders a localized zoomed spectrogram plot containing only the
        user-selected set of moras.

        Args:
            waveform (np.ndarray): Full mono audio signal.
            sample_rate (int): Sampling frequency.
            pitch_times (np.ndarray): Timing axis of extracted pitch.
            pitch_values (np.ndarray): Pitch points in Hz.
            selected_spans (list[dict]): Extracted subsets of mora timings.
        """
        if not selected_spans:
            return None

        sorted_spans = sorted(selected_spans, key=lambda x: x["start"])
        t_start = sorted_spans[0]["start"]
        t_end = sorted_spans[-1]["end"]

        start_idx = int(t_start * sample_rate)
        end_idx = int(t_end * sample_rate)
        cropped_wave = waveform[start_idx:end_idx]

        if len(cropped_wave) == 0:
            return None

        pitch_mask = (pitch_times >= t_start) & (pitch_times <= t_end)
        cropped_pitch_times = pitch_times[pitch_mask] - t_start
        cropped_pitch_values = pitch_values[pitch_mask]

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.specgram(cropped_wave, Fs=sample_rate, cmap="viridis")
        ax.set_ylim(0, 1200)

        valid_pitch = np.copy(cropped_pitch_values)
        valid_pitch[valid_pitch == 0] = np.nan
        ax.plot(
            cropped_pitch_times,
            valid_pitch,
            color="cyan",
            linewidth=3,
            label="F0 Pitch",
        )

        for span in sorted_spans:
            loc_start = span["start"] - t_start
            loc_end = span["end"] - t_start
            char = span["char"]

            ax.axvspan(
                loc_start,
                loc_end,
                facecolor="white",
                alpha=0.1,
                edgecolor="red",
                linestyle="--",
            )
            ax.text(
                (loc_start + loc_end) / 2,
                1000,
                char,
                color="white",
                fontsize=14,
                ha="center",
                fontweight="bold",
            )

        ax.set_title("Selected Moras Zoomed Spectrogram", fontsize=14)
        ax.set_ylabel("Frequency [Hz]")
        ax.set_xlabel("Local Time [seconds]")
        ax.legend(loc="upper right")
        fig.tight_layout()
        return fig
