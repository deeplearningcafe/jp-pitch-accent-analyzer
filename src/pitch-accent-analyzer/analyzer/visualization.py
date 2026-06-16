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

    def plot_pitch(
        self, ref_data, user_data=None, alignment_data=None, predictions=None
    ):
        """
        Generates a comparison plot of the Reference vs User pitch.

        Args:
            ref_data (dict): Output from AudioProcessor for the Anime audio.
                             Must contain 'normalized_time', 'normalized_pitch',
                             and 'duration'.
            user_data (dict, optional): Output from AudioProcessor for User.
            alignment_data (list, optional): Output from JapaneseForcedAligner.
                                             List of {'char', 'start', 'end'}.

        Returns:
            matplotlib.figure.Figure: The generated plot object.
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        total_dur = ref_data.get("duration", 1.0)
        plot_start, plot_end = 0.0, total_dur

        # Find speech boundaries
        if alignment_data and len(alignment_data) > 0:
            first_mora_start = alignment_data[0]["start"]
            last_mora_end = alignment_data[-1]["end"]

            plot_start = max(0.0, first_mora_start - 0.15)
            plot_end = min(total_dur, last_mora_end + 0.15)

        def norm_t(t):
            if plot_end == plot_start:
                return 0
            return (t - plot_start) / (plot_end - plot_start)

        # Reference Audio (Cropped)
        mask = (ref_data["time"] >= plot_start) & (ref_data["time"] <= plot_end)
        cropped_time = ref_data["time"][mask]
        cropped_pitch = ref_data["normalized_pitch"][mask]

        norm_cropped_time = [norm_t(t) for t in cropped_time]

        ax.plot(
            norm_cropped_time,
            cropped_pitch,
            color="#1f77b4",
            linewidth=2.5,
            label="アニメ (Target)",
            alpha=0.9,
        )

        if user_data is not None:
            ax.plot(
                user_data["normalized_time"],
                user_data["normalized_pitch"],
                color="#ff7f0e",
                linewidth=2.5,
                linestyle="--",
                label="User (Recording)",
                alpha=0.9,
            )

        # Text Alignment (Overlay Hiragana)
        # We need to map absolute seconds to the 0-1 normalized X-axis.
        if alignment_data and total_dur > 0:
            max_val = np.nanmax(cropped_pitch) if len(cropped_pitch) > 0 else 5.0
            text_y = max_val + 3.0
            mora_times = []
            mora_pitches = []

            for i, segment in enumerate(alignment_data):
                char = segment["char"]

                n_start = norm_t(segment["start"])
                n_end = norm_t(segment["end"])
                n_center = (n_start + n_end) / 2

                t_mask = (ref_data["time"] >= segment["start"]) & (
                    ref_data["time"] <= segment["end"]
                )
                mora_vals = ref_data["normalized_pitch"][t_mask]

                if len(mora_vals) > 0 and not np.isnan(mora_vals).all():
                    mean_pitch = np.nanmean(mora_vals)
                    ax.hlines(
                        mean_pitch,
                        n_start,
                        n_end,
                        color="#FF4400",
                        linewidth=3.5,
                    )

                if predictions and i < len(predictions):
                    is_high = predictions[i]
                    pred_pitch = 4.0 if is_high else -4.0

                    ax.hlines(
                        pred_pitch,
                        n_start,
                        n_end,
                        color="#2ca02c",
                        linewidth=3.5,
                        label="Predicted Accent" if i == 0 else "",
                    )

                    mora_times.extend([n_start, n_end])
                    mora_pitches.extend([pred_pitch, pred_pitch])

                if 0 <= n_center <= 1:
                    ax.text(
                        n_center,
                        text_y,
                        char,
                        fontsize=15,
                        ha="center",
                        color="#333333",
                        fontweight="bold",
                    )
                    ax.axvline(x=n_start, color="gray", linestyle=":", alpha=0.4)
                    ax.axvline(x=n_end, color="gray", linestyle=":", alpha=0.4)

            # Draw step line connecting predictions
            if mora_times:
                ax.plot(
                    mora_times,
                    mora_pitches,
                    color="#2ca02c",
                    linewidth=1.5,
                    linestyle="--",
                    alpha=0.8,
                )

        ax.axhline(0, color="black", linewidth=1, alpha=0.5, linestyle="-")
        ax.set_title("Pitch Accent Comparison (Speech Segment)", fontsize=16, pad=15)
        ax.set_xlabel("Normalized Time (0% - 100% of Speech)", fontsize=12)
        ax.set_ylabel("Relative Pitch (Semitones from Mean)", fontsize=12)

        y_min = -12
        if len(cropped_pitch) > 0 and not np.isnan(cropped_pitch).all():
            y_min = min(np.nanmin(cropped_pitch), -12)

        text_y_safe = text_y if alignment_data else 5.0
        ax.set_ylim(y_min - 2, text_y_safe + 5)
        ax.legend(loc="lower right", fontsize=12)
        fig.tight_layout(pad=2.0)

        return fig
