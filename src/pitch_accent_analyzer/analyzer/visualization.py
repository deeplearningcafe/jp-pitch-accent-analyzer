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
