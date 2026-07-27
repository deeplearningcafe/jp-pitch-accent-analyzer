"""
Japanese Pitch Accent Aligner Benchmark Script.

Compares Hiragana Wav2Vec2, Kanji Wav2Vec2, ESPnet, and Pydomino (ground truth).
Generates aligned mora-level wav slices and exports timing comparison reports.
"""

import os
import re
import sys
import torch
import torchaudio
import numpy as np
import parselmouth
import matplotlib.pyplot as plt
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from dotenv import load_dotenv
import pyopenjtalk
import pykakasi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from pitch_accent_analyzer.analyzer.predictor import AccentPredictor

try:
    import pydomino
except ImportError:
    pydomino = None

try:
    import reazonspeech.espnet.asr as espnet_asr
    from reazonspeech.espnet.asr.ctc import ctc_decode, get_timings
except ImportError:
    espnet_asr = None

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

torch.manual_seed(46)
np.random.seed(46)


def to_hiragana(text: str) -> str:
    """
    Converts mixed Kanji-Kana text to Hiragana using pykakasi.

    Args:
        text (str): Input text containing Kanji/Kana.

    Returns:
        str: Standardized Hiragana string.
    """
    kks = pykakasi.kakasi()
    result = kks.convert(text)
    return "".join(item["hira"] for item in result)


def load_wav2vec2(model_path_or_name: str):
    """
    Loads a Wav2Vec2 model and processor from path or Hugging Face.

    Args:
        model_path_or_name (str): Model path or hugging face repo name.
    """
    print(f"Loading Wav2Vec2 from: {model_path_or_name}...")
    processor = Wav2Vec2Processor.from_pretrained(model_path_or_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_path_or_name)
    model.eval()
    return processor, model


def align_wav2vec2(
    waveform: torch.Tensor,
    transcript: str,
    processor: Wav2Vec2Processor,
    model: Wav2Vec2ForCTC,
    sample_rate: int = 16000,
) -> tuple[torch.Tensor, list[dict]]:
    """
    Computes forced alignment and token emissions for Wav2Vec2.

    Args:
        waveform (Tensor): Mono audio waveform.
        transcript (str): Raw Japanese text transcript.
        processor (Processor): HF processor.
        model (Model): HF Wav2Vec2 model.
        sample_rate (int): Audio sample rate.
    """
    input_values = processor(
        waveform.squeeze().numpy(),
        return_tensors="pt",
        sampling_rate=sample_rate,
    ).input_values

    with torch.no_grad():
        logits = model(input_values).logits

    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    emission = log_probs[0].exp().cpu()

    clean_text = transcript.replace(" ", "").replace("　", "")
    targets = processor.tokenizer(
        clean_text,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids
    blank_id = processor.tokenizer.pad_token_id

    alignments, scores = torchaudio.functional.forced_align(
        log_probs, targets, blank=blank_id
    )

    token_spans = torchaudio.functional.merge_tokens(alignments[0], scores[0])
    id2vocab = {val: key for key, val in processor.tokenizer.vocab.items()}

    num_frames = emission.size(0)
    ratio = waveform.size(1) / num_frames

    raw_spans = []
    for span in token_spans:
        start_time = span.start * ratio / sample_rate
        end_time = span.end * ratio / sample_rate
        char = id2vocab[int(span.token)]
        raw_spans.append(
            {
                "char": char,
                "start": start_time,
                "end": end_time,
                "score": float(span.score),
            }
        )

    return emission, raw_spans


def align_espnet(
    waveform: torch.Tensor,
    transcript: str,
    espnet_model,
    sample_rate: int = 16000,
) -> tuple[torch.Tensor, list[dict]]:
    """
    Computes CTC alignment timings and emissions for ESPnet v2 ASR.

    Args:
        waveform (Tensor): Mono audio waveform.
        transcript (str): Japanese transcript text.
        espnet_model: ESPnet ASR model.
        sample_rate (int): Audio sample rate.
    """
    if espnet_asr is None:
        raise ImportError("ESPnet is not installed.")

    samples = waveform.squeeze().numpy()
    lpz = ctc_decode(espnet_model, samples)
    emission = torch.from_numpy(lpz)

    clean_text = transcript.replace(" ", "").replace("　", "")
    raw_timings = get_timings(espnet_model, samples, clean_text)

    index_duration = len(samples) / (lpz.shape[0] + 1)
    raw_spans = []
    n_chars = len(clean_text)

    for i in range(n_chars):
        char = clean_text[i]
        start_sample = raw_timings[i]

        if i + 1 < n_chars:
            end_sample = raw_timings[i + 1]
        else:
            end_sample = len(samples)

        start_time = start_sample / sample_rate
        end_time = end_sample / sample_rate

        raw_spans.append(
            {
                "char": char,
                "start": start_time,
                "end": end_time,
                "score": 1.0,
            }
        )

    return emission, raw_spans


def align_pydomino(
    pydomino_aligner,
    waveform: torch.Tensor,
    transcript: str,
) -> list[dict]:
    """
    Computes phoneme transition events using pydomino.

    Args:
        pydomino_aligner (Aligner): Instantiated pydomino aligner.
        waveform (Tensor): Mono audio waveform.
        transcript (str): Mixed Japanese transcript.
    """
    if pydomino is None:
        raise ImportError("pydomino is not installed.")

    y = waveform.squeeze(0).numpy().astype(np.float32)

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

    raw_alignment = pydomino_aligner.align(y, phoneme_sequence, 3)

    alignment_data = []
    for start, end, ph in raw_alignment:
        alignment_data.append({"char": ph, "start": start, "end": end, "score": 1.0})

    return alignment_data


def plot_analysis(
    waveform: torch.Tensor,
    sample_rate: int,
    mora_spans: list[dict],
    pitch,
    emission: torch.Tensor = None,
    title: str = "Alignment Analysis",
    filename: str = "alignment_analysis.png",
):
    """
    Plots Spectrogram, Pitch, and Optional Emissions on an absolute timeline.

    Args:
        waveform (Tensor): Mono audio waveform.
        sample_rate (int): Audio sample rate.
        mora_spans (list): List of decomposed mora spans.
        pitch: Parselmouth pitch object.
        emission (Tensor, optional): CTC emission probabilities matrix.
        title (str): Title of the plot.
        filename (str): Output image destination.
    """
    duration = waveform.size(1) / sample_rate
    num_subplots = 2 if emission is not None else 1

    fig, axes = plt.subplots(
        num_subplots, 1, figsize=(14, 5 * num_subplots), sharex=True
    )
    if num_subplots == 1:
        axes = [axes]

    if emission is not None:
        axes[0].imshow(
            emission.T,
            aspect="auto",
            origin="lower",
            extent=[0, duration, 0, emission.size(1)],
        )
        axes[0].set_title(f"{title} - Emissions")
        axes[0].set_ylabel("Token Classes")

    spec_ax = axes[-1]
    spec_ax.specgram(waveform[0].numpy(), Fs=sample_rate, cmap="viridis")
    spec_ax.set_title(f"{title} - Spectrogram & Pitch")
    spec_ax.set_ylabel("Frequency [Hz]")
    spec_ax.set_xlabel("Time [seconds]")
    spec_ax.set_ylim(0, 1200)

    pitch_times = pitch.xs()
    pitch_values = pitch.selected_array["frequency"]
    pitch_values[pitch_values == 0] = np.nan

    spec_ax.plot(
        pitch_times,
        pitch_values,
        color="cyan",
        linewidth=2.5,
        label="F0 Pitch",
    )

    for mora in mora_spans:
        t0, t1 = mora["start"], mora["end"]
        char = mora["char"]

        if emission is not None:
            axes[0].axvspan(
                t0, t1, facecolor="white", alpha=0.15, edgecolor="red", linestyle="--"
            )
            axes[0].text(
                (t0 + t1) / 2,
                emission.size(1) * 0.9,
                char,
                color="white",
                fontsize=12,
                ha="center",
                fontweight="bold",
            )

        spec_ax.axvspan(
            t0, t1, facecolor="white", alpha=0.15, edgecolor="red", linestyle="--"
        )
        spec_ax.text(
            (t0 + t1) / 2,
            1000,
            char,
            color="white",
            fontsize=12,
            ha="center",
            fontweight="bold",
        )

    spec_ax.legend(loc="upper right")
    fig.tight_layout()
    plt.savefig(filename)
    plt.close(fig)


def sanitize_transcription(text: str) -> str:
    """
    Sanitizes Japanese text to make it safe for filesystem directory names.

    Args:
        text (str): Transcript string to sanitize.
    """
    clean = re.sub(r'[\\/*?:"<>| \t\n\r]', "", text)
    if not clean:
        clean = "unknown_transcript"
    return clean


def export_mora_audio(
    waveform: torch.Tensor,
    sample_rate: int,
    mora_spans: list[dict],
    output_dir: str,
):
    """
    Slices the waveform based on timestamps and exports to WAV files.

    Args:
        waveform (Tensor): Audio waveform.
        sample_rate (int): Sample rate of output slice.
        mora_spans (list): Decomposed mora segments.
        output_dir (str): Subdirectory path for specific model.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Exporting WAV slices to: {output_dir}")

    for i, mora in enumerate(mora_spans):
        start_sample = int(mora["start"] * sample_rate)
        end_sample = int(mora["end"] * sample_rate)
        segment = waveform[:, start_sample:end_sample]

        safe_char = re.sub(r'[\\/*?:"<>| \t\n\r\[\]。、]', "", mora["char"])
        if not safe_char:
            safe_char = "EMPTY"

        filename = f"{i:02d}_{safe_char}.wav"
        filepath = os.path.join(output_dir, filename)

        if segment.size(1) > 0:
            torchaudio.save(filepath, segment, sample_rate)


def generate_timing_report(
    model_mora_spans: dict[str, list[dict]],
    output_dir: str,
    original_text: str,
):
    """
    Computes absolute temporal differences against Pydomino and saves a report.

    Args:
        model_mora_spans (dict): Dictionary mapping model names to mora lists.
        output_dir (str): Destination parent directory.
        original_text (str): Mixed Kanji transcription of the sentence.
    """
    pydomino_spans = model_mora_spans["Pydomino"]
    num_moras = len(pydomino_spans)

    report_lines = []
    report_lines.append("=" * 79)
    report_lines.append("MORA TIMESTAMP BENCHMARK REPORT (vs Pydomino GT)")
    report_lines.append(f"Original Text: {original_text}")
    report_lines.append("=" * 79)
    report_lines.append("")

    for model_name, spans in model_mora_spans.items():
        if model_name == "Pydomino":
            continue

        report_lines.append(f"Model: {model_name}")
        report_lines.append("-" * 79)
        header = (
            f"{'Index':<5} | {'Mora':<6} | "
            f"{'Gt Start':<8} | {'Gt End':<8} | "
            f"{'Pred Start':<10} | {'Pred End':<8} | "
            f"{'Diff Start':<10} | {'Diff End':<8}"
        )
        report_lines.append(header)
        report_lines.append("-" * 79)

        if len(spans) != num_moras:
            report_lines.append(
                f"[Warning] Mora count mismatch! "
                f"Pydomino: {num_moras}, {model_name}: {len(spans)}"
            )

        for i in range(min(num_moras, len(spans))):
            gt = pydomino_spans[i]
            pred = spans[i]

            start_diff = pred["start"] - gt["start"]
            end_diff = pred["end"] - gt["end"]

            line = (
                f"{i:<5d} | {gt['char']:<6} | "
                f"{gt['start']:<8.3f} | {gt['end']:<8.3f} | "
                f"{pred['start']:<10.3f} | {pred['end']:<8.3f} | "
                f"{start_diff:<+10.3f} | {end_diff:<+8.3f}"
            )
            report_lines.append(line)

        report_lines.append("-" * 79)
        report_lines.append("")

    report_text = "\n".join(report_lines)
    print(report_text)

    report_path = os.path.join(output_dir, "benchmark_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\nReport successfully saved to: {report_path}")


def run_benchmark(
    audio_path: str,
    transcript: str,
    pydomino_model_path: str,
    hiragana_w2v_path: str,
    kanji_w2v_path: str,
    tdmelodic_path: str,
):
    """
    Loads models, generates alignments, saves audio, and prints reports.

    Args:
        audio_path (str): Target reference WAV file path.
        transcript (str): Source mixed transcription.
        pydomino_model_path (str): Path to pydomino ONNX model checkpoint.
        hiragana_w2v_path (str): Path to Hiragana Wav2Vec2.
        kanji_w2v_path (str): Path to standard Japanese Wav2Vec2.
        tdmelodic_path (str): Path to local UniDic-tdmelodic directory.
    """
    print("\n" + "=" * 60)
    print("STARTING ALIGNMENT BENCHMARK")
    print("=" * 60)

    predictor = AccentPredictor(local_dic_dir=tdmelodic_path)

    waveform, sample_rate = torchaudio.load(audio_path)
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        waveform = resampler(waveform)
        sample_rate = 16000

    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    sound = parselmouth.Sound(audio_path)
    pitch = sound.to_pitch(pitch_floor=75.0, pitch_ceiling=1000.0)

    clean_text = transcript.replace(" ", "").replace("　", "")
    sanitized_dir = sanitize_transcription(clean_text)
    base_output_dir = os.path.join("output_mora", sanitized_dir)
    os.makedirs(base_output_dir, exist_ok=True)

    model_mora_spans = {}

    # --- MODEL 1: Pydomino (Ground Truth) ---
    print("\n>>> Running Pydomino Alignment...")
    if pydomino is None:
        print("[Warning] pydomino is not installed! Skipping Ground Truth.")
    else:
        pydomino_aligner = pydomino.Aligner(pydomino_model_path)
        raw_pydomino = align_pydomino(pydomino_aligner, waveform, clean_text)
        pydomino_spans = predictor.decompose_to_mora_spans(clean_text, raw_pydomino)
        model_mora_spans["Pydomino"] = pydomino_spans
        pyd_dir = os.path.join(base_output_dir, "pydomino")
        export_mora_audio(waveform, sample_rate, pydomino_spans, pyd_dir)
        plot_analysis(
            waveform,
            sample_rate,
            pydomino_spans,
            pitch,
            title="Pydomino (Ground Truth)",
            filename=os.path.join(pyd_dir, "alignment_pydomino.png"),
        )

    # --- MODEL 2: Hiragana Wav2Vec2 ---
    print("\n>>> Running Hiragana Wav2Vec2 Alignment...")
    try:
        hira_text = to_hiragana(clean_text)
        print(f"Hiragana text: {hira_text}")
        hira_proc, hira_model = load_wav2vec2(hiragana_w2v_path)
        hira_emission, raw_hira_spans = align_wav2vec2(
            waveform, hira_text, hira_proc, hira_model, sample_rate
        )
        hira_spans = predictor.decompose_to_mora_spans(hira_text, raw_hira_spans)
        model_mora_spans["Hiragana Wav2Vec2"] = hira_spans
        hira_dir = os.path.join(base_output_dir, "hiragana_wav2vec")
        export_mora_audio(waveform, sample_rate, hira_spans, hira_dir)
        plot_analysis(
            waveform,
            sample_rate,
            hira_spans,
            pitch,
            emission=hira_emission,
            title="Hiragana Wav2Vec2",
            filename=os.path.join(hira_dir, "alignment_hiragana_w2v.png"),
        )
    except Exception as e:
        print(f"[Error] Hiragana Wav2Vec2 failed: {e}")

    # --- MODEL 3: Kanji Wav2Vec2 ---
    print("\n>>> Running Kanji Wav2Vec2 Alignment...")
    try:
        kanji_proc, kanji_model = load_wav2vec2(kanji_w2v_path)
        kanji_emission, raw_kanji_spans = align_wav2vec2(
            waveform, clean_text, kanji_proc, kanji_model, sample_rate
        )
        kanji_spans = predictor.decompose_to_mora_spans(clean_text, raw_kanji_spans)
        model_mora_spans["Kanji Wav2Vec2"] = kanji_spans
        kanji_dir = os.path.join(base_output_dir, "kanji_wav2vec")
        export_mora_audio(waveform, sample_rate, kanji_spans, kanji_dir)
        plot_analysis(
            waveform,
            sample_rate,
            kanji_spans,
            pitch,
            emission=kanji_emission,
            title="Kanji Wav2Vec2",
            filename=os.path.join(kanji_dir, "alignment_kanji_w2v.png"),
        )
    except Exception as e:
        print(f"[Error] Kanji Wav2Vec2 failed: {e}")

    # --- MODEL 4: ESPnet v2 ---
    print("\n>>> Running ESPnet v2 Alignment...")
    if espnet_asr is None:
        print("[Warning] espnet is not installed! Skipping ESPnet.")
    else:
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Loading ESPnet on device: {device}...")
            espnet_model = espnet_asr.load_model(device=device)
            esp_emission, raw_esp_spans = align_espnet(
                waveform, clean_text, espnet_model, sample_rate
            )
            esp_spans = predictor.decompose_to_mora_spans(clean_text, raw_esp_spans)
            model_mora_spans["ESPnet v2"] = esp_spans
            esp_dir = os.path.join(base_output_dir, "espnet")
            export_mora_audio(waveform, sample_rate, esp_spans, esp_dir)
            plot_analysis(
                waveform,
                sample_rate,
                esp_spans,
                pitch,
                emission=esp_emission,
                title="ESPnet v2 ASR",
                filename=os.path.join(esp_dir, "alignment_espnet.png"),
            )
        except Exception as e:
            print(f"[Error] ESPnet failed: {e}")

    # Generate timing reports if Ground Truth (Pydomino) is available
    if "Pydomino" in model_mora_spans:
        generate_timing_report(model_mora_spans, base_output_dir, clean_text)
    else:
        print("\n[Warning] Report not generated as Pydomino was skipped.")


if __name__ == "__main__":
    load_dotenv()

    # Configure fallback paths
    PYDOMINO_PATH = os.getenv(
        "PYDOMINO_MODEL_PATH", "checkpoints/pydomino/phoneme_transition_model.onnx"
    )
    HIRAGANA_W2V_PATH = os.getenv(
        "HIRAGANA_ALIGNER_MODEL_PATH", "models/wav2vechiragana"
    )
    KANJI_W2V_PATH = os.getenv(
        "ALIGNER_MODEL_PATH", "reazon-research/japanese-wav2vec2-large-rs35kh"
    )
    TDMELODIC_PATH = os.getenv("TDMELODIC_PATH", "data/tdmelodic_dic")

    # Input WAV file and Japanese transcription
    AUDIO_FILE = os.getenv(
        "TEST_AUDIO_FILE",
        "data/tmp28k3hya3_(Vocals)_6_HP-Karaoke-UVR_(Vocals)_6_HP-Karaoke-UVR.wav",
    )
    TRANSCRIPT = "イケメンしつじに興味はないし"

    run_benchmark(
        audio_path=AUDIO_FILE,
        transcript=TRANSCRIPT,
        pydomino_model_path=PYDOMINO_PATH,
        hiragana_w2v_path=HIRAGANA_W2V_PATH,
        kanji_w2v_path=KANJI_W2V_PATH,
        tdmelodic_path=TDMELODIC_PATH,
    )
