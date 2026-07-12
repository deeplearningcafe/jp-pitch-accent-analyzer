import gradio as gr
import os
from dotenv import load_dotenv
import torch
import numpy as np
import torchaudio

# Import custom processing classes
from .analyzer.audio_loader import AudioLoader
from .analyzer.audio_processor import AudioProcessor
from .analyzer.japanese_aligner import JapaneseForcedAligner
from .analyzer.visualization import PitchVisualizer
from .analyzer.preprocessing import AudioPreprocessor
from .analyzer.predictor import AccentPredictor

load_dotenv()
torch.manual_seed(46)
np.random.seed(46)

print("Initializing AI Models... This may take a moment.")
try:
    aligner = JapaneseForcedAligner(model_path=os.getenv("ALIGNER_MODEL_PATH"))
except Exception as e:
    print(f"Warning: Failed to load Aligner model: {e}")
    aligner = None

processor = AudioProcessor()
visualizer = PitchVisualizer()
preprocessor = AudioPreprocessor(
    uvr_model_dir=os.getenv("VOCALS_REMOVER_PATH"),
    uvr_model_filename="6_HP-Karaoke-UVR.pth",
)
predictor = AccentPredictor(local_dic_dir=os.getenv("TDMELODIC_PATH"))


def preprocess_audio_only(ref_audio):
    """
    Standalone function to run UVR and VAD for debugging and fast testing.
    """
    if not ref_audio:
        raise gr.Error("Please upload a Reference Anime Audio file.")
    print("Applying UVR and VAD... This might take a while.")
    return preprocessor.preprocess(audio_path=ref_audio, include_vad=True)


def play_and_plot_selected_moras(selected_mora_labels, cached_moras, pitch_info):
    """
    Concatenates in-RAM audio buffers of user-selected moras for playback,
    and returns a localized raw spectrogram visualization.

    Args:
        selected_mora_labels (list): Strings representing selected checkbox items.
        cached_moras (list): Segmented mora data including in-memory waveforms.
        pitch_info (dict): Waveform, sample rate, and raw absolute pitch values.
    """
    if not selected_mora_labels or not cached_moras or not pitch_info:
        return None, None

    # Retrieve matching indices from string labels
    selected_indices = []
    for label in selected_mora_labels:
        parts = label.split(":")
        if parts:
            selected_indices.append(int(parts[0]))

    # Sort indices sequentially to maintain linguistic order during playback
    selected_indices.sort()

    audio_segments = []
    selected_spans = []
    sr = cached_moras[0]["sample_rate"]

    for idx in selected_indices:
        mora = cached_moras[idx]
        audio_segments.append(mora["waveform"])
        selected_spans.append(
            {
                "char": mora["char"],
                "start": mora["start"],
                "end": mora["end"],
            }
        )

    if not audio_segments:
        return None, None

    # Fast in-memory array concatenation
    concatenated_audio = np.concatenate(audio_segments)

    # Plot raw spectrogram of selection
    fig_zoomed = visualizer.plot_selected_mora_pitch(
        waveform=pitch_info["waveform"],
        sample_rate=pitch_info["sample_rate"],
        pitch_times=pitch_info["pitch_times"],
        pitch_values=pitch_info["pitch_values"],
        selected_spans=selected_spans,
    )

    return (sr, concatenated_audio), fig_zoomed


def analyze_pitch(ref_audio, preprocessed_audio, user_audio, transcript, use_uvr):
    """
    Main logic function triggered by the UI. Computes multi-character alignments,
    mora segmentation, caches audio segments in RAM, and exports to disk.

    Args:
        ref_audio (str): Path to the reference anime audio.
        preprocessed_audio (str): Path to the preprocessed audio (optional).
        user_audio (str): Path to the user's recorded audio (optional).
        transcript (str): The target text.
        use_uvr (bool): Whether to apply heavy vocal extraction.
    """
    if not ref_audio:
        raise gr.Error("Please upload a Reference Anime Audio file.")
    if not transcript:
        raise gr.Error("Please enter the Target Text (Hiragana).")
    if aligner is None:
        raise gr.Error("Aligner model is not loaded. Check server logs.")

    try:
        if use_uvr:
            print("Applying UVR and VAD... This might take a while.")
            cleaned_ref_path = preprocessor.preprocess(
                audio_path=ref_audio,
                include_vad=True,
            )
        elif preprocessed_audio:
            print("Using already preprocessed audio.")
            cleaned_ref_path = preprocessed_audio
        else:
            cleaned_ref_path = ref_audio

        ref_loader = AudioLoader(cleaned_ref_path)

        ref_sound = ref_loader.load_parselmouth()
        ref_pitch_data = processor.extract_pitch_data(ref_sound)

        ref_wave_tuple = ref_loader.load_torchaudio(mono=True, sampling_rate=16000)
        clean_transcript = transcript.replace(" ", "").replace("　", "")
        print(f"Start aligning audio and text: {clean_transcript}")
        alignment_data = aligner.align(ref_wave_tuple, clean_transcript)

        # Decompose character spans into mora-level spans
        mora_spans = predictor.decompose_to_mora_spans(clean_transcript, alignment_data)
        ref_mora_pitches = processor.get_mora_pitches(ref_pitch_data, mora_spans)

        _, predictions_jtalk = predictor.predict_mora_pitches(clean_transcript)

        _, predictions_tdmelodic = predictor.predict_tdmelodic_pitches(clean_transcript)
        print(predictions_jtalk)
        print(predictions_tdmelodic)

        # Align predictions list length with mora_spans to handle G2P variants
        n_moras = len(mora_spans)
        if len(predictions_jtalk) < n_moras:
            predictions_jtalk.extend([False] * (n_moras - len(predictions_jtalk)))
        else:
            predictions_jtalk = predictions_jtalk[:n_moras]

        if len(predictions_tdmelodic) < n_moras:
            predictions_tdmelodic.extend(
                [False] * (n_moras - len(predictions_tdmelodic))
            )
        else:
            predictions_tdmelodic = predictions_tdmelodic[:n_moras]

    except Exception as e:
        raise gr.Error(f"Error processing Reference Audio: {str(e)}")

    # Process User Audio (Optional)
    user_pitch_data = None
    user_mora_pitches = None
    if user_audio:
        try:
            user_loader = AudioLoader(user_audio)
            user_sound = user_loader.load_parselmouth()
            user_pitch_data = processor.extract_pitch_data(user_sound)

            # Align user audio
            user_wave_tuple = user_loader.load_torchaudio(
                mono=True, sampling_rate=16000
            )
            user_raw_alignment = aligner.align(user_wave_tuple, clean_transcript)
            user_mora_spans = aligner.group_into_moras(user_raw_alignment)

            user_mora_pitches = processor.get_mora_pitches(
                user_pitch_data, user_mora_spans
            )
        except Exception as e:
            raise gr.Error(f"Error processing User Audio: {str(e)}")

    # Visualization: 1. Comparative Plot
    try:
        fig_compare = visualizer.plot_mora_pitch(
            mora_spans=mora_spans,
            ref_mora_pitches=ref_mora_pitches,
            user_mora_pitches=user_mora_pitches,
            predictions_jtalk=predictions_jtalk,
            predictions_tdmelodic=predictions_tdmelodic,
        )
    except Exception as e:
        raise gr.Error(f"Error generating comparative plot: {str(e)}")

    # Visualization: 2. Un-smoothed Spectrogram Plot (Hz matching Hz)
    try:
        pitch_obj = ref_sound.to_pitch(
            pitch_floor=processor.pitch_floor,
            pitch_ceiling=processor.pitch_ceiling,
        )
        pitch_times = pitch_obj.xs()
        pitch_values = pitch_obj.selected_array["frequency"]

        # use the original audio for full quality
        ref_wave_tuple = ref_loader.load_torchaudio(mono=True)
        ref_wave_1d = ref_wave_tuple[0].squeeze(0).numpy()
        sr = ref_wave_tuple[1]

        fig_spec = visualizer.plot_spectrogram_with_pitch(
            waveform=ref_wave_1d,
            sample_rate=sr,
            pitch_times=pitch_times,
            pitch_values=pitch_values,
            mora_spans=mora_spans,
        )
    except Exception as e:
        raise gr.Error(f"Error generating spectrogram plot: {str(e)}")

    # Cache moras in RAM and save onto disk under model subfolder
    cached_moras = []
    mora_choices = []

    model_path = os.getenv("ALIGNER_MODEL_PATH")
    model_name = os.path.basename(model_path.rstrip("/")) if model_path else "default"
    output_dir = os.path.join("output_mora", f"output_mora_{model_name}")
    os.makedirs(output_dir, exist_ok=True)

    for i, span in enumerate(mora_spans):
        start_sample = int(span["start"] * sr)
        end_sample = int(span["end"] * sr)
        mora_wave = ref_wave_1d[start_sample:end_sample]

        cached_moras.append(
            {
                "idx": i,
                "char": span["char"],
                "kanji": span["kanji"],
                "start": span["start"],
                "end": span["end"],
                "waveform": mora_wave,
                "sample_rate": sr,
            }
        )

        mora_choices.append(f"{i:02d}: {span['char']} ({span['kanji']})")

        # Export step
        safe_char = (
            span["char"]
            .replace(" ", "")
            .replace("[", "")
            .replace("]", "")
            .replace("。", "")
        )
        if not safe_char:
            safe_char = "EMPTY"
        filename = f"{i:02d}_{safe_char}.wav"
        filepath = os.path.join(output_dir, filename)

        mora_tensor = torch.from_numpy(mora_wave).unsqueeze(0)
        if mora_tensor.size(1) > 0:
            torchaudio.save(filepath, mora_tensor, sr)

    pitch_info = {
        "waveform": ref_wave_1d,
        "sample_rate": sr,
        "pitch_times": pitch_times,
        "pitch_values": pitch_values,
    }

    return (
        fig_compare,
        fig_spec,
        gr.update(choices=mora_choices, value=[]),
        cached_moras,
        pitch_info,
    )


# Construct UI with interactive tabs
with gr.Blocks(title="Pitch Accent Standalone Tester") as demo:
    gr.Markdown("# 🇯🇵 Japanese Pitch Accent analyzer (Test Suite)")
    gr.Markdown(
        "Upload an anime line and enter its text. "
        "Use this interface for fast testing of the alignment and pitch logic."
    )

    # State variables for RAM caching
    state_cached_moras = gr.State([])
    state_pitch_data = gr.State({})

    # Unified parameters and input blocks
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1. Reference Audio (Anime)")
            ref_audio_input = gr.Audio(
                sources=["upload"],
                type="filepath",
                label="Upload Anime Audio",
                interactive=True,
            )
        with gr.Column():
            gr.Markdown("### 2. Your Recording (Optional)")
            user_audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record/Upload Your Voice",
                interactive=True,
            )
        with gr.Column():
            gr.Markdown("### 3. Preprocessed Audio")
            preprocessed_audio_output = gr.Audio(
                type="filepath",
                label="Vocals + VAD Trimmed",
                interactive=False,
            )

    with gr.Row():
        with gr.Column():
            with gr.Row():
                transcript_input = gr.Textbox(
                    label="Target Text (Hiragana)",
                    placeholder="e.g. わたしはげんきです",
                    info="Enter the exact text spoken in the audio.",
                )
            with gr.Row():
                with gr.Column():
                    preprocess_btn = gr.Button("Preprocess Audio (UVR + VAD)")
                with gr.Column():
                    analyze_btn = gr.Button(
                        "Analyze & Compare Pitch", variant="primary"
                    )
                    use_uvr_checkbox = gr.Checkbox(
                        label="Use UVR (Vocal Extraction - Slow)",
                        value=False,
                    )

    # Tab views for different perspectives of pitch analysis
    with gr.Tabs():
        with gr.Tab("Mora-Synchronous Comparison"):
            plot_output = gr.Plot(label="Pitch Contour Comparison")

        with gr.Tab("Spectrogram & Mora Selection"):
            with gr.Row():
                with gr.Column(scale=3):
                    spectrogram_output = gr.Plot(
                        label="Full Audio Spectrogram & Raw F0 Pitch"
                    )
                with gr.Column(scale=1):
                    gr.Markdown("### Select Moras to Play")
                    mora_selector = gr.CheckboxGroup(
                        label="Spoken Moras",
                        choices=[],
                        info="Check several to play them sequentially.",
                    )
                    play_mora_btn = gr.Button("Play Selected Moras")
                    playback_audio = gr.Audio(
                        label="Selected Phrase Playback", interactive=False
                    )

            with gr.Row():
                zoomed_plot_output = gr.Plot(
                    label="Zoomed Selection Spectrogram & Pitch"
                )

    # Wiring Event Handlers
    preprocess_btn.click(
        fn=preprocess_audio_only,
        inputs=[ref_audio_input],
        outputs=[preprocessed_audio_output],
    )

    analyze_btn.click(
        fn=analyze_pitch,
        inputs=[
            ref_audio_input,
            preprocessed_audio_output,
            user_audio_input,
            transcript_input,
            use_uvr_checkbox,
        ],
        outputs=[
            plot_output,
            spectrogram_output,
            mora_selector,
            state_cached_moras,
            state_pitch_data,
        ],
    )

    play_mora_btn.click(
        fn=play_and_plot_selected_moras,
        inputs=[mora_selector, state_cached_moras, state_pitch_data],
        outputs=[playback_audio, zoomed_plot_output],
    )


def main():
    demo.launch()


if __name__ == "__main__":
    demo.launch()
