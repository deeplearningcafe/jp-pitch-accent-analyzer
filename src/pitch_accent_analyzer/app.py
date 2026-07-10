import gradio as gr
import os
from dotenv import load_dotenv
import torch
import numpy as np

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


def analyze_pitch(ref_audio, preprocessed_audio, user_audio, transcript, use_uvr):
    """
    Main logic function triggered by the UI.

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

    # Visualization
    try:
        fig = visualizer.plot_mora_pitch(
            mora_spans=mora_spans,
            ref_mora_pitches=ref_mora_pitches,
            user_mora_pitches=user_mora_pitches,
            predictions_jtalk=predictions_jtalk,
            predictions_tdmelodic=predictions_tdmelodic,
        )
    except Exception as e:
        raise gr.Error(f"Error generating plot: {str(e)}")

    return fig


with gr.Blocks(title="Pitch Accent Standalone Tester") as demo:
    gr.Markdown("# 🇯🇵 Japanese Pitch Accent analyzer (Test Suite)")
    gr.Markdown(
        "Upload an anime line and enter its text. "
        "Use this interface for fast testing of the alignment and pitch logic."
    )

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

    with gr.Row():
        plot_output = gr.Plot(label="Pitch Contour Comparison")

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
        outputs=[plot_output],
    )


def main():
    demo.launch()


if __name__ == "__main__":
    demo.launch()
