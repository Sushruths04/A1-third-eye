from __future__ import annotations

import math
import os
import struct
import tempfile
import wave
from pathlib import Path

import gradio as gr

from utils import (
    bytes_to_wav,
    image_to_bytes,
    prune_old_wavs,
    read_audio_bytes,
    safe_call,
)

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
CSS = (ASSETS / "custom.css").read_text(encoding="utf-8")
MODAL_APP = os.getenv("THIRD_EYE_MODAL_APP", "third-eye-backend")

LANGUAGES = {
    "English": "en",
    "Chinese": "zh",
}
STT_LANGUAGES = {"en", "zh"}

SAMPLES = [
    str(ASSETS / "sample_menu.jpg"),
    str(ASSETS / "sample_label.jpg"),
    str(ASSETS / "sample_sign.jpg"),
]


def iris_markup(state: str, label: str) -> str:
    return f"""
    <section class="iris-stage" aria-label="Third Eye status">
      <div class="iris {state}" aria-hidden="true">
        <span class="iris-core"></span>
        <span class="scan-line"></span>
      </div>
      <p class="state-label">{label}</p>
    </section>
    """


def mock_mode_enabled() -> bool:
    setting = os.getenv("THIRD_EYE_MOCK", "auto").strip().lower()
    if setting in {"1", "true", "yes", "on"}:
        return True
    if setting in {"0", "false", "no", "off"}:
        return False
    return not (
        os.getenv("MODAL_TOKEN_ID") and os.getenv("MODAL_TOKEN_SECRET")
    )


def modal_call(function_name: str, *args):
    import modal

    function = modal.Function.from_name(MODAL_APP, function_name)
    return function.remote(*args)


def mock_answer(mode: str, language: str) -> str:
    answers = {
        "Describe": (
            "Mock preview: I can see a clear, text-rich image ready for visual "
            "description. Deploy the Modal backend for a real model response."
        ),
        "Ask": (
            "Mock preview: your spoken or typed question was received. Deploy the "
            "Modal backend to answer it from the image."
        ),
        "Read Text": (
            "Mock preview: the image is ready for OCR. Deploy the Modal backend to "
            "read its exact text aloud."
        ),
    }
    return f"{answers[mode]} Output language: {language}."


def mock_tone() -> str:
    sample_rate = 22_050
    duration = 0.55
    frames = bytearray()
    for index in range(int(sample_rate * duration)):
        envelope = min(1.0, index / 500, (sample_rate * duration - index) / 800)
        value = int(
            8_000
            * envelope
            * (
                math.sin(2 * math.pi * 523.25 * index / sample_rate)
                + 0.45 * math.sin(2 * math.pi * 659.25 * index / sample_rate)
            )
        )
        frames.extend(struct.pack("<h", value))

    output = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(output.name, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(frames)
    return output.name


def resolve_question(
    mode: str,
    audio_path: str | None,
    typed_question: str,
    language: str,
) -> str:
    if mode == "Read Text":
        return (
            "Read every word and number in this image exactly as written. "
            "Include all text, labels, prices, dates, directions, and signs. "
            "Do not interpret or explain — just read the text verbatim."
        )
    if mode == "Describe":
        return (
            "Describe this image for a blind person. Read any text you see word by word. "
            "Describe objects, people, colors, layout, and all visible details."
        )
    if typed_question.strip():
        return typed_question.strip()
    if not audio_path:
        return (
            "What is in this image? Read any text, labels, or writing visible. "
            "Describe objects, brands, colors, and details."
        )

    audio_bytes = read_audio_bytes(audio_path)
    stt_language = language if language in STT_LANGUAGES else "en"
    if stt_language != language:
        gr.Warning(
            "Speech recognition does not support this selected language. "
            "Listening as English; the answer can still use your selected language."
        )
    return safe_call(
        modal_call,
        "transcribe_audio",
        audio_bytes,
        stt_language,
        fallback="",
        warn="I could not hear that. Type a question or record again.",
    ) or ""


def run_pipeline(
    image,
    audio_path: str | None,
    typed_question: str,
    mode: str,
    language_name: str,
    progress=gr.Progress(),
):
    # Bound temp-WAV disk usage without deleting a clip still being served.
    prune_old_wavs()

    if image is None:
        gr.Warning("No image captured. Point the camera or choose an example.")
        yield (
            None,
            "No image captured.",
            typed_question,
            iris_markup("idle", "Waiting for an image"),
            "Waiting for an image.",
        )
        return

    language = LANGUAGES.get(language_name, "en")
    using_mock = mock_mode_enabled()

    if mode == "Ask" and audio_path and not typed_question.strip() and not using_mock:
        yield (
            None,
            "",
            "",
            iris_markup("listening", "Listening"),
            "Listening to your question.",
        )
        progress(0.15, desc="Transcribing your question")

    if using_mock and mode == "Ask":
        question = typed_question.strip() or "What is in front of me?"
    else:
        question = resolve_question(mode, audio_path, typed_question, language)

    if mode == "Ask" and not question:
        yield (
            None,
            "I could not understand the question.",
            "",
            iris_markup("idle", "Ready to try again"),
            "Question not understood. Type it or record again.",
        )
        return

    yield (
        None,
        "",
        question,
        iris_markup("seeing", "Seeing"),
        "Analyzing the captured image.",
    )
    progress(0.35, desc="Loading vision model" if not using_mock else "Previewing")

    if using_mock:
        answer = mock_answer(mode, language_name)
    else:
        answer = safe_call(
            modal_call,
            "describe_scene",
            image_to_bytes(image),
            question,
            language,
            mode == "Read Text",  # tile: enlarge small text for verbatim OCR
            fallback="",
            warn="The vision model is unavailable. Please try once more.",
        ) or ""

    if not answer:
        yield (
            None,
            "Could not analyze the image.",
            question,
            iris_markup("idle", "Ready to try again"),
            "Image analysis failed. Ready to try again.",
        )
        return

    yield (
        None,
        answer,
        question,
        iris_markup("thinking", "Preparing voice"),
        "The answer is ready. Preparing speech.",
    )
    progress(0.75, desc="Preparing spoken answer")

    if using_mock:
        audio_path_out = mock_tone()
    else:
        audio_bytes = safe_call(
            modal_call,
            "speak",
            answer,
            language,
            fallback=None,
            warn="Voice is unavailable. The large-text answer is still shown.",
        )
        audio_path_out = bytes_to_wav(audio_bytes) if audio_bytes else None

    progress(1.0, desc="Ready")
    final_state = "speaking" if audio_path_out else "idle"
    final_label = "Speaking" if audio_path_out else "Answer shown"
    yield (
        audio_path_out,
        answer,
        question,
        iris_markup(final_state, final_label),
        f"{final_label}. The transcript is available below.",
    )


def add_mode_tab(mode: str, include_audio: bool = False):
    with gr.Tab(mode):
        with gr.Row(equal_height=True):
            with gr.Column(scale=3, elem_classes="glass-panel"):
                image = gr.Image(
                    label="Camera or image",
                    sources=["webcam", "upload"],
                    type="pil",
                    height=420,
                    elem_classes="camera-frame",
                )
                gr.Examples(
                    examples=[[sample] for sample in SAMPLES],
                    inputs=[image],
                    label="Try a bundled example",
                )
            with gr.Column(scale=2, elem_classes="glass-panel controls-panel"):
                audio_input = (
                    gr.Audio(
                        label="Speak your question",
                        sources=["microphone", "upload"],
                        type="filepath",
                        format="wav",
                    )
                    if include_audio
                    else gr.State(None)
                )
                typed = gr.Textbox(
                    label="Typed question fallback",
                    placeholder="Optional: type only if the microphone is unavailable.",
                    visible=include_audio,
                    lines=2,
                )
                button_label = {
                    "Describe": "Describe what I see",
                    "Ask": "Ask Third Eye",
                    "Read Text": "Read this text",
                }[mode]
                submit = gr.Button(
                    button_label,
                    variant="primary",
                    size="lg",
                    elem_classes="primary-action",
                )
                question_output = gr.Textbox(
                    label="Question or instruction",
                    interactive=False,
                )
                answer = gr.Textbox(
                    label="Answer transcript",
                    interactive=False,
                    lines=7,
                    elem_classes="answer-output",
                )
                audio_output = gr.Audio(
                    label="Spoken answer",
                    autoplay=True,
                    interactive=False,
                )

        return submit, image, audio_input, typed, audio_output, answer, question_output


def build_demo() -> gr.Blocks:
    theme = gr.themes.Base(
        primary_hue="indigo",
        secondary_hue="cyan",
        neutral_hue="slate",
    )
    with gr.Blocks(
        theme=theme,
        css=CSS,
        title="Third Eye",
        fill_width=True,
    ) as demo:
        gr.HTML(
            """
            <header class="hero">
              <p class="eyebrow">VOICE-FIRST VISUAL ASSISTANCE</p>
              <h1>Third Eye</h1>
              <p class="tagline">Point. Ask. Listen.</p>
            </header>
            """
        )
        iris = gr.HTML(
            iris_markup("idle", "Ready"),
            elem_id="iris-shell",
        )
        status = gr.Textbox(
            value="Ready. Capture an image or choose an example.",
            label="Live status",
            interactive=False,
            elem_id="live-status",
            elem_classes="sr-status",
        )

        with gr.Row():
            language = gr.Dropdown(
                choices=list(LANGUAGES),
                value="English",
                label="Answer language",
                elem_classes="language-picker",
            )
            gr.HTML(
                "<p class='mode-note'>Local preview uses mock mode until Modal secrets are set.</p>"
            )

        describe = add_mode_tab("Describe")
        ask = add_mode_tab("Ask", include_audio=True)
        read_text = add_mode_tab("Read Text")

        for mode, controls in [
            ("Describe", describe),
            ("Ask", ask),
            ("Read Text", read_text),
        ]:
            submit, image, audio_input, typed, audio_output, answer, question = controls
            submit.click(
                fn=run_pipeline,
                inputs=[image, audio_input, typed, gr.State(mode), language],
                outputs=[audio_output, answer, question, iris, status],
                show_progress="full",
            )

        gr.HTML(
            """
            <footer class="footer-note">
              Built with MiniCPM-V-2, VoxCPM2, and Cohere Transcribe.
              Mock mode never uploads your image.
            </footer>
            """
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=8080,
        show_error=False,
    )
