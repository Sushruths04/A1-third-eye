from __future__ import annotations

import io

import modal

APP_NAME = "third-eye-backend"
VISION_MODEL_ID = "openbmb/MiniCPM-V-2"
TTS_MODEL_ID = "openbmb/VoxCPM2"

app = modal.App(APP_NAME)
model_cache = modal.Volume.from_name("third-eye-model-cache", create_if_missing=True)
cache_mount = {"/cache": model_cache}
cache_env = {
    "HF_HOME": "/cache/huggingface",
    "TRANSFORMERS_CACHE": "/cache/huggingface",
}

vision_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.1.2",
        "torchvision==0.16.2",
        "transformers==4.36.2",
        "accelerate>=0.25",
        "sentencepiece>=0.1.99",
        "timm==0.9.10",
        "pillow>=10",
    )
    .env(cache_env)
)

tts_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("ffmpeg", "libsox-dev")
    .pip_install(
        "torch>=2.5",
        "voxcpm>=0.1.0",
        "misaki[zh]>=0.9",
        "soundfile>=0.12",
        "numpy>=1.26",
    )
    .env(cache_env)
)

stt_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .pip_install(
        "torch>=2.5",
        "transformers>=5.4",
        "accelerate>=1.0",
        "librosa>=0.10",
        "sentencepiece",
        "protobuf",
        "soundfile>=0.12",
    )
    .add_local_file("cohere_stt.py", "/root/cohere_stt.py", copy=True)
    .env(cache_env)
)

_vision_model = None
_vision_tokenizer = None
_tts_model = None


def _load_vision():
    global _vision_model, _vision_tokenizer
    if _vision_model is None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        _vision_model = (
            AutoModel.from_pretrained(
                VISION_MODEL_ID,
                trust_remote_code=True,
                torch_dtype=torch.float16,
            )
            .to(device="cuda", dtype=torch.float16)
            .eval()
        )
        _vision_tokenizer = AutoTokenizer.from_pretrained(
            VISION_MODEL_ID,
            trust_remote_code=True,
        )
    return _vision_model, _vision_tokenizer


@app.function(
    gpu="A10G",
    image=vision_image,
    timeout=300,
    volumes=cache_mount,
)
def describe_scene(image_bytes: bytes, question: str, lang: str = "en") -> str:
    from PIL import Image

    model, tokenizer = _load_vision()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    prompt = question.strip() or "Describe everything visible for a blind user."
    if lang == "zh":
        prompt += " Answer in Chinese."

    answer, _, _ = model.chat(
        image=image,
        msgs=[{"role": "user", "content": prompt}],
        context=None,
        tokenizer=tokenizer,
        sampling=True,
        temperature=0.7,
    )
    return answer.strip()


def _load_tts():
    global _tts_model
    if _tts_model is None:
        from voxcpm import VoxCPM

        _tts_model = VoxCPM.from_pretrained(TTS_MODEL_ID, load_denoiser=False)
    return _tts_model


@app.function(
    gpu="A10G",
    image=tts_image,
    timeout=300,
    volumes=cache_mount,
)
def speak(text: str, lang: str = "en") -> bytes:
    import numpy as np
    import soundfile as sf

    if not text.strip():
        raise ValueError("Cannot synthesize empty text.")

    model = _load_tts()
    waveform = model.generate(
        text=text,
        cfg_value=2.0,
        inference_timesteps=10,
    )
    output = io.BytesIO()
    sf.write(
        output,
        np.asarray(waveform, dtype=np.float32),
        model.tts_model.sample_rate,
        format="WAV",
    )
    return output.getvalue()


@app.function(
    gpu="A10G",
    image=stt_image,
    timeout=300,
    volumes=cache_mount,
    secrets=[modal.Secret.from_name("third-eye-hf")],
)
def transcribe_audio(audio_bytes: bytes, language: str = "en") -> str:
    from cohere_stt import transcribe_wav_bytes

    return transcribe_wav_bytes(audio_bytes, language)


@app.local_entrypoint()
def smoke_test(image_path: str = "assets/sample_menu.jpg"):
    image_bytes = open(image_path, "rb").read()
    answer = describe_scene.remote(
        image_bytes,
        "Read the menu and summarize the available items.",
        "en",
    )
    print(answer)
    audio = speak.remote(answer, "en")
    with open("out.wav", "wb") as output:
        output.write(audio)
    print("Saved out.wav")
