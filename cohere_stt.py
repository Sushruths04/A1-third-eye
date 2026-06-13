from __future__ import annotations

import io
import os
from functools import lru_cache

import numpy as np

MODEL_ID = "CohereLabs/cohere-transcribe-03-2026"


@lru_cache(maxsize=1)
def load_model():
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required after accepting the Cohere Transcribe model terms."
        )

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        token=token,
    )
    model = CohereAsrForConditionalGeneration.from_pretrained(
        MODEL_ID,
        token=token,
        device_map="auto",
    )
    model.eval()
    return processor, model


def transcribe_wav_bytes(audio_bytes: bytes, language: str = "en") -> str:
    import librosa
    import soundfile as sf
    import torch

    audio, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sample_rate != 16_000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16_000)

    processor, model = load_model()
    inputs = processor(
        audio,
        sampling_rate=16_000,
        return_tensors="pt",
        language=language,
    )
    inputs.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=256)
    decoded = processor.decode(generated_ids, skip_special_tokens=True)
    if isinstance(decoded, list):
        decoded = decoded[0]
    return str(decoded).strip()
