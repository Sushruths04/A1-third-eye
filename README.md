---
title: Third Eye
emoji: "\U0001F441"
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "5.50.0"
app_file: app.py
pinned: false
tags:
  - hackathon
  - build-small
  - backyard-ai
  - accessibility
  - blind
  - openbmb/MiniCPM-V-2
  - openbmb/VoxCPM2
  - CohereLabs/cohere-transcribe-03-2026
  - tiny-titan
  - off-brand
---
<p align="center"><img src="docs/banner.svg" alt="Third Eye" width="100%"></p>

<p align="center"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"> <img src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio"> <img src="https://img.shields.io/badge/Modal-1B1B1B?style=for-the-badge" alt="Modal"> <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"></p>

<p align="center">
<img src="docs/media/A1-third-eye.png" width="70%" alt="Start screen, run locally in mock mode" title="Start screen, run locally in mock mode">
<br><sub>Start screen, run locally in mock mode</sub></p>

## At a glance

```mermaid
flowchart LR
n0["Camera or upload"] --> n2["MiniCPM-V<br/>vision and OCR"]
n1["Spoken question"] --> n3["Cohere Transcribe"] --> n2
n2 --> n4["VoxCPM2<br/>speech"] --> n5["Answer: heard and shown"]
classDef s fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#111827
class n0,n1,n2,n3,n4,n5 s
```

Third Eye is a voice-first visual assistant for blind and low-vision people. Point a
camera at a menu, medicine label, sign, or scene, ask a question, and hear the answer
without typing.

## How to use

1. Open **Describe**, **Ask**, or **Read Text**.
2. Capture a webcam image, upload one, or select a bundled example.
3. Speak a question in Ask mode, or use the typed fallback if the microphone is unavailable.
4. Choose English or Chinese, then listen to the answer and read the high-contrast transcript.

The Space starts in mock mode when Modal credentials are absent. Mock mode validates the
complete user interface without uploading images. Real inference activates automatically
when `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` are configured.

## Models

| Stage | Model | Parameters | Sponsor |
|---|---|---:|---|
| Vision and OCR | `openbmb/MiniCPM-V-2` | 2.8B | OpenBMB |
| Speech recognition | `CohereLabs/cohere-transcribe-03-2026` | 2.07B | Cohere |
| Speech synthesis | `openbmb/VoxCPM2` | 2.29B | OpenBMB |

The primary vision model is 2.8B parameters and stays below the 4B Tiny Titan limit.
The original plan named `openbmb/MiniCPM-V-2_0`; that repository does not exist. The
verified 2.8B model is `openbmb/MiniCPM-V-2`.

The verified primary model is bilingual in English and Chinese. The original Hindi demo
concept is therefore not advertised in the shipped 2.8B build. Adding it would require a
separate translation stage or a larger multilingual vision model, either of which changes
the current sponsor stack or Tiny Titan claim.

## Architecture

The lightweight Gradio Space handles webcam, microphone, accessibility state, and pipeline
orchestration. Three separately versioned Modal A10G functions run vision, speech recognition,
and speech synthesis. A shared Modal Volume caches Hugging Face weights. The split is required:
MiniCPM-V-2 uses its verified legacy Transformers stack while Cohere Transcribe requires
Transformers 5.4 or newer.

## Accessibility and Iris

Iris presents one large action per task, 20px base text, 24px answer text, strong focus rings,
high-contrast glass panels, large targets, reduced-motion support, and a persistent textual
status. Its visual state moves through listening, seeing, thinking, and speaking while the
same state is exposed as text for screen-reader users.

## On-device roadmap

The shipped demo uses Modal GPU infrastructure. It is not a phone build. MiniCPM releases have
official GGUF and quantized variants, making an offline visual path technically credible, but
VoxCPM2 and Cohere Transcribe still require device-specific profiling and conversion work.
The next milestone is an int4 MiniCPM proof on a recent Android device, followed by measured
memory, latency, battery, and quality results for the full stack. No on-device runtime is
claimed here.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Mock mode is automatic without credentials. To force it:

```bash
set THIRD_EYE_MOCK=true
python app.py
```

## Deploy the Modal backend

1. Accept access to `CohereLabs/cohere-transcribe-03-2026`.
2. Create a Modal secret named `third-eye-hf` containing `HF_TOKEN`.
3. Authenticate Modal locally.
4. Deploy the backend:

```bash
modal deploy modal_backend.py
```

5. Add `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` as Hugging Face Space secrets.

Run the remote smoke test after deployment:

```bash
modal run modal_backend.py --image-path assets/sample_menu.jpg
```

This creates `out.wav` after a real vision and TTS pass.

## Verification status

- Local mock UI and utility tests can run without cloud credentials.
- Real vision, TTS, and STT require Modal deployment.
- Cohere STT additionally requires gated-model access and `HF_TOKEN`.
- No training is required for the MVP; all three stages use pretrained weights.
- Exact model calls and constraints are recorded in `MODEL_VERIFICATION.md`.

## Credits

Built with OpenBMB MiniCPM-V and VoxCPM2, Cohere Labs Transcribe, Modal, Gradio, and
Hugging Face. Sample images were generated specifically for this project.
