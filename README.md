# Self-Hosted Voice Cloning Studio

Clone a voice from a short reference clip and generate **unlimited speech in it** — in English
**and 11 Indian languages** — running entirely on your own GPU. No cloud TTS APIs, no per-character
billing, and your voice data never leaves your machine.

Built and run on NVIDIA **H200 (141 GB)** and **RTX PRO 6000 Blackwell (96 GB)** instances (CUDA 13).

---

## About this project

This is a complete, self-hosted **voice-cloning studio**. You give it ~10–15 seconds of a reference
voice; it then speaks any text you type back in that voice. It combines two open models and wraps them
in a web UI and an OpenAI-compatible API:

- **F5-TTS** — zero-shot English voice cloning (flow-matching DiT + Vocos vocoder).
- **IndicF5** (AI4Bharat) — the same F5 architecture fine-tuned for **11 Indian languages**:
  Tamil, Hindi, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, Odia, Assamese.
- **Whisper large-v3** — auto-transcribes an uploaded reference clip so you don't have to type its text.
- **Vocos** — neural vocoder that turns the model's mel-spectrogram into audio.

"Zero-shot" means there is **no per-voice training step** — the model clones from the reference clip at
inference time. The reusable "voice model" is simply a clean reference audio clip plus its transcript.

### What you can do with it
- **Web studio** (Gradio): upload or record a reference, type text in any supported script, and generate
  as many clips as you want. Uploaded references are auto-transcribed.
- **Reply in your voice inside Open WebUI**: an OpenAI-compatible `/v1/audio/speech` server
  (`f5_openai_server.py`) lets any OpenAI-TTS client — including Open WebUI — speak responses in the
  cloned voice.
- **Scriptable batch generation**: `indicf5_pipeline.py` generates a clip from the command line.

---

## Architecture

```
  reference clip ──▶ Whisper large-v3 ──▶ reference text
        │                                      │
        ▼                                      ▼
   target text ───────────────▶  F5-TTS / IndicF5 (flow-matching DiT)
                                               │
                                               ▼
                                        Vocos vocoder ──▶ cloned-voice audio
```

| Component        | Role                                   |
|------------------|----------------------------------------|
| `indicf5_ui.py`  | Gradio web studio (multi-language)     |
| `indicf5_pipeline.py` | Direct-load inference (CLI/import)|
| `f5_openai_server.py` | OpenAI `/v1/audio/speech` shim for Open WebUI |
| `setup.sh`       | F5-TTS English studio + public tunnel  |
| `patches/`       | CPU-device patches for Vocos on new CUDA |

---

## The engineering story (the hard part)

Getting this running on a **bleeding-edge GPU stack (CUDA 13, Blackwell sm_120 / H200)** was most of the
work. Documented here because these are the exact walls you hit and how to get through them:

1. **Blackwell + CUDA 13 breaks many TTS stacks.** Kokoro's GPU build and vLLM both failed with
   `no kernel image is available for execution on the device` (no sm_120 kernels). Fix: run small models
   on CPU, and run GPU models inside the **`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`** Docker image,
   which ships the system CUDA libraries.

2. **torch / torchaudio version drift.** Installing TTS packages into a bare venv repeatedly mismatched
   torch and torchaudio (`libcudart.so.12` / `_torchaudio.abi3.so` load errors). The Docker image above
   avoids this because the CUDA runtime is present system-wide.

3. **IndicF5's `AutoModel` path is broken on modern torch.** `AutoModel.from_pretrained(..., trust_remote_code=True)`
   consistently crashed with `Tensor on device cpu is not on the expected device meta!` — on CPU and GPU,
   and on torch 2.6, 2.8 and 2.14. Disabling dynamo, `low_cpu_mem_usage=False`, and neutralizing
   `init_empty_weights` did **not** fix it.

4. **Root cause:** transformers loads the model under a **meta-device context**, so the Vocos vocoder's
   `torchaudio.MelSpectrogram` buffers — and ultimately the whole model — are created on the `meta` device
   and never materialized. The first real tensor that meets a meta tensor throws.

5. **The fix — bypass `AutoModel` entirely:**
   - Build the architecture with F5-TTS's own `load_model(DiT, ...)` (no meta context).
   - Patch Vocos so its mel-spectrogram and the vocoder build on **CPU** (`patches/`).
   - Load IndicF5's real weights **directly from `model.safetensors`**, stripping the
     `ema_model._orig_mod.` prefix (the weights are `torch.compile`-wrapped). Result: a perfect
     weight match (0 missing, 0 unexpected) and working inference.

The payoff: generating Tamil (and 10 other Indian languages) in a cloned voice, on-GPU, reliably.

---

## Quick start

```bash
# 1. Environment (inside the pytorch CUDA 12.8 image, or a matching env)
pip install git+https://github.com/ai4bharat/IndicF5.git gradio openai-whisper soundfile

# 2. Accept the IndicF5 license at https://huggingface.co/ai4bharat/IndicF5 then:
huggingface-cli login

# 3. Patch Vocos to build on CPU (needed on CUDA 13 / new GPUs)
python patches/patch_vocos.py
python patches/patch_vocoder.py

# 4a. Launch the web studio (gives a public gradio.live URL)
REF_AUDIO=reference.wav REF_TEXT="transcript of the clip" python indicf5_ui.py

# 4b. ...or generate one clip from the CLI
python indicf5_pipeline.py reference.wav "reference transcript" "உங்கள் உரை இங்கே" out.wav
```

For English voice cloning + the Open WebUI integration, see `setup.sh` and `f5_openai_server.py`.

---

## Supported languages

English (F5-TTS) · Tamil · Hindi · Telugu · Kannada · Malayalam · Bengali · Marathi · Gujarati ·
Punjabi · Odia · Assamese (IndicF5). Same setup for all — just type in the target script.

## Tips for the best clone
- Use a **clean, quiet ~10–15s** reference clip.
- Match the reference **language** to the output language (a Tamil reference → more natural Tamil than a
  cross-lingual English reference).
- Provide an accurate reference transcript (or let Whisper large-v3 do it).

## Responsible use
Clone **only your own voice, or a voice you have explicit permission to use.** Do not impersonate real
people. You are responsible for complying with applicable laws on voice/likeness and consent.

## Credits
[F5-TTS](https://github.com/SWivid/F5-TTS) · [AI4Bharat IndicF5](https://huggingface.co/ai4bharat/IndicF5) ·
[Vocos](https://github.com/gemelo-ai/vocos) · [OpenAI Whisper](https://github.com/openai/whisper)
