"""IndicF5 inference via DIRECT weight-loading — bypasses transformers'
AutoModel/meta-device path, which is incompatible with IndicF5's custom ops.

Why this exists: `AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)`
builds the whole model under a meta-device context, leaving unmaterialized ("meta")
tensors that crash at inference ("Tensor on device cpu is not on the expected device
meta"). Instead we build the architecture with F5-TTS's own loader and load IndicF5's
real weights straight from model.safetensors.

Prereqs:
  pip install git+https://github.com/ai4bharat/IndicF5.git gradio openai-whisper
  python patches/patch_vocos.py && python patches/patch_vocoder.py   # force Vocos onto CPU
  huggingface-cli login   # IndicF5 is a gated model (accept its license first)
"""
import sys, numpy as np, soundfile as sf, torch
from f5_tts.infer.utils_infer import load_model, load_vocoder, infer_process, preprocess_ref_audio_text
from f5_tts.model import DiT
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REF_AUDIO = sys.argv[1] if len(sys.argv) > 1 else "reference.wav"
REF_TEXT  = sys.argv[2] if len(sys.argv) > 2 else ""
GEN_TEXT  = sys.argv[3] if len(sys.argv) > 3 else "வணக்கம், இது என்னுடைய குரல்."
OUT       = sys.argv[4] if len(sys.argv) > 4 else "out.wav"

device = "cuda" if torch.cuda.is_available() else "cpu"
vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)
vocab = hf_hub_download("ai4bharat/IndicF5", filename="checkpoints/vocab.txt")

# Build the DiT architecture (no checkpoint arg in this f5_tts version) ...
model = load_model(DiT, dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
                   mel_spec_type="vocos", vocab_file=vocab, device=device)

# ... then load IndicF5's real weights. Keys are torch.compile-wrapped under
# "ema_model._orig_mod." — strip that prefix to match the CFM module's keys.
full = load_file(hf_hub_download("ai4bharat/IndicF5", filename="model.safetensors"))
ema = {k.replace("ema_model._orig_mod.", ""): v for k, v in full.items()
       if k.startswith("ema_model._orig_mod.")}
res = model.load_state_dict(ema, strict=False)
print("loaded; missing:", len(res.missing_keys), "unexpected:", len(res.unexpected_keys))
model = model.to(device).eval()

ref_audio, ref_text = preprocess_ref_audio_text(REF_AUDIO, REF_TEXT)
wave, sr, _ = infer_process(ref_audio, ref_text, GEN_TEXT, model, vocoder,
                            mel_spec_type="vocos", speed=1.0, device=device)
wave = np.asarray(wave, dtype=np.float32)
if np.max(np.abs(wave)) > 1.5:
    wave = wave / 32768.0
sf.write(OUT, wave, int(sr) if sr else 24000)
print("WROTE", OUT, wave.shape)
