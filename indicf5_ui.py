"""My Voice Studio — generate unlimited speech in a cloned voice across Indian
languages, powered by IndicF5. Loads the model via direct weight-loading
(bypassing the broken AutoModel/meta path).

Config via env:
  REF_AUDIO  path to a default reference clip (optional)
  REF_TEXT   the transcript of that clip (optional; auto-transcribed if blank)
"""
import os, numpy as np, torch, gradio as gr
from f5_tts.infer.utils_infer import load_model, load_vocoder, infer_process, preprocess_ref_audio_text
from f5_tts.model import DiT
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_REF = os.environ.get("REF_AUDIO", "")
DEFAULT_REFTXT = os.environ.get("REF_TEXT", "")

print("[studio] loading IndicF5...", flush=True)
vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=DEVICE)
vocab = hf_hub_download("ai4bharat/IndicF5", filename="checkpoints/vocab.txt")
MODEL = load_model(DiT, dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
                   mel_spec_type="vocos", vocab_file=vocab, device=DEVICE)
_full = load_file(hf_hub_download("ai4bharat/IndicF5", filename="model.safetensors"))
_ema = {k.replace("ema_model._orig_mod.", ""): v for k, v in _full.items() if k.startswith("ema_model._orig_mod.")}
MODEL.load_state_dict(_ema, strict=False)
MODEL = MODEL.to(DEVICE).eval()

print("[studio] loading Whisper (for auto-transcribe)...", flush=True)
try:
    import whisper
    ASR = whisper.load_model("large-v3", device=DEVICE)
except Exception as e:
    print("[studio] whisper unavailable:", e, flush=True)
    ASR = None


def generate(ref_audio, ref_text, gen_text, speed):
    if not gen_text or not gen_text.strip():
        raise gr.Error("Enter some text to generate.")
    ref_path = ref_audio or DEFAULT_REF
    if not ref_path:
        raise gr.Error("Upload or record a reference voice clip first.")
    rt = (ref_text or "").strip() or DEFAULT_REFTXT.strip()
    if not rt:
        if ASR is not None:
            rt = ASR.transcribe(ref_path)["text"].strip()
        else:
            raise gr.Error("Provide the reference text (auto-transcribe unavailable).")
    ra, rt = preprocess_ref_audio_text(ref_path, rt)
    wave, sr, _ = infer_process(ra, rt, gen_text.strip(), MODEL, vocoder,
                                mel_spec_type="vocos", speed=float(speed), device=DEVICE)
    wave = np.asarray(wave, dtype=np.float32)
    if np.max(np.abs(wave)) > 1.5:
        wave = wave / 32768.0
    return (int(sr) if sr else 24000, wave)


with gr.Blocks(title="My Voice Studio") as app:
    gr.Markdown("# My Voice Studio\nGenerate unlimited speech in a cloned voice — Tamil, Hindi, Telugu, "
                "Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, Odia, Assamese. (Powered by IndicF5)")
    with gr.Row():
        with gr.Column():
            ref_audio = gr.Audio(label="Reference voice — upload or record (~10-15s)",
                                 type="filepath", sources=["upload", "microphone"])
            ref_text = gr.Textbox(label="Reference text (leave blank to auto-transcribe)",
                                  value=DEFAULT_REFTXT, lines=3)
            speed = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="Speed")
        with gr.Column():
            gen_text = gr.Textbox(label="Text to generate (type in any supported script)", lines=6)
            btn = gr.Button("Generate", variant="primary", size="lg")
            out = gr.Audio(label="Generated audio", type="numpy")
    btn.click(generate, [ref_audio, ref_text, gen_text, speed], out)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7862, share=True)
