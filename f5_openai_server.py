"""OpenAI-compatible TTS endpoint backed by F5-TTS with a fixed reference voice.
POST /v1/audio/speech  { "input": "...", "response_format": "mp3", "speed": 1.0 }
"""
import io, os, subprocess, tempfile
from fastapi import FastAPI, Request
from fastapi.responses import Response
import soundfile as sf
from f5_tts.api import F5TTS

REF_AUDIO = os.environ.get("REF_AUDIO", "/f5api/myvoice_reference.wav")
REF_TEXT = os.environ.get(
    "REF_TEXT",
    "Hi, how are you? How things are going around? Then what about other things?",
)

app = FastAPI()
print("[f5api] loading F5-TTS model...", flush=True)
f5 = F5TTS()
print("[f5api] model ready", flush=True)


def encode(wav, sr, fmt):
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    wav_bytes = buf.getvalue()
    if fmt == "wav":
        return wav_bytes, "audio/wav"
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
        t.write(wav_bytes)
        src = t.name
    dst = src + "." + fmt
    subprocess.run(["ffmpeg", "-y", "-i", src, dst], capture_output=True)
    data = open(dst, "rb").read()
    os.remove(src)
    os.remove(dst)
    ct = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac",
          "flac": "audio/flac"}.get(fmt, "audio/mpeg")
    return data, ct


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "f5-tts", "object": "model"}]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/audio/speech")
async def speech(req: Request):
    body = await req.json()
    text = (body.get("input") or "").strip()
    fmt = (body.get("response_format") or "mp3").lower()
    try:
        speed = float(body.get("speed", 1.0))
    except (TypeError, ValueError):
        speed = 1.0
    if not text:
        return Response(content=b"", media_type="audio/mpeg")
    wav, sr, _ = f5.infer(REF_AUDIO, REF_TEXT, text, speed=speed, remove_silence=True)
    data, ct = encode(wav, sr, fmt)
    return Response(content=data, media_type=ct)
