import os
import tempfile
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from faster_whisper import WhisperModel

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
STT_SERVICE_SECRET = os.getenv("STT_SERVICE_SECRET", "").strip()
PORT = int(os.getenv("PORT", "8765"))

_model: Optional[WhisperModel] = None


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        print(
            f"Loading Whisper model={WHISPER_MODEL} device={WHISPER_DEVICE} "
            f"compute={WHISPER_COMPUTE_TYPE}"
        )
        _model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
    return _model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_model()
    yield


app = FastAPI(title="AQCore Whisper STT", lifespan=lifespan)


def verify_secret(authorization: Optional[str]) -> None:
    if not STT_SERVICE_SECRET:
        return
    expected = f"Bearer {STT_SERVICE_SECRET}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
async def health():
    return {
        "ok": True,
        "model": WHISPER_MODEL,
        "device": WHISPER_DEVICE,
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(""),
    authorization: Optional[str] = Header(None),
):
    verify_secret(authorization)

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio file")

    suffix = ".webm"
    if file.filename and "." in file.filename:
        suffix = "." + file.filename.rsplit(".", 1)[-1].lower()
    elif file.content_type:
        if "wav" in file.content_type:
            suffix = ".wav"
        elif "mp4" in file.content_type or "m4a" in file.content_type:
            suffix = ".m4a"
        elif "mpeg" in file.content_type or "mp3" in file.content_type:
            suffix = ".mp3"

    with tempfile.NamedTemporaryFile(delete=True, suffix=suffix) as tmp:
        tmp.write(data)
        tmp.flush()

        lang = language.strip() or None
        model = get_model()
        segments, info = model.transcribe(
            tmp.name,
            language=lang,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )

        text = " ".join(segment.text.strip() for segment in segments).strip()

    if not text:
        raise HTTPException(status_code=422, detail="No speech detected in the audio.")

    return {
        "text": text,
        "language": info.language,
        "duration": info.duration,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
