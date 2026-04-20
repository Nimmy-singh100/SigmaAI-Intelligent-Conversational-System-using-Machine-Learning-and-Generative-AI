from __future__ import annotations

import base64
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import settings
from .model_service import (
    ChatTurn,
    HuggingFaceChatService,
    RECOMMENDED_MODELS,
    RECOMMENDED_NLP_MODELS,
)
from .speech_service import AutomaticSpeechRecognitionService, TextToSpeechService

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Sigma AI Chatbot",
    description="A Hugging Face Transformers chatbot with a simple web UI.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chat_service = HuggingFaceChatService()
asr_service = AutomaticSpeechRecognitionService()
tts_service = TextToSpeechService()


class ChatMessage(BaseModel):
    role: str = Field(..., examples=["user", "assistant"])
    content: str = Field(..., min_length=1, max_length=5000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    model_id: str


class SpeechChatResponse(ChatResponse):
    transcript: str
    asr_model_id: str
    tts_model_id: str
    audio_base64: str
    audio_mime_type: str
    audio_sample_rate: int


def parse_history(raw_history: str) -> list[ChatTurn]:
    try:
        parsed = json.loads(raw_history or "[]")
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=400, detail="History must be valid JSON.") from error

    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail="History must be a list.")

    turns = []
    for item in parsed:
        try:
            validated = ChatMessage.model_validate(item)
        except Exception as error:
            raise HTTPException(status_code=400, detail="Invalid chat history payload.") from error
        turns.append(ChatTurn(role=validated.role, content=validated.content))
    return turns


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "app": "Sigma AI Chatbot",
        "mode": "speech-to-speech",
        "model_id": settings.model_id,
        "nlp_model_id": settings.nlp_model_id,
        "asr_model_id": settings.asr_model_id,
        "tts_model_id": settings.tts_model_id,
        "history_turn_limit": settings.history_turn_limit,
    }


@app.get("/api/models")
def list_models() -> dict:
    return {
        "default_model": settings.model_id,
        "default_nlp_model": settings.nlp_model_id,
        "recommended_models": RECOMMENDED_MODELS,
        "recommended_nlp_models": RECOMMENDED_NLP_MODELS,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    history = [ChatTurn(role=item.role, content=item.content) for item in payload.history]
    reply = chat_service.generate_reply(message=message, history=history)
    return ChatResponse(reply=reply, model_id=settings.model_id)


@app.post("/api/speech-chat", response_model=SpeechChatResponse)
async def speech_chat(
    audio: UploadFile = File(...),
    history: str = Form(default="[]"),
) -> SpeechChatResponse:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    conversation_history = parse_history(history)

    try:
        transcript = asr_service.transcribe(audio_bytes)
        reply = chat_service.generate_reply(message=transcript, history=conversation_history)
        reply_audio_bytes, sample_rate = tts_service.synthesize(reply)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Speech pipeline failed: {error}") from error

    return SpeechChatResponse(
        transcript=transcript,
        reply=reply,
        model_id=settings.model_id,
        asr_model_id=settings.asr_model_id,
        tts_model_id=settings.tts_model_id,
        audio_base64=base64.b64encode(reply_audio_bytes).decode("ascii"),
        audio_mime_type="audio/wav",
        audio_sample_rate=sample_rate,
    )


app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
