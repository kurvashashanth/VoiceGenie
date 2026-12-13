"""
VoiceGenie: Intelligent AI Voice Assistant
Combines speech recognition, text-to-speech, and LLMs for voice-based interaction.
"""

import os
import asyncio
import json
import base64
import tempfile
import uuid
from datetime import datetime
from typing import Dict, List, Any, Optional, AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel, Field
import uvicorn
import numpy as np
from dotenv import load_dotenv

load_dotenv()

try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False

try:
    from elevenlabs import generate, set_api_key, voices
    ELEVENLABS_AVAILABLE = True
except ImportError:
    ELEVENLABS_AVAILABLE = False

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class VoiceModel(str, Enum):
    OPENAI_TTS = "openai_tts"
    ELEVENLABS = "elevenlabs"
    SYSTEM = "system"


class ConversationRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class VoiceConfig:
    model: VoiceModel = VoiceModel.OPENAI_TTS
    voice_id: str = "nova"
    language: str = "en"
    speed: float = 1.0
    pitch: float = 1.0


@dataclass
class Message:
    role: ConversationRole
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    audio_data: Optional[bytes] = None


@dataclass
class Conversation:
    id: str
    messages: List[Message] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    config: VoiceConfig = field(default_factory=VoiceConfig)


class TTSRequest(BaseModel):
    text: str
    voice_config: Optional[Dict[str, Any]] = None


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    voice_config: Optional[Dict[str, Any]] = None
    stream: bool = False


class ConversationCreate(BaseModel):
    config: Optional[Dict[str, Any]] = None


class STTRequest(BaseModel):
    audio_data: str
    language: str = "en"


conversations: Dict[str, Conversation] = {}
active_websockets: Dict[str, WebSocket] = {}


def get_openai_client():
    if not OPENAI_AVAILABLE:
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return openai.AsyncOpenAI(api_key=api_key)


def get_elevenlabs_client():
    if not ELEVENLABS_AVAILABLE:
        return None
    api_key = os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        return None
    set_api_key(api_key)
    return True


async def transcribe_audio(audio_data: bytes, language: str = "en") -> str:
    if not SPEECH_RECOGNITION_AVAILABLE:
        return "[Speech recognition not available]"

    recognizer = sr.Recognizer()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_data)
        tmp_path = tmp.name

    try:
        with sr.AudioFile(tmp_path) as source:
            audio = recognizer.record(source)

        text = recognizer.recognize_google(audio, language=language)
        return text
    except sr.UnknownValueError:
        return "[Could not understand audio]"
    except sr.RequestError as e:
        return f"[Speech recognition error: {e}]"
    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass


async def synthesize_speech_openai(text: str, voice: str = "nova", speed: float = 1.0) -> bytes:
    client = get_openai_client()
    if not client:
        return b""

    response = await client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text,
        speed=speed
    )
    return response.content


async def synthesize_speech_elevenlabs(text: str, voice_id: str = "21m00Tcm4TlvDq8ikWAM") -> bytes:
    if not get_elevenlabs_client():
        return b""

    try:
        audio = generate(
            text=text,
            voice=voice_id,
            model="eleven_monolingual_v1"
        )
        return audio
    except Exception:
        return b""


async def synthesize_speech(text: str, config: VoiceConfig) -> bytes:
    if config.model == VoiceModel.OPENAI_TTS:
        return await synthesize_speech_openai(text, config.voice_id, config.speed)
    elif config.model == VoiceModel.ELEVENLABS:
        return await synthesize_speech_elevenlabs(text, config.voice_id)
    return b""


async def get_llm_response(messages: List[Message], model: str = "gpt-4o-mini") -> str:
    client = get_openai_client()
    if not client:
        return "I'm currently unable to process requests. Please check the API configuration."

    formatted_messages = [
        {"role": m.role.value, "content": m.content}
        for m in messages
    ]

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=formatted_messages,
            temperature=0.7,
            max_tokens=1000
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"


async def get_llm_response_stream(messages: List[Message], model: str = "gpt-4o-mini") -> AsyncGenerator[str, None]:
    client = get_openai_client()
    if not client:
        yield "I'm currently unable to process requests."
        return

    formatted_messages = [
        {"role": m.role.value, "content": m.content}
        for m in messages
    ]

    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=formatted_messages,
            temperature=0.7,
            max_tokens=1000,
            stream=True
        )
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as e:
        yield f"Error: {str(e)}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("VoiceGenie starting up...")
    yield
    print("VoiceGenie shutting down...")


app = FastAPI(
    title="VoiceGenie",
    description="Intelligent AI Voice Assistant with STT, TTS, and LLM",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "VoiceGenie",
        "version": "1.0.0",
        "description": "Intelligent AI Voice Assistant",
        "features": {
            "speech_recognition": SPEECH_RECOGNITION_AVAILABLE,
            "openai_tts": OPENAI_AVAILABLE and bool(os.getenv("OPENAI_API_KEY")),
            "elevenlabs_tts": ELEVENLABS_AVAILABLE and bool(os.getenv("ELEVENLABS_API_KEY")),
            "llm": OPENAI_AVAILABLE and bool(os.getenv("OPENAI_API_KEY"))
        },
        "endpoints": {
            "chat": "/api/chat",
            "tts": "/api/tts",
            "stt": "/api/stt",
            "conversations": "/api/conversations",
            "websocket": "/ws/{conversation_id}"
        }
    }


@app.get("/api/voices")
async def list_voices():
    available_voices = []

    if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
        available_voices.extend([
            {"id": "alloy", "name": "Alloy", "provider": "openai"},
            {"id": "echo", "name": "Echo", "provider": "openai"},
            {"id": "fable", "name": "Fable", "provider": "openai"},
            {"id": "onyx", "name": "Onyx", "provider": "openai"},
            {"id": "nova", "name": "Nova", "provider": "openai"},
            {"id": "shimmer", "name": "Shimmer", "provider": "openai"},
        ])

    if ELEVENLABS_AVAILABLE and os.getenv("ELEVENLABS_API_KEY"):
        try:
            voice_list = voices()
            for v in voice_list:
                available_voices.append({
                    "id": v.voice_id,
                    "name": v.name,
                    "provider": "elevenlabs",
                    "category": v.category
                })
        except:
            pass

    return {"voices": available_voices}


@app.post("/api/conversations")
async def create_conversation(request: ConversationCreate):
    conv_id = str(uuid.uuid4())[:8]
    config = VoiceConfig(**(request.config or {}))
    conversation = Conversation(id=conv_id, config=config)
    conversations[conv_id] = conversation
    return {"id": conv_id, "message": "Conversation created"}


@app.get("/api/conversations")
async def list_conversations():
    return {
        "conversations": [
            {
                "id": c.id,
                "message_count": len(c.messages),
                "created_at": c.created_at.isoformat(),
                "updated_at": c.updated_at.isoformat()
            }
            for c in conversations.values()
        ]
    }


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    conv = conversations.get(conversation_id)
    if not conv:
        raise HTTPException(404, "Conversation not found")

    return {
        "id": conv.id,
        "messages": [
            {
                "role": m.role.value,
                "content": m.content,
                "timestamp": m.timestamp.isoformat(),
                "has_audio": m.audio_data is not None
            }
            for m in conv.messages
        ],
        "config": {
            "model": conv.config.model.value,
            "voice_id": conv.config.voice_id,
            "language": conv.config.language,
            "speed": conv.config.speed
        }
    }


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    if conversation_id not in conversations:
        raise HTTPException(404, "Conversation not found")
    del conversations[conversation_id]
    return {"message": "Conversation deleted"}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    conv_id = request.conversation_id or str(uuid.uuid4())[:8]

    if conv_id not in conversations:
        config = VoiceConfig(**(request.voice_config or {}))
        conversations[conv_id] = Conversation(id=conv_id, config=config)

    conv = conversations[conv_id]

    if request.voice_config:
        conv.config = VoiceConfig(**request.voice_config)

    user_message = Message(role=ConversationRole.USER, content=request.message)
    conv.messages.append(user_message)

    if request.stream:
        return StreamingResponse(
            stream_chat_response(conv, user_message),
            media_type="text/event-stream"
        )

    response_text = await get_llm_response(conv.messages)
    assistant_message = Message(role=ConversationRole.ASSISTANT, content=response_text)
    conv.messages.append(assistant_message)
    conv.updated_at = datetime.now()

    audio_data = await synthesize_speech(response_text, conv.config)
    assistant_message.audio_data = audio_data

    return {
        "conversation_id": conv_id,
        "response": response_text,
        "audio_base64": base64.b64encode(audio_data).decode() if audio_data else None
    }


async def stream_chat_response(conv: Conversation, user_message: Message) -> AsyncGenerator[str, None]:
    full_response = ""
    async for chunk in get_llm_response_stream(conv.messages):
        full_response += chunk
        yield f"data: {json.dumps({'chunk': chunk, 'done': False})}\n\n"

    assistant_message = Message(role=ConversationRole.ASSISTANT, content=full_response)
    conv.messages.append(assistant_message)
    conv.updated_at = datetime.now()

    audio_data = await synthesize_speech(full_response, conv.config)
    assistant_message.audio_data = audio_data

    yield f"data: {json.dumps({'chunk': '', 'done': True, 'audio_base64': base64.b64encode(audio_data).decode() if audio_data else None})}\n\n"


@app.post("/api/tts")
async def text_to_speech(request: TTSRequest):
    config = VoiceConfig(**(request.voice_config or {}))
    audio_data = await synthesize_speech(request.text, config)

    if not audio_data:
        raise HTTPException(500, "TTS synthesis failed")

    return StreamingResponse(
        iter([audio_data]),
        media_type="audio/mpeg",
        headers={"Content-Disposition": "attachment; filename=speech.mp3"}
    )


@app.post("/api/stt")
async def speech_to_text(request: STTRequest):
    audio_bytes = base64.b64decode(request.audio_data)
    text = await transcribe_audio(audio_bytes, request.language)
    return {"text": text, "language": request.language}


@app.post("/api/stt/upload")
async def speech_to_text_upload(file: UploadFile = File(...), language: str = Form("en")):
    audio_bytes = await file.read()
    text = await transcribe_audio(audio_bytes, language)
    return {"text": text, "language": language, "filename": file.filename}


@app.websocket("/ws/{conversation_id}")
async def websocket_endpoint(websocket: WebSocket, conversation_id: str):
    await websocket.accept()

    if conversation_id not in conversations:
        conversations[conversation_id] = Conversation(id=conversation_id)

    conv = conversations[conversation_id]
    active_websockets[conversation_id] = websocket

    try:
        await websocket.send_json({
            "type": "connected",
            "conversation_id": conversation_id
        })

        while True:
            data = await websocket.receive_json()

            if data.get("type") == "chat":
                user_message = Message(role=ConversationRole.USER, content=data["message"])
                conv.messages.append(user_message)

                await websocket.send_json({
                    "type": "user_message",
                    "message": data["message"]
                })

                full_response = ""
                async for chunk in get_llm_response_stream(conv.messages):
                    full_response += chunk
                    await websocket.send_json({
                        "type": "assistant_chunk",
                        "chunk": chunk
                    })

                assistant_message = Message(role=ConversationRole.ASSISTANT, content=full_response)
                conv.messages.append(assistant_message)
                conv.updated_at = datetime.now()

                audio_data = await synthesize_speech(full_response, conv.config)
                assistant_message.audio_data = audio_data

                await websocket.send_json({
                    "type": "assistant_complete",
                    "message": full_response,
                    "audio_base64": base64.b64encode(audio_data).decode() if audio_data else None
                })

            elif data.get("type") == "audio":
                audio_bytes = base64.b64decode(data["audio_data"])
                text = await transcribe_audio(audio_bytes, data.get("language", "en"))

                await websocket.send_json({
                    "type": "transcription",
                    "text": text
                })

                if text and not text.startswith("["):
                    user_message = Message(role=ConversationRole.USER, content=text)
                    conv.messages.append(user_message)

                    full_response = ""
                    async for chunk in get_llm_response_stream(conv.messages):
                        full_response += chunk
                        await websocket.send_json({
                            "type": "assistant_chunk",
                            "chunk": chunk
                        })

                    assistant_message = Message(role=ConversationRole.ASSISTANT, content=full_response)
                    conv.messages.append(assistant_message)
                    conv.updated_at = datetime.now()

                    audio_data = await synthesize_speech(full_response, conv.config)
                    assistant_message.audio_data = audio_data

                    await websocket.send_json({
                        "type": "assistant_complete",
                        "message": full_response,
                        "audio_base64": base64.b64encode(audio_data).decode() if audio_data else None
                    })

            elif data.get("type") == "config":
                conv.config = VoiceConfig(**data["config"])
                await websocket.send_json({
                    "type": "config_updated",
                    "config": data["config"]
                })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.send_json({"type": "error", "message": str(e)})
    finally:
        if conversation_id in active_websockets:
            del active_websockets[conversation_id]


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
