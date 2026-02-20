"""CLARA backend - FastAPI app with WebSocket support."""
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import List

# Ensure backend directory is on path when run as script
_BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_BACKEND_DIR))

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

import config
from config import HOST, PORT, FRONTEND_URL
from core import AudioPipeline, Brain
from core.audio_pipeline import (
    AudioPipelineError,
    SpeakError,
    SpeechStartTimeoutError,
    TranscriptionError,
)

logger = logging.getLogger(__name__)

INITIAL_CLARA_MESSAGE = {"id": "0", "role": "clara", "text": "Hello! I am CLARA. How can I help you today?"}
FALLBACK_MESSAGE = "Something went wrong. Please try again."
NO_SPEECH_MESSAGE = "I didn't hear you. Please try again."


async def voice_loop(websocket: WebSocket, audio: AudioPipeline, brain: Brain, language_code: str, cancel_event: asyncio.Event) -> None:
    messages: List[dict] = [dict(INITIAL_CLARA_MESSAGE)]
    msg_id = 1

    async def send_payload_async(is_listening: bool) -> None:
        try:
            await websocket.send_json({"state": 5, "payload": {"messages": messages, "isListening": is_listening}})
        except Exception:
            pass

    while not cancel_event.is_set():
        try:
            await send_payload_async(True)
        except Exception:
            break
        audio_path: str | None = None
        try:
            audio_path = await audio.record_audio()
        except SpeechStartTimeoutError:
            messages.append({"id": f"c-{msg_id}", "role": "clara", "text": NO_SPEECH_MESSAGE})
            msg_id += 1
            try:
                await send_payload_async(True)
            except Exception:
                break
            continue
        except (AudioPipelineError, OSError) as e:
            logger.warning("Record error: %s", e)
            messages.append({"id": f"c-{msg_id}", "role": "clara", "text": FALLBACK_MESSAGE})
            msg_id += 1
            try:
                await send_payload_async(True)
            except Exception:
                break
            continue
        if cancel_event.is_set():
            break
        try:
            await send_payload_async(False)
        except Exception:
            break
        try:
            transcript = await audio.transcribe(audio_path, language_code)
        except (TranscriptionError, Exception) as e:
            logger.warning("Transcribe error: %s", e)
            messages.append({"id": f"c-{msg_id}", "role": "clara", "text": FALLBACK_MESSAGE})
            msg_id += 1
            try:
                await send_payload_async(True)
            except Exception:
                break
            continue
        user_text = (transcript.get("text") or "").strip()
        if not user_text:
            try:
                await send_payload_async(True)
            except Exception:
                break
            continue
        messages.append({"id": f"u-{msg_id}", "role": "user", "text": user_text})
        msg_id += 1
        try:
            await send_payload_async(False)
        except Exception:
            break
        try:
            reply = await brain.think(user_text, language_code)
        except Exception as e:
            logger.warning("Think error: %s", e)
            reply = FALLBACK_MESSAGE
        messages.append({"id": f"c-{msg_id}", "role": "clara", "text": reply})
        msg_id += 1
        try:
            await send_payload_async(False)
        except Exception:
            break
        try:
            await audio.speak(reply, language_code)
        except (SpeakError, Exception) as e:
            logger.warning("Speak error: %s", e)
        if cancel_event.is_set():
            break
        try:
            await send_payload_async(True)
        except Exception:
            break

app = FastAPI(title="CLARA Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:5173", "http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "service": "CLARA"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.websocket("/ws/clara")
async def websocket_clara(websocket: WebSocket):
    await websocket.accept()
    audio = AudioPipeline(config)
    brain = Brain(config)
    cancel_voice: asyncio.Event | None = None
    voice_task: asyncio.Task | None = None
    voice_active = False

    try:
        # FRONT-Clara-1 expects { state: number, payload?: any }
        await websocket.send_json({"state": 0, "payload": None})
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data) if data else {}
                action = msg.get("action")
                if action == "wake":
                    await websocket.send_json({"state": 3, "payload": None})
                elif action == "language_selected":
                    await websocket.send_json({"state": 4, "payload": None})
                elif action == "back":
                    if voice_active and cancel_voice is not None and voice_task is not None:
                        cancel_voice.set()
                        voice_task.cancel()
                        try:
                            await voice_task
                        except asyncio.CancelledError:
                            pass
                        voice_active = False
                    await websocket.send_json({"state": 4, "payload": None})
                elif action == "menu_select":
                    id_ = msg.get("id")
                    if id_ == "voice" and not voice_active:
                        language_code = msg.get("languageCode", "en")
                        await websocket.send_json({
                            "state": 5,
                            "payload": {
                                "messages": [INITIAL_CLARA_MESSAGE],
                                "isListening": True,
                            },
                        })
                        cancel_voice = asyncio.Event()
                        voice_task = asyncio.create_task(
                            voice_loop(websocket, audio, brain, language_code, cancel_voice)
                        )
                        voice_active = True

                        def _done(t: asyncio.Task) -> None:
                            nonlocal voice_active
                            voice_active = False
                            try:
                                t.result()
                            except (asyncio.CancelledError, Exception):
                                pass

                        voice_task.add_done_callback(_done)
                    elif id_ == "voice":
                        await websocket.send_json({"state": 5, "payload": msg})
                    else:
                        await websocket.send_json({"state": 4, "payload": msg})
                else:
                    await websocket.send_json({"state": 4, "payload": msg})
            except Exception:
                await websocket.send_json({"state": 0, "payload": None})
    except Exception as e:
        try:
            await websocket.send_json({"state": -1, "payload": {"error": str(e)}})
        except Exception:
            pass
    finally:
        if cancel_voice is not None:
            cancel_voice.set()
        if voice_task is not None and not voice_task.done():
            voice_task.cancel()
            try:
                await voice_task
            except asyncio.CancelledError:
                pass
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
