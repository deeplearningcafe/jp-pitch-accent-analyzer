import os
import re
import threading
import numpy as np
import soundcard as sc
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Local Audio Recorder API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR = "./data/recorded_audio"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SAMPLE_RATE = 44100

# threading Event to control the recording loop
recording_event = threading.Event()
audio_buffer = []


class StopRequest(BaseModel):
    sentence: str


def record_loop():
    """
    Background task that records system audio in chunks.
    It uses the default speaker's loopback to capture system sound.
    """
    global audio_buffer

    try:
        speaker = sc.default_speaker()
        mic = sc.get_microphone(id=speaker.name, include_loopback=True)

        with mic.recorder(samplerate=SAMPLE_RATE) as recorder:
            while recording_event.is_set():
                # 1024 frames is ~21ms
                data = recorder.record(numframes=1024)
                audio_buffer.append(data)
    except Exception as e:
        print(f"Recording error: {e}")
        recording_event.clear()


@app.post("/start")
def start_recording():
    """Endpoint triggered by extension before playing the video."""
    global audio_buffer

    if recording_event.is_set():
        return {"status": "already recording"}

    audio_buffer = []
    recording_event.set()

    thread = threading.Thread(target=record_loop, daemon=True)
    thread.start()

    return {"status": "recording started"}


@app.post("/stop")
def stop_recording(request: StopRequest):
    """Endpoint triggered by extension after the video segment finishes."""
    global audio_buffer

    if not recording_event.is_set():
        raise HTTPException(status_code=400, detail="Not currently recording")

    recording_event.clear()

    if not audio_buffer:
        raise HTTPException(status_code=400, detail="No audio was captured")

    audio_data = np.concatenate(audio_buffer, axis=0)

    safe_name = re.sub(r'[\\/*?:"<>|]', "", request.sentence).strip()
    if not safe_name:
        safe_name = "unnamed_recording"

    filepath = os.path.join(OUTPUT_DIR, f"{safe_name}.wav")

    sf.write(filepath, audio_data, SAMPLE_RATE)

    return {"status": "success", "file": filepath, "sentence": request.sentence}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
