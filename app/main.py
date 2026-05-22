"""
Real-Time Human Emotion Recognition System
FastAPI Backend — main.py

Endpoints:
  GET  /                   → Serve frontend
  POST /predict/image      → Single image emotion prediction
  POST /predict/text       → Text sentiment → emotion mapping
  POST /predict/voice      → Audio emotion analysis
  WS   /ws/stream          → Real-time webcam WebSocket stream
  GET  /analytics/session  → Session statistics
  GET  /health             → Health check
"""

import cv2
import numpy as np
import base64
import json
import time
import asyncio
from pathlib import Path
from typing import Optional, List
from datetime import datetime
from collections import deque, defaultdict

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.requests import Request

import tensorflow as tf
from transformers import pipeline as hf_pipeline  # for text emotion

# Local
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.inference import FaceDetector, EmotionPredictor, FrameRenderer
from models.emotion_cnn import EMOTION_LABELS

# ─── App setup ───────────────────────────────────────────────
app = FastAPI(
    title="NEUROSENSE — Emotion Recognition API",
    description="Real-time multimodal emotion recognition powered by deep learning",
    version="2.4.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

STATIC_DIR    = Path(__file__).parent / "static"
TEMPLATE_DIR  = Path(__file__).parent / "templates"
MODEL_PATH    = Path(__file__).parent.parent / "models" / "saved" / "emotion_model"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

# ─── Global state ────────────────────────────────────────────
class AppState:
    predictor:  Optional[EmotionPredictor] = None
    detector:   Optional[FaceDetector]     = None
    renderer:   FrameRenderer              = FrameRenderer()
    text_model                             = None
    session:    dict                       = {
        'frames': 0,
        'faces':  0,
        'history': deque(maxlen=500),
        'dist':    defaultdict(int),
        'start':   None,
    }

state = AppState()


@app.on_event("startup")
async def startup():
    """Load model on server startup."""
    state.detector = FaceDetector('mediapipe')
    try:
        state.predictor = EmotionPredictor(str(MODEL_PATH))
        print("[API] Emotion model loaded ✓")
    except Exception as e:
        print(f"[API] WARNING: Could not load model ({e}). Using mock predictions.")

    # Optional: load HuggingFace text emotion model
    try:
        state.text_model = hf_pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None
        )
        print("[API] Text emotion model loaded ✓")
    except Exception:
        print("[API] Text model unavailable — using rule-based fallback")

    state.session['start'] = datetime.now().isoformat()


# ─────────────────────────────────────────────────────────────
# REST Endpoints
# ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    return {
        "status":      "ok",
        "model_loaded": state.predictor is not None,
        "timestamp":   datetime.now().isoformat(),
        "version":     "2.4.1"
    }


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    """
    Accept a JPEG/PNG image, run face detection + emotion prediction.
    Returns list of face results.
    """
    data   = await file.read()
    arr    = np.frombuffer(data, np.uint8)
    frame  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "Cannot decode image"}, status_code=400)

    results = _process_frame(frame)
    return {"faces": results, "count": len(results)}


@app.post("/predict/base64")
async def predict_base64(payload: dict):
    """
    Accept a base64-encoded JPEG frame (from browser webcam capture).
    Used by the WebSocket alternative for low-latency setups.
    """
    b64  = payload.get("image", "").split(",")[-1]
    data = base64.b64decode(b64)
    arr  = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "Bad image"}, status_code=400)

    results    = _process_frame(frame)
    annotated  = _encode_frame(frame)
    return {"faces": results, "annotated_frame": annotated, "count": len(results)}


@app.post("/predict/text")
async def predict_text(payload: dict):
    """
    Text → emotion using HuggingFace DistilRoBERTa or rule-based fallback.
    """
    text = payload.get("text", "").strip()
    if not text:
        return JSONResponse({"error": "No text provided"}, status_code=400)

    if state.text_model:
        raw    = state.text_model(text)[0]
        scores = {r['label'].capitalize(): round(r['score'], 4) for r in raw}
        top    = max(scores, key=scores.get)
    else:
        scores, top = _rule_based_sentiment(text)

    return {
        "text":     text,
        "emotion":  top,
        "scores":   scores,
        "method":   "transformer" if state.text_model else "rule-based"
    }


@app.post("/predict/voice")
async def predict_voice(file: UploadFile = File(...)):
    """
    Audio emotion analysis using librosa feature extraction.
    In a full deployment, replace with SpeechBrain or openSMILE.
    """
    try:
        import librosa
        data       = await file.read()
        audio, sr  = librosa.load(data, sr=22050, mono=True)
        features   = _extract_audio_features(audio, sr)
        # Placeholder — replace with trained audio model
        emotion    = _mock_audio_predict(features)
        return {"emotion": emotion, "method": "librosa-features"}
    except ImportError:
        return JSONResponse(
            {"error": "librosa not installed. Run: pip install librosa"},
            status_code=501
        )


@app.get("/analytics/session")
async def session_analytics():
    sess = state.session
    elapsed = 0
    if sess['start']:
        from datetime import datetime as dt
        elapsed = (dt.now() - dt.fromisoformat(sess['start'])).seconds

    return {
        "frames":    sess['frames'],
        "faces":     sess['faces'],
        "elapsed_s": elapsed,
        "dist":      dict(sess['dist']),
        "history":   list(sess['history'])[-20:],
        "dominant":  max(sess['dist'], key=sess['dist'].get) if sess['dist'] else "Neutral"
    }


@app.post("/analytics/reset")
async def reset_session():
    state.session['frames'] = 0
    state.session['faces']  = 0
    state.session['history'].clear()
    state.session['dist'].clear()
    state.session['start'] = datetime.now().isoformat()
    return {"status": "reset"}


# ─────────────────────────────────────────────────────────────
# WebSocket — Real-time streaming
# ─────────────────────────────────────────────────────────────
@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket):
    """
    Bidirectional WebSocket:
      Client sends: { "frame": "<base64 jpeg>" }
      Server sends: { "faces": [...], "annotated": "<base64>", "fps": float }
    """
    await ws.accept()
    fps_buf = deque(maxlen=30)

    try:
        while True:
            data  = await ws.receive_text()
            msg   = json.loads(data)
            t0    = time.perf_counter()

            b64   = msg.get("frame", "").split(",")[-1]
            raw   = base64.b64decode(b64)
            arr   = np.frombuffer(raw, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            if frame is None:
                await ws.send_text(json.dumps({"error": "bad frame"}))
                continue

            results = _process_frame(frame)

            # Draw overlays on frame
            for r in results:
                state.renderer.draw_face(frame, r)

            fps_buf.append(1.0 / max(time.perf_counter() - t0, 1e-6))
            fps = float(np.mean(fps_buf))
            state.renderer.draw_hud(frame, fps, len(results))

            annotated = _encode_frame(frame)

            await ws.send_text(json.dumps({
                "faces":     results,
                "annotated": annotated,
                "fps":       round(fps, 1),
                "ts":        time.time()
            }))

    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        print(f"[WS] Error: {e}")


# ─────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────
def _process_frame(frame: np.ndarray) -> List[dict]:
    state.session['frames'] += 1
    boxes   = state.detector.detect(frame)
    results = []

    for i, box in enumerate(boxes):
        if state.predictor:
            result = state.predictor.predict(frame, box, face_id=i)
        else:
            result = _mock_prediction(box, i)

        if result:
            results.append(result)
            state.session['faces'] += 1
            state.session['dist'][result['emotion']] += 1
            state.session['history'].append({
                'emotion':    result['emotion'],
                'confidence': result['confidence'],
                'ts':         time.time()
            })

    return results


def _encode_frame(frame: np.ndarray, quality: int = 80) -> str:
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _mock_prediction(box, face_id: int) -> dict:
    """Fake predictions for demo without a trained model."""
    scores  = np.random.dirichlet(np.ones(len(EMOTION_LABELS)))
    top_idx = int(np.argmax(scores))
    emotion = EMOTION_LABELS[top_idx]
    return {
        'emotion':    emotion,
        'confidence': float(scores[top_idx]),
        'scores':     {EMOTION_LABELS[i]: float(scores[i]) for i in range(len(EMOTION_LABELS))},
        'bbox':       box,
        'face_id':    face_id,
        'emoji':      {'Angry':'😠','Disgust':'🤢','Fear':'😨','Happy':'😊',
                       'Neutral':'😐','Sad':'😢','Surprise':'😲'}[emotion]
    }


def _rule_based_sentiment(text: str):
    text_lower = text.lower()
    keyword_map = {
        'Happy':    ['happy', 'joy', 'great', 'love', 'excited', 'wonderful', 'amazing'],
        'Sad':      ['sad', 'depress', 'miss', 'alone', 'cry', 'grief', 'unhappy'],
        'Angry':    ['angry', 'hate', 'furious', 'rage', 'mad', 'frustrat'],
        'Fear':     ['fear', 'scared', 'afraid', 'anxious', 'panic', 'terror'],
        'Surprise': ['wow', 'shocked', 'surprised', 'unexpected', 'sudden'],
        'Disgust':  ['disgust', 'gross', 'awful', 'horrible', 'repuls'],
        'Neutral':  [],
    }
    counts = {emo: sum(1 for kw in kws if kw in text_lower) for emo, kws in keyword_map.items()}
    top    = max(counts, key=lambda e: counts[e]) if max(counts.values()) > 0 else 'Neutral'
    total  = sum(counts.values()) or 1
    scores = {e: round(c / total, 3) for e, c in counts.items()}
    return scores, top


def _extract_audio_features(audio, sr):
    import librosa
    mfcc    = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    chroma  = librosa.feature.chroma_stft(y=audio, sr=sr)
    mel     = librosa.feature.melspectrogram(y=audio, sr=sr)
    return {
        'mfcc_mean': mfcc.mean(axis=1).tolist(),
        'chroma_mean': chroma.mean(axis=1).tolist(),
        'mel_mean': mel.mean(axis=1).tolist(),
    }


def _mock_audio_predict(features: dict) -> str:
    return np.random.choice(['Happy', 'Neutral', 'Sad', 'Angry'])


# ─────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
