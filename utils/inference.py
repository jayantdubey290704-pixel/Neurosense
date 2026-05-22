"""
Real-Time Human Emotion Recognition System
Inference Engine — inference.py

Handles:
  - Face detection (MediaPipe or OpenCV Haar)
  - Preprocessing pipeline
  - Model inference
  - Multi-face support
  - FPS tracking
"""

import cv2
import numpy as np
import time
from collections import deque
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import tensorflow as tf
import mediapipe as mp

EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
EMOTION_EMOJIS = {
    'Angry':    '😠', 'Disgust': '🤢', 'Fear':    '😨',
    'Happy':    '😊', 'Neutral': '😐', 'Sad':     '😢',
    'Surprise': '😲'
}
EMOTION_COLORS_BGR = {
    'Happy':    (0, 255, 150),
    'Sad':      (255, 180, 0),
    'Angry':    (0, 0, 255),
    'Fear':     (0, 140, 255),
    'Surprise': (0, 230, 255),
    'Neutral':  (180, 180, 180),
    'Disgust':  (0, 200, 80),
}


# ─────────────────────────────────────────────────────────────
# Face Detector  (MediaPipe preferred, OpenCV Haar fallback)
# ─────────────────────────────────────────────────────────────
class FaceDetector:
    def __init__(self, backend: str = 'mediapipe', min_conf: float = 0.6):
        self.backend  = backend
        self.min_conf = min_conf

        if backend == 'mediapipe':
            self._mp_face = mp.solutions.face_detection
            self._detector = self._mp_face.FaceDetection(
                model_selection=0,           # 0 = short-range (≤2m)
                min_detection_confidence=min_conf
            )
        else:  # opencv haar
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self._detector = cv2.CascadeClassifier(cascade_path)

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int,int,int,int]]:
        """
        Returns list of (x, y, w, h) bounding boxes in pixel coords.
        """
        if self.backend == 'mediapipe':
            return self._detect_mediapipe(frame_bgr)
        return self._detect_haar(frame_bgr)

    def _detect_mediapipe(self, frame_bgr):
        rgb   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w  = frame_bgr.shape[:2]
        result = self._detector.process(rgb)
        boxes  = []
        if result.detections:
            for det in result.detections:
                bb   = det.location_data.relative_bounding_box
                x    = max(0, int(bb.xmin * w))
                y    = max(0, int(bb.ymin * h))
                bw   = int(bb.width  * w)
                bh   = int(bb.height * h)
                boxes.append((x, y, bw, bh))
        return boxes

    def _detect_haar(self, frame_bgr):
        gray   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces  = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE
        )
        return [(x,y,w,h) for (x,y,w,h) in faces] if len(faces) > 0 else []

    def __del__(self):
        if self.backend == 'mediapipe':
            try: self._detector.close()
            except: pass


# ─────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────
class FacePreprocessor:
    def __init__(self, target_size: int = 48, mode: str = 'gray'):
        """
        mode: 'gray' for custom CNN, 'rgb' for MobileNet/ResNet
        """
        self.target_size = target_size
        self.mode        = mode

    def process(self, frame_bgr: np.ndarray,
                bbox: Tuple[int,int,int,int]) -> Optional[np.ndarray]:
        """
        Crop face region, resize, normalise and add batch dim.
        Returns None if crop is invalid.
        """
        x, y, w, h = bbox
        # Add padding (20%) around face for better accuracy
        pad_x = int(w * 0.2)
        pad_y = int(h * 0.2)
        H, W  = frame_bgr.shape[:2]

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(W, x + w + pad_x)
        y2 = min(H, y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        face = frame_bgr[y1:y2, x1:x2]

        if self.mode == 'gray':
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face = cv2.equalizeHist(face)             # histogram equalisation
            face = cv2.resize(face, (self.target_size, self.target_size))
            face = face.astype(np.float32) / 255.0
            face = face[np.newaxis, :, :, np.newaxis]  # (1, 48, 48, 1)
        else:
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (self.target_size, self.target_size))
            face = face.astype(np.float32) / 255.0
            face = face[np.newaxis]                    # (1, H, W, 3)

        return face


# ─────────────────────────────────────────────────────────────
# Emotion Predictor
# ─────────────────────────────────────────────────────────────
class EmotionPredictor:
    def __init__(self, model_path: str, target_size: int = 48,
                 input_mode: str = 'gray', smoothing_window: int = 5):
        print(f"[MODEL] Loading from {model_path} …")
        self.model         = tf.keras.models.load_model(model_path)
        self.preprocessor  = FacePreprocessor(target_size, input_mode)
        self.smoothing     = smoothing_window
        self._history: Dict[int, deque] = {}  # per-face prediction history

    def predict(self, frame_bgr: np.ndarray,
                bbox: Tuple[int,int,int,int],
                face_id: int = 0) -> Optional[Dict]:
        """
        Returns dict with keys: emotion, confidence, scores, bbox
        or None if face cannot be processed.
        """
        face_tensor = self.preprocessor.process(frame_bgr, bbox)
        if face_tensor is None:
            return None

        raw_scores = self.model(face_tensor, training=False).numpy()[0]

        # Temporal smoothing: average last N predictions
        if face_id not in self._history:
            self._history[face_id] = deque(maxlen=self.smoothing)
        self._history[face_id].append(raw_scores)
        smoothed = np.mean(self._history[face_id], axis=0)

        top_idx     = int(np.argmax(smoothed))
        top_emotion = EMOTION_LABELS[top_idx]
        confidence  = float(smoothed[top_idx])

        return {
            'emotion':    top_emotion,
            'confidence': confidence,
            'scores':     {EMOTION_LABELS[i]: float(smoothed[i]) for i in range(len(EMOTION_LABELS))},
            'bbox':       bbox,
            'face_id':    face_id,
            'emoji':      EMOTION_EMOJIS[top_emotion],
        }


# ─────────────────────────────────────────────────────────────
# Frame Renderer
# ─────────────────────────────────────────────────────────────
class FrameRenderer:
    FONT       = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SMALL = cv2.FONT_HERSHEY_PLAIN

    @staticmethod
    def draw_face(frame: np.ndarray, result: Dict) -> np.ndarray:
        x, y, w, h  = result['bbox']
        emotion      = result['emotion']
        conf         = result['confidence']
        color        = EMOTION_COLORS_BGR.get(emotion, (255, 255, 255))

        # Main bounding box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Corner accents
        corner = 20
        thick  = 3
        for (cx, cy) in [(x,y), (x+w,y), (x,y+h), (x+w,y+h)]:
            dx = -corner if cx == x+w else corner
            dy = -corner if cy == y+h else corner
            cv2.line(frame, (cx, cy), (cx+dx, cy), color, thick)
            cv2.line(frame, (cx, cy), (cx, cy+dy), color, thick)

        # Label background
        label    = f"{emotion}  {conf*100:.1f}%"
        (lw, lh), _ = cv2.getTextSize(label, FrameRenderer.FONT, 0.65, 2)
        cv2.rectangle(frame, (x, y-lh-16), (x+lw+12, y), color, -1)
        cv2.putText(frame, label, (x+6, y-6),
                    FrameRenderer.FONT, 0.65, (0, 0, 0), 2)

        # Mini bar chart overlay
        bar_x  = x + w + 8
        bar_y0 = y
        bar_h  = max(8, h // (len(EMOTION_LABELS) + 1))
        if bar_x + 80 < frame.shape[1]:
            for i, (emo, score) in enumerate(result['scores'].items()):
                by  = bar_y0 + i * (bar_h + 2)
                bw_ = int(score * 60)
                c   = EMOTION_COLORS_BGR.get(emo, (180,180,180))
                cv2.rectangle(frame, (bar_x, by), (bar_x + bw_, by + bar_h - 2), c, -1)
                cv2.putText(frame, emo[:3], (bar_x - 26, by + bar_h - 2),
                            FrameRenderer.FONT_SMALL, 0.65, (220,220,220), 1)

        return frame

    @staticmethod
    def draw_hud(frame: np.ndarray, fps: float, face_count: int) -> np.ndarray:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (220, 60), (0, 0, 0), -1)
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (8, 22), FrameRenderer.FONT, 0.6, (0, 255, 150), 1)
        cv2.putText(frame, f"Faces: {face_count}",
                    (8, 44), FrameRenderer.FONT, 0.6, (0, 200, 255), 1)
        cv2.putText(frame, "AuraSense v2.4",
                    (w-175, h-12), FrameRenderer.FONT, 0.45, (80, 80, 80), 1)
        return frame


# ─────────────────────────────────────────────────────────────
# Real-time Webcam Loop
# ─────────────────────────────────────────────────────────────
class RealTimeSystem:
    def __init__(self, model_path: str, camera_index: int = 0,
                 detector_backend: str = 'mediapipe'):
        self.detector  = FaceDetector(detector_backend)
        self.predictor = EmotionPredictor(model_path)
        self.renderer  = FrameRenderer()
        self.cam_idx   = camera_index
        self._fps_buf  = deque(maxlen=30)

    def run(self):
        cap = cv2.VideoCapture(self.cam_idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print("[CAM] Press Q to quit, S to save screenshot")

        while True:
            t_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print("[CAM] Cannot read frame — check camera index")
                break

            frame = cv2.flip(frame, 1)  # mirror

            # Face detection
            boxes   = self.detector.detect(frame)
            results = []

            for i, box in enumerate(boxes):
                result = self.predictor.predict(frame, box, face_id=i)
                if result:
                    results.append(result)
                    self.renderer.draw_face(frame, result)

            # FPS
            elapsed = time.perf_counter() - t_start
            self._fps_buf.append(1.0 / max(elapsed, 1e-6))
            fps = np.mean(self._fps_buf)

            self.renderer.draw_hud(frame, fps, len(results))
            cv2.imshow("AuraSense — Real-Time Emotion Recognition  [Q=quit]", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                fname = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(fname, frame)
                print(f"[SAVE] Screenshot → {fname}")

        cap.release()
        cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model',    required=True,  help='Path to saved model directory')
    p.add_argument('--camera',   type=int, default=0)
    p.add_argument('--detector', default='mediapipe', choices=['mediapipe', 'haar'])
    args = p.parse_args()

    system = RealTimeSystem(args.model, args.camera, args.detector)
    system.run()
