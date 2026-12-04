"""Password-protected live browser-camera app.

Run locally with: uvicorn dashboard:app --host 127.0.0.1 --port 8000
Camera frames are sent over a WebSocket and processed in memory; they are not saved.
"""
import asyncio
import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketDisconnect
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import detect as D


LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
INDEX_FILE = ROOT / "index.html"
SESSION_COOKIE = "drowsy_session"
SESSION_LIFETIME_SECONDS = 12 * 60 * 60
MAX_FRAME_BYTES = 1_500_000
MAX_ACTIVE_STREAMS = 1
ACTIVE_STREAMS = threading.BoundedSemaphore(MAX_ACTIVE_STREAMS)
VALID_MODES = set(D.MODES)

app = FastAPI(title="Live Drowsiness Monitor", docs_url=None, redoc_url=None, openapi_url=None)


class LoginRequest(BaseModel):
    password: str = Field(min_length=16, max_length=256)


def _session_config():
    password = os.environ.get("APP_PASSWORD", "")
    secret = os.environ.get("SESSION_SECRET", "")
    if len(password) < 16 or len(secret) < 32:
        raise HTTPException(
            status_code=503,
            detail="The app administrator must configure APP_PASSWORD and SESSION_SECRET.",
        )
    return password, secret


def _make_session_token(secret, now=None):
    expires = int(time.time() if now is None else now) + SESSION_LIFETIME_SECONDS
    payload = f"{expires}:{secrets.token_urlsafe(24)}".encode("utf-8")
    signature = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    encoded_payload = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    encoded_signature = base64.urlsafe_b64encode(signature).decode("ascii").rstrip("=")
    return f"{encoded_payload}.{encoded_signature}"


def _valid_session_token(token, secret, now=None):
    if not token or len(token) > 512:
        return False
    try:
        encoded_payload, encoded_signature = token.split(".", 1)
        payload = base64.urlsafe_b64decode(
            (encoded_payload + "=" * (-len(encoded_payload) % 4)).encode("ascii")
        )
        signature = base64.urlsafe_b64decode(
            (encoded_signature + "=" * (-len(encoded_signature) % 4)).encode("ascii")
        )
        expected = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected):
            return False
        expires_text, nonce = payload.decode("utf-8").split(":", 1)
        expires = int(expires_text)
        current_time = int(time.time() if now is None else now)
        return bool(nonce) and current_time < expires <= current_time + SESSION_LIFETIME_SECONDS
    except (ValueError, UnicodeDecodeError, UnicodeEncodeError, binascii.Error):
        return False


def _same_origin(origin, host):
    if not origin or not host:
        return False
    parsed = urlsplit(origin)
    return parsed.scheme in ("http", "https") and parsed.netloc.lower() == host.lower()


def _local_demo_enabled(client_host, host):
    if os.environ.get("LOCAL_DEMO_MODE", "").lower() != "true" or not client_host or not host:
        return False
    try:
        client_is_loopback = ipaddress.ip_address(client_host).is_loopback
        hostname = urlsplit(f"//{host}").hostname
        host_is_loopback = hostname == "localhost"
        if hostname and not host_is_loopback:
            host_is_loopback = ipaddress.ip_address(hostname).is_loopback
        return client_is_loopback and host_is_loopback
    except ValueError:
        return False


def _has_valid_session(token, client_host=None, host=None):
    if _local_demo_enabled(client_host, host):
        return True
    try:
        _, secret = _session_config()
    except HTTPException:
        return False
    return _valid_session_token(token, secret)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
async def index():
    return FileResponse(INDEX_FILE, media_type="text/html")


@app.get("/healthz")
async def health(request: Request):
    if not INDEX_FILE.is_file() or not (ROOT / "eye_cnn.onnx").is_file():
        return JSONResponse({"status": "not_ready"}, status_code=503)
    client_host = request.client.host if request.client else None
    if not _local_demo_enabled(client_host, request.headers.get("host")):
        try:
            _session_config()
        except HTTPException:
            return JSONResponse({"status": "missing_configuration"}, status_code=503)
    return {"status": "ok"}


@app.get("/api/session")
async def session_status(request: Request):
    client_host = request.client.host if request.client else None
    local_demo = _local_demo_enabled(client_host, request.headers.get("host"))
    return {
        "authenticated": _has_valid_session(
            request.cookies.get(SESSION_COOKIE), client_host, request.headers.get("host")
        ),
        "local_demo": local_demo,
    }


@app.post("/api/login")
async def login(data: LoginRequest, request: Request):
    if not _same_origin(request.headers.get("origin"), request.headers.get("host")):
        raise HTTPException(status_code=403, detail="Invalid request origin.")
    password, secret = _session_config()
    if not hmac.compare_digest(data.password.encode("utf-8"), password.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Incorrect password.")

    response = JSONResponse({"authenticated": True})
    response.set_cookie(
        SESSION_COOKIE,
        _make_session_token(secret),
        max_age=SESSION_LIFETIME_SECONDS,
        httponly=True,
        secure=os.environ.get("COOKIE_SECURE", "false").lower() == "true",
        samesite="strict",
        path="/",
    )
    return response


@app.post("/api/logout")
async def logout(request: Request):
    if not _same_origin(request.headers.get("origin"), request.headers.get("host")):
        raise HTTPException(status_code=403, detail="Invalid request origin.")
    response = JSONResponse({"authenticated": False})
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="strict")
    return response


class DrowsinessProcessor:
    def __init__(self):
        face_model = ROOT / "face_landmarker.task"
        if not face_model.is_file():
            urllib.request.urlretrieve(D.FACE_URL, str(face_model))

        self.face_finder = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            )
        )
        self.cnn = onnxruntime.InferenceSession(
            str(ROOT / "eye_cnn.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.timers = D.Timers()
        self.mode = D.MODE
        self.ear_limit = D.EAR_LIMIT
        self.mar_limit = D.MAR_LIMIT
        self.yawn_seconds = D.YAWN_SECONDS
        self.last_timestamp_ms = 0
        self.calibrating = False
        self.calibration_started = 0.0
        self.calibration_samples = []
        self.calibration_message = ""

    def configure(self, message):
        mode = message.get("mode", self.mode)
        if mode in VALID_MODES:
            self.mode = mode
        for key, attribute, low, high in (
            ("ear_limit", "ear_limit", 0.05, 0.25),
            ("mar_limit", "mar_limit", 0.30, 1.00),
            ("yawn_seconds", "yawn_seconds", 0.8, 3.0),
        ):
            try:
                value = float(message.get(key, getattr(self, attribute)))
            except (TypeError, ValueError):
                continue
            setattr(self, attribute, float(np.clip(value, low, high)))

    def start_calibration(self):
        self.calibrating = True
        self.calibration_started = time.monotonic()
        self.calibration_samples = []
        self.calibration_message = ""

    def process_jpeg(self, jpeg_bytes):
        if not jpeg_bytes or len(jpeg_bytes) > MAX_FRAME_BYTES:
            return {"type": "error", "message": "Frame is empty or too large."}

        encoded = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            return {"type": "error", "message": "Could not decode camera frame."}

        height, width = frame.shape[:2]
        if width > 640:
            frame = cv2.resize(frame, (640, int(height * 640 / width)))
            height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        now = time.monotonic()
        timestamp_ms = int(now * 1000)
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms

        result = self.face_finder.detect_for_video(
            mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            ),
            timestamp_ms,
        )

        ear = mar = p_open = None
        eyes_closed = mouth_open = False
        if result.face_landmarks:
            face = result.face_landmarks[0]
            left_eye = D.eye_points(face, D.LEFT_EYE, width, height)
            right_eye = D.eye_points(face, D.RIGHT_EYE, width, height)
            ear = float((D.eye_aspect_ratio(left_eye) + D.eye_aspect_ratio(right_eye)) / 2)
            mar = float(D.mouth_aspect_ratio(face, width, height))
            probabilities = [
                probability
                for probability in (
                    D.prob_open(self.cnn, gray, left_eye),
                    D.prob_open(self.cnn, gray, right_eye),
                )
                if probability is not None
            ]
            p_open = float(np.mean(probabilities)) if probabilities else None
            eyes_closed = D.eyes_closed(self.mode, ear, p_open, self.ear_limit)
            mouth_open = mar > self.mar_limit

        level = self.timers.update(
            now,
            eyes_closed,
            0.0 if mar is None else mar,
            self.mar_limit,
            self.yawn_seconds,
        )

        if self.calibrating and ear is not None:
            self.calibration_samples.append(ear)
            if now - self.calibration_started >= D.CALIBRATION_SECONDS:
                if len(self.calibration_samples) >= 5:
                    self.ear_limit = round(
                        D.calibrated_ear_limit(
                            self.calibration_samples,
                            fallback=self.ear_limit,
                        ),
                        2,
                    )
                    self.calibration_message = f"Calibrated EAR threshold: {self.ear_limit:.3f}"
                else:
                    self.calibration_message = "Not enough face samples; keep your face visible and retry."
                self.calibrating = False

        calibration_message = self.calibration_message
        self.calibration_message = ""
        return {
            "type": "result",
            "level": level if result.face_landmarks else "NO FACE",
            "ear": ear,
            "mar": mar,
            "p_open": p_open,
            "eyes_closed": eyes_closed,
            "mouth_open": mouth_open,
            "yawns": self.timers.yawns,
            "yawn_detected": self.timers.counted,
            "ear_limit": self.ear_limit,
            "calibrating": self.calibrating,
            "calibration_message": calibration_message,
        }

    def close(self):
        self.face_finder.close()


@app.websocket("/ws")
async def camera_stream(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    host = websocket.headers.get("host")
    client_host = websocket.client.host if websocket.client else None
    if not _same_origin(origin, host) or not _has_valid_session(
        websocket.cookies.get(SESSION_COOKIE), client_host, host
    ):
        await websocket.close(code=1008, reason="Authentication or origin check failed.")
        return

    if not ACTIVE_STREAMS.acquire(blocking=False):
        await websocket.close(code=1013, reason="The demo is at its active-stream limit.")
        return

    processor = None
    try:
        processor = await run_in_threadpool(DrowsinessProcessor)
        await websocket.accept()
        await websocket.send_json({"type": "connected"})
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("text") is not None:
                try:
                    command = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Invalid command."})
                    continue
                if command.get("type") == "configure":
                    processor.configure(command)
                elif command.get("type") == "calibrate":
                    processor.start_calibration()
                    await websocket.send_json({"type": "calibrating"})
                continue
            jpeg_bytes = message.get("bytes")
            if jpeg_bytes is None:
                continue
            result = await run_in_threadpool(processor.process_jpeg, jpeg_bytes)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        LOGGER.info("Camera client disconnected.")
    finally:
        if processor is not None:
            await run_in_threadpool(processor.close)
        ACTIVE_STREAMS.release()
