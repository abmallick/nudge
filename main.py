#!/usr/bin/env python3
"""Home Chore Sentinel – main loop.

Captures a frame every 5 minutes from a USB camera, sends it to a local
Ollama instance running gemma3:4b for scene analysis, then drives three
chore-detection tasks via a lightweight SQLite state machine.

Designed for Jetson Orin Nano (8 GB RAM) with ZRAM-aware throttling.
"""

import base64
import gc
import io
import json
import logging
import re
import sys
import threading
import time
from datetime import datetime

import cv2
import psutil
import requests

import database as db
import calendar_helper

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "gemma3:4b"

CAMERA_INDEX = 0
CAPTURE_INTERVAL_SEC = 1 * 60          # 5 minutes
FRAME_SIZE = (640, 640)

LAUNDRY_THRESHOLD_HRS = 48              # 2 days
BEDSHEET_CYCLE_DAYS = 7                  # 7 days

AUDIO_FILE = "no_candy.wav"

MEM_FLOOR_MB = 500                     # pause inference below this
MEM_WAIT_SEC = 60

SYSTEM_PROMPT = (
    "You are a home-monitoring vision model. Analyze the image and respond "
    "with ONLY valid JSON (no markdown, no explanation) using this exact schema:\n"
    '{"dog_on_bed": <bool>, "laundry_detected": <bool>, "bedsheet_description": "<string>"}\n'
    "Rules:\n"
    "- dog_on_bed: true if a dog is on a bed.\n"
    "- laundry_detected: true if clothes are piled on a chair or bed.\n"
    "- bedsheet_description: a short phrase describing the bedsheet's color and pattern "
    '(e.g. "blue floral", "plain white", "grey striped"). '
    'If no bed is visible, use "not visible".'
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("sentinel")

# ---------------------------------------------------------------------------
# Audio (non-blocking)
# ---------------------------------------------------------------------------

def _play_audio(path: str) -> None:
    """Try pygame first, fall back to aplay (common on Jetson)."""
    try:
        import pygame
        pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
    except Exception:
        import subprocess
        subprocess.run(["aplay", path], check=False)


def play_alert(path: str = AUDIO_FILE) -> None:
    threading.Thread(target=_play_audio, args=(path,), daemon=True).start()

# ---------------------------------------------------------------------------
# Camera / Capture
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Ollama Vision Inference
# ---------------------------------------------------------------------------

def query_ollama(image_bytes: bytes) -> dict | None:
    """Send a base64-encoded image to Ollama and return the parsed JSON."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Analyze this image.",
                "images": [b64],
            },
        ],
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.error("Ollama request failed: %s", exc)
        return None

    raw = resp.json().get("message", {}).get("content", "")
    return _parse_response(raw)


def _parse_response(raw: str) -> dict | None:
    """Extract JSON from the model's reply, tolerating markdown fences."""
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`")
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        log.warning("Could not parse Ollama response: %s", raw[:200])
        return None

    if not all(k in data for k in ("dog_on_bed", "laundry_detected", "bedsheet_description")):
        log.warning("Ollama response missing keys: %s", data)
        return None
    return data

# ---------------------------------------------------------------------------
# ZRAM / Memory Guard
# ---------------------------------------------------------------------------

def memory_ok() -> bool:
    avail_mb = psutil.virtual_memory().available / (1024 * 1024)
    if avail_mb < MEM_FLOOR_MB:
        log.warning(
            "Available memory %.0f MB < %d MB floor – throttling",
            avail_mb,
            MEM_FLOOR_MB,
        )
        return False
    return True

# ---------------------------------------------------------------------------
# State-Machine Actions
# ---------------------------------------------------------------------------

def handle_candy(dog_on_bed: bool) -> None:
    if dog_on_bed:
        log.info("DOG ON BED – playing alert")
        play_alert()


def handle_laundry(detected: bool) -> None:
    if detected:
        db.upsert_detection("laundry")
        state = db.get_state("laundry")
        hrs = db.duration_hours("laundry")
        log.info("Laundry tracked for %.1f hrs", hrs)
        if hrs >= LAUNDRY_THRESHOLD_HRS and not state["notified_flag"]:
            log.info("Laundry threshold exceeded – creating calendar event")
            try:
                link = calendar_helper.add_chore_event(
                    summary="Do Laundry",
                    description="Clothes detected on furniture for >48 h.",
                    days_from_now=0,
                )
                log.info("Calendar event created: %s", link)
                # Reset so we don't keep creating events for the same cycle
                db.reset_item("laundry")
            except Exception as exc:
                log.error("Calendar API error: %s", exc)
    else:
        db.reset_item("laundry")


def handle_bedsheet(bedsheet_description: str) -> None:
    desc = bedsheet_description.strip().lower()
    if desc == "not visible":
        log.info("Bed not visible – skipping bedsheet check")
        return

    stored = db.get_description("bedsheet")
    if stored is not None and stored != desc:
        # Different bedsheet detected – reset the timer
        log.info("Bedsheet changed: %r → %r – resetting cycle timer", stored, desc)
        db.reset_item("bedsheet")

    db.upsert_detection("bedsheet", description=desc)
    days = db.duration_hours("bedsheet") / 24
    state = db.get_state("bedsheet")
    log.info("Same bedsheet (%s) for %.1f days", desc, days)
    if days >= BEDSHEET_CYCLE_DAYS and not state["notified_flag"]:
        log.info("Bedsheet cycle exceeded – creating calendar event")
        try:
            link = calendar_helper.add_chore_event(
                summary="Change Bedsheets",
                description=f"Same bedsheet ('{desc}') detected for {days:.1f}+ days.",
                days_from_now=0,
            )
            log.info("Calendar event created: %s", link)
            # Reset so we don't keep creating events for the same cycle
            db.reset_item("bedsheet")
        except Exception as exc:
            log.error("Calendar API error: %s", exc)

# ---------------------------------------------------------------------------
# Main Loop
# ---------------------------------------------------------------------------

def analyze_frame(frame: bytes) -> None:
    result = query_ollama(frame)
    if result is None:
        log.warning("Skipping cycle – inference failed")
        return

    log.info("Inference result: %s", result)

    handle_candy(result["dog_on_bed"])
    handle_laundry(result["laundry_detected"])
    handle_bedsheet(result["bedsheet_description"])

    gc.collect()

def run() -> None:
    log.info("Initializing Home Chore Sentinel …")
    db.init_db()
    log.info("Database ready at %s", db.DB_PATH)
    log.info(
        "Config: capture every %ds | laundry %dh | bedsheet %dd",
        CAPTURE_INTERVAL_SEC,
        LAUNDRY_THRESHOLD_HRS,
        BEDSHEET_CYCLE_DAYS,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log.error("Cannot open camera %d", CAMERA_INDEX)
        return

    last_capture_time = time.time() - CAPTURE_INTERVAL_SEC

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                log.warning("Failed to read frame")
                time.sleep(1)
                continue

            frame_resized = cv2.resize(frame, FRAME_SIZE)

            # Show live feed
            cv2.imshow("Sentinel Live Analysis", frame_resized)

            # Handle GUI events, stop on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                log.info("Live view closed by user")
                break

            now = time.time()
            if now - last_capture_time >= CAPTURE_INTERVAL_SEC:
                if not memory_ok():
                    log.info("Waiting %ds for memory to recover …", MEM_WAIT_SEC)
                    last_capture_time = now - CAPTURE_INTERVAL_SEC + MEM_WAIT_SEC
                    continue

                log.info("Analyzing current frame...")
                last_capture_time = now

                ok, buf = cv2.imencode(".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    frame_bytes = buf.tobytes()
                    threading.Thread(target=analyze_frame, args=(frame_bytes,), daemon=True).start()
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        log.info("Shutting down.")
        sys.exit(0)
