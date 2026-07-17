"""
utils.py — PCL Body Analyser
Shared utilities for all 8 exercise analysis modules.
"""

import os
import cv2
import base64
import subprocess
import numpy as np
import mediapipe as mp
from collections import deque
from typing import Callable, List, Optional


# ── Global: last processed video frames for browser playback ────
_last_video_frames: dict = {"frames": [], "fps": 6.0}

# ── Global: real-time progress tracking per session ─────────────
_progress_store: dict = {}

def set_progress(uid: str, pct: int, label: str = "", done: bool = False, jump_event: dict = None):
    entry = {"pct": pct, "label": label, "done": done}
    if jump_event is not None:
        entry["jump_event"] = jump_event
    _progress_store[uid] = entry

def get_progress(uid: str) -> dict:
    return _progress_store.get(uid, {"pct": 0, "label": "Starting…", "done": False})

def clear_progress(uid: str):
    _progress_store.pop(uid, None)


# ── MediaPipe shortcuts ──────────────────────────────────────────
mp_pose = mp.solutions.pose


# ── Landmark helper ──────────────────────────────────────────────
def get_landmark(landmarks, idx: int):
    lm = landmarks[idx]
    return [lm.x, lm.y, lm.z]


# ── Angle calculation ────────────────────────────────────────────
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle


# ── Draw angle arc overlay ───────────────────────────────────────
COLOR_GOOD = (0, 196, 122)
COLOR_BAD  = (68, 68, 255)

def draw_angle_arc(frame, landmark, angle: float, color=None, bad: bool = False, radius: int = 20):
    h, w = frame.shape[:2]
    cx = int(landmark.x * w)
    cy = int(landmark.y * h)
    draw_color = COLOR_BAD if bad else COLOR_GOOD
    cv2.ellipse(frame, (cx, cy), (radius, radius), 0, 0, int(angle), draw_color, 2)
    cv2.putText(frame, f"{angle:.0f}", (cx + radius + 4, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, draw_color, 2)


# ── Pose drawing (no face landmarks) ────────────────────────────
_FACE_LANDMARK_INDICES = set(range(0, 11))

def draw_pose_skyblue(frame, pose_landmarks):
    if pose_landmarks is None:
        return
    h, w = frame.shape[:2]
    lm = pose_landmarks.landmark
    for connection in mp_pose.POSE_CONNECTIONS:
        s_idx, e_idx = connection
        if s_idx in _FACE_LANDMARK_INDICES or e_idx in _FACE_LANDMARK_INDICES:
            continue
        s = lm[s_idx]; e = lm[e_idx]
        if s.visibility > 0.3 and e.visibility > 0.3:
            cv2.line(frame, (int(s.x*w), int(s.y*h)), (int(e.x*w), int(e.y*h)),
                     (255, 255, 255), 2, cv2.LINE_AA)
    for idx, lmk in enumerate(lm):
        if idx in _FACE_LANDMARK_INDICES:
            continue
        if lmk.visibility > 0.3:
            cx, cy = int(lmk.x * w), int(lmk.y * h)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 0),       -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 6, (180, 180, 180),   1, cv2.LINE_AA)


# ── Frame → Base64 ───────────────────────────────────────────────
def frame_to_b64(frame) -> str:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
    return base64.b64encode(buf).decode("utf-8")


# ── Rolling mean smoother ────────────────────────────────────────
class RollingMean:
    def __init__(self, window: int = 5):
        self._buf = deque(maxlen=window)

    def update(self, value: float) -> float:
        self._buf.append(value)
        return float(np.mean(self._buf))


# ── Video writer helpers ─────────────────────────────────────────
def _ensure_mp4_path(output_path: str) -> str:
    base, ext = os.path.splitext(output_path)
    return base + ".mp4" if ext.lower() != ".mp4" else output_path

def _make_writer(output_path: str, fps: float, width: int, height: int):
    output_path = _ensure_mp4_path(output_path)
    for codec in ("avc1", "H264"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if writer.isOpened():
            print(f"  [CODEC]  {codec} — browser-ready: {output_path}")
            return writer, codec
        writer.release()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    print(f"  [CODEC]  mp4v fallback — FFmpeg re-encode will run after: {output_path}")
    return writer, "mp4v"

def _ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=5, check=True)
        return True
    except Exception:
        return False

def _reencode_h264(src: str, dst: str) -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", src, "-vcodec", "libx264",
             "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", "-an", dst],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300,
        )
        return result.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


# ── Unified video / image processor ─────────────────────────────
def process_video_or_image(
    path: str,
    is_video: bool,
    frame_processor: Callable,
    output_path: Optional[str] = None,
    snap_pcts: Optional[List[float]] = None,
    analysis_skip: int = 2,
    progress_uid: Optional[str] = None,
) -> List[str]:
    if snap_pcts is None:
        snap_pcts = [0.1, 0.3, 0.5, 0.7, 0.9]
    snapshots: List[str] = []

    if not is_video:
        frame = cv2.imread(path)
        if frame is None:
            raise ValueError(f"Could not read image: {path}")
        h, w = frame.shape[:2]
        if max(h, w) > 1280:
            scale = 1280 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        processed = frame_processor(frame, 0, 1)
        if processed is not None:
            frame = processed
        if output_path:
            cv2.imwrite(output_path, frame)
        snapshots.append(frame_to_b64(frame))
        return snapshots

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scale = 1.0
    if max(width, height) > 1280:
        scale  = 1280 / max(width, height)
        width  = int(width  * scale)
        height = int(height * scale)

    writer = temp_path = None
    if output_path:
        output_path = _ensure_mp4_path(output_path)
        writer, used_codec = _make_writer(output_path, fps, width, height)
        if used_codec == "mp4v" and _ffmpeg_available():
            base, _ = os.path.splitext(output_path)
            temp_path = base + "_tmp.mp4"
            writer.release()
            writer, _ = _make_writer(temp_path, fps, width, height)
            print("  [FFMPEG] Available — will re-encode after writing")

    snap_indices     = set(int(p * max(total - 1, 1)) for p in snap_pcts)
    video_fps_target = 6.0
    frame_skip       = max(1, int(fps / video_fps_target))
    MAX_VIDEO_FRAMES = 200
    video_frames_b64 = []
    last_frame       = None
    fc = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (width, height))
        if fc % analysis_skip == 0:
            processed = frame_processor(frame, fc, total)
            if processed is not None:
                frame = processed
            last_frame = frame
        elif last_frame is not None:
            frame = last_frame

        if progress_uid and total > 0 and fc % max(1, total // 100) == 0:
            pct = max(5, min(95, int(fc / total * 90) + 5))
            set_progress(progress_uid, pct, f"Processing frame {fc}/{total}")

        if writer:
            writer.write(frame)
        if fc in snap_indices:
            snapshots.append(frame_to_b64(frame))
        if fc % frame_skip == 0 and len(video_frames_b64) < MAX_VIDEO_FRAMES:
            video_frames_b64.append(frame_to_b64(frame))
        fc += 1

    cap.release()
    if writer:
        writer.release()

    if output_path and temp_path and os.path.exists(temp_path):
        print("  [FFMPEG] Re-encoding mp4v → H.264 …")
        ok = _reencode_h264(temp_path, output_path)
        try:
            os.remove(temp_path)
        except OSError:
            pass
        if ok:
            print("  [FFMPEG] H.264 re-encode successful ✓")
        else:
            print("  [FFMPEG] Re-encode failed — using mp4v fallback")
            if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                try:
                    os.rename(temp_path, output_path)
                except OSError:
                    pass

    while len(snapshots) < len(snap_pcts):
        snapshots.append(snapshots[-1] if snapshots else "")

    _last_video_frames["frames"] = video_frames_b64
    _last_video_frames["fps"]    = video_fps_target
    return snapshots


# ── Wrong-angle logger (no-op — events saved to DB) ─────────────
def save_wrong_angle_log(exercise, session_id, source_filename, wrong_events, log_dir="logs"):
    return