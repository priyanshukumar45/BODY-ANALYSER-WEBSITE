import os
import cv2
import numpy as np
from collections import deque

try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

from utils import (
    process_video_or_image,
    save_wrong_angle_log,
    set_progress,
    frame_to_b64,
)
from hud_overlay import draw_footer_hud, draw_pcl_logo

# ── CHANGE 1: YOLOv8s-pose (was yolov8n-pose) ─────────────────────────────
YOLO_MODEL_PATH = "yolov8s-pose.pt"   # upgraded: better ankle keypoint stability
PIXEL_TO_METER  = 0.00933             # fallback only (used when homography unavailable)

# ── Thresholds ────────────────────────────────────────────────────────────────
AIRBORNE_THRESHOLD_PX           = 28
LANDING_CONFIRM_FRAMES          = 4
MIN_GROUND_FRAMES               = 8
MIN_AIRBORNE_FRAMES             = 5
MIN_FRAMES_BEFORE_LANDING_CHECK = 5
SMOOTHING                       = 5
CONFIDENCE                      = 0.25

LANDING_RETURN_FACTOR = 1.5
MIN_PX_DIST_FRACTION  = 0.05
MAX_JUMP_M            = 9.0
MIN_JUMP_M            = 0.20
MAX_AIRBORNE_MS       = 1200
SAFETY_EXIT_FACTOR    = 1.2
COOLDOWN_FACTOR       = 0.4

SKELETON_COLOR   = (255, 255, 255)
JOINT_COLOR      = (0, 0, 0)
DIST_LINE_COLOR  = (0, 255, 255)
TAKEOFF_COLOR    = (0, 165, 255)
LANDING_COLOR    = (255, 100, 255)
HOMO_POINT_COLOR = (0, 255, 0)
ARUCO_COLOR      = (0, 200, 255)     # ArUco marker highlight color

SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

STATE_GROUNDED = "GROUNDED"
STATE_AIRBORNE = "AIRBORNE"
STATE_LANDED   = "LANDED"

# ─────────────────────────────────────────────────────────────────────────────
# CHANGE 2: ArUco auto-detection helpers
# ─────────────────────────────────────────────────────────────────────────────

# ArUco marker IDs → real-world positions (metres) on the ground plane.
# Default layout: 4 markers in a rectangle, 3m × 0.5m
#
#   ID=0 (0,0) ──────── ID=1 (3,0)
#     |                      |
#   ID=2 (0,0.5) ────── ID=3 (3,0.5)
#
# Override this dict if your physical layout is different.
DEFAULT_ARUCO_WORLD_PTS = {
    0: (0.0, 0.0),
    1: (3.0, 0.0),
    2: (0.0, 0.5),
    3: (3.0, 0.5),
}

def detect_aruco_markers(frame, aruco_world_pts=None):
    """
    Detect ArUco markers (DICT_4X4_50) in a frame and return matching
    image_pts / world_pts lists suitable for build_homography().

    Parameters
    ----------
    frame          : BGR numpy array
    aruco_world_pts: dict {marker_id: (X_m, Y_m)} — override DEFAULT if needed

    Returns
    -------
    image_pts : list of (x, y) pixel coords  — None if < 4 markers found
    world_pts : list of (X, Y) world coords  — None if < 4 markers found
    corners   : raw ArUco corners (for drawing)
    ids       : raw ArUco ids    (for drawing)
    """
    if aruco_world_pts is None:
        aruco_world_pts = DEFAULT_ARUCO_WORLD_PTS

    aruco_dict   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector     = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)

    image_pts = []
    world_pts = []

    if ids is not None:
        for corner, mid in zip(corners, ids.flatten()):
            if mid in aruco_world_pts:
                cx = float(corner[0][:, 0].mean())
                cy = float(corner[0][:, 1].mean())
                image_pts.append((cx, cy))
                world_pts.append(aruco_world_pts[mid])

    if len(image_pts) >= 4:
        return image_pts, world_pts, corners, ids
    return None, None, corners, ids


def draw_aruco_overlay(frame, corners, ids, image_pts, world_pts):
    """
    Draw detected ArUco markers with IDs and world-coordinate labels.
    """
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    if image_pts and world_pts:
        for (px, py), (wx, wy) in zip(image_pts, world_pts):
            cv2.circle(frame, (int(px), int(py)), 8, ARUCO_COLOR, -1)
            cv2.circle(frame, (int(px), int(py)), 10, (0, 0, 0), 2)
            label = f"({wx:.1f},{wy:.1f})m"
            cv2.putText(frame, label,
                        (int(px) + 12, int(py) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, ARUCO_COLOR, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# CHANGE 3: Homography accuracy validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_homography(H, image_pts, world_pts, tolerance_m=0.03):
    """
    Validate homography accuracy by re-projecting each image_pt through H
    and comparing to its known world_pt.

    Parameters
    ----------
    H           : 3×3 homography matrix
    image_pts   : list of (x, y) pixel coords used to build H
    world_pts   : list of (X, Y) world coords (ground truth)
    tolerance_m : acceptable max error in metres (default 3 cm)

    Returns
    -------
    report : dict with keys:
        valid         – bool   : all errors within tolerance
        max_error_m   – float  : worst reprojection error (metres)
        mean_error_m  – float  : mean reprojection error (metres)
        per_point     – list   : error per calibration point
        message       – str    : human-readable summary
    """
    errors = []
    per_point = []

    for (px, py), (wx, wy) in zip(image_pts, world_pts):
        pt      = np.array([[[float(px), float(py)]]], dtype=np.float32)
        proj    = cv2.perspectiveTransform(pt, H)[0][0]
        err     = float(np.linalg.norm(proj - np.array([wx, wy])))
        errors.append(err)
        per_point.append({
            "image_pt"  : (round(px, 1), round(py, 1)),
            "expected_m": (wx, wy),
            "got_m"     : (round(float(proj[0]), 3), round(float(proj[1]), 3)),
            "error_m"   : round(err, 4),
        })

    max_err  = max(errors)
    mean_err = sum(errors) / len(errors)
    valid    = max_err <= tolerance_m

    message = (
        f"✅ Homography OK — max error {max_err*100:.1f} cm, mean {mean_err*100:.1f} cm"
        if valid else
        f"⚠️  Homography POOR — max error {max_err*100:.1f} cm (limit {tolerance_m*100:.0f} cm). "
        f"Check marker placement or re-run calibration."
    )

    return {
        "valid"       : valid,
        "max_error_m" : round(max_err,  4),
        "mean_error_m": round(mean_err, 4),
        "per_point"   : per_point,
        "message"     : message,
    }


def print_homography_report(report):
    """Pretty-print the validation report to stdout (useful during development)."""
    print("\n── Homography Validation ─────────────────────────────")
    print(report["message"])
    for i, p in enumerate(report["per_point"]):
        status = "✓" if p["error_m"] <= 0.03 else "✗"
        print(f"  P{i+1} {status}  img{p['image_pt']} "
              f"→ expected {p['expected_m']} | got {p['got_m']} "
              f"| err {p['error_m']*100:.2f} cm")
    print("──────────────────────────────────────────────────────\n")


# ─────────────────────────────────────────────────────────────────────────────
# Homography build / map helpers  (unchanged logic, kept for completeness)
# ─────────────────────────────────────────────────────────────────────────────

def build_homography(image_pts, world_pts):
    if image_pts is None or world_pts is None:
        return None
    src = np.array(image_pts, dtype=np.float32)
    dst = np.array(world_pts,  dtype=np.float32)
    if src.shape[0] < 4 or src.shape != dst.shape:
        return None
    H, status = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None or status is None or status.sum() < 4:
        return None
    return H


def pixel_to_world(H, pixel_pt):
    if H is None:
        return None
    pt    = np.array([[[float(pixel_pt[0]), float(pixel_pt[1])]]], dtype=np.float32)
    world = cv2.perspectiveTransform(pt, H)
    return world[0][0]


def world_distance(H, pixel_a, pixel_b):
    if H is None:
        return None
    wa = pixel_to_world(H, pixel_a)
    wb = pixel_to_world(H, pixel_b)
    if wa is None or wb is None:
        return None
    return float(np.linalg.norm(wb - wa))


# ─────────────────────────────────────────────────────────────────────────────
# Calibration overlay  (manual points — used when ArUco not available)
# ─────────────────────────────────────────────────────────────────────────────

def draw_calibration_overlay(frame, image_pts, world_pts):
    if image_pts is None:
        return
    for i, (px, py) in enumerate(image_pts):
        cv2.circle(frame, (int(px), int(py)), 8, HOMO_POINT_COLOR, -1)
        cv2.circle(frame, (int(px), int(py)), 10, (0, 0, 0), 2)
        label = f"P{i+1} ({world_pts[i][0]:.1f},{world_pts[i][1]:.1f})m"
        cv2.putText(frame, label,
                    (int(px) + 12, int(py) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, HOMO_POINT_COLOR, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Scoring / feedback  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def _form_score_single(distance_m):
    if   distance_m >= 2.50: return 10
    elif distance_m >= 2.20: return 9
    elif distance_m >= 2.00: return 8
    elif distance_m >= 1.80: return 7
    elif distance_m >= 1.50: return 6
    elif distance_m >= 1.20: return 5
    else:                    return 4


def _form_score_aggregate(jumps):
    if not jumps:
        return 0
    best  = max(jumps)
    score = _form_score_single(best)
    if len(jumps) > 1:
        consistency = min(jumps) / best
        if   consistency >= 0.90: score = min(10, score + 1)
        elif consistency < 0.70:  score = max(1,  score - 1)
    return score


def _feedback(jump_results, detected):
    issues    = []
    strengths = []

    if not detected:
        issues.append("❌ Person not detected in video.")
        issues.append("📌 Please ensure: full body is visible (head to toe), side-angle camera, good lighting.")
        issues.append("🎥 Avoid top-down or front-facing camera angles.")
        return issues, strengths

    if not jump_results:
        issues.append("❌ No valid jump detected in this video.")
        issues.append("📌 Please ensure: athlete performs a complete standing broad jump fully in frame.")
        issues.append("📐 Camera should be placed sideways at full-body height.")
        issues.append("⏱️ Video should capture full jump — takeoff, flight, and landing.")
        return issues, strengths

    distances = [j["distance_m"] for j in jump_results]
    best = max(distances)

    if best < 1.20:
        issues.append(f"Short jump distance ({best:.2f} m) — focus on arm swing and hip extension at takeoff.")
    elif best < 1.80:
        issues.append(f"Below-average distance ({best:.2f} m) — work on explosive leg drive and forward lean.")
    elif best < 2.20:
        strengths.append(f"Good jump distance ({best:.2f} m).")
    else:
        strengths.append(f"Excellent jump distance ({best:.2f} m)!")

    if len(distances) > 1:
        consistency = min(distances) / best
        if consistency >= 0.90:
            strengths.append(f"Very consistent across {len(distances)} jumps ({consistency:.0%} of best).")
        elif consistency < 0.70:
            issues.append(f"High variation across jumps ({consistency:.0%} consistency) — work on repeatable takeoff mechanics.")

    if len(jump_results) >= 3:
        strengths.append(f"{len(jump_results)} jumps detected and individually analysed.")

    if not issues:
        issues = ["No major issues detected."]
    if not strengths:
        strengths = ["Good effort — keep training!"]
    return issues, strengths


def _build_jump_dict(jno, distance_m, airborne_ms, takeoff_ankle_x, lx, px_dist, frm_scr,
                     measurement_mode="homography"):
    distance_cm = round(distance_m * 100, 1)
    return {
        "jump_no"         : jno,
        "distance_m"      : distance_m,
        "distance_cm"     : distance_cm,
        "height_cm"       : distance_cm,
        "flight_ms"       : int(airborne_ms),
        "airborne_ms"     : int(airborne_ms),
        "takeoff_x"       : takeoff_ankle_x,
        "landing_x"       : lx,
        "pixel_dist"      : px_dist,
        "takeoff_angle"   : 0,
        "landing_angle"   : 0,
        "landing_score"   : int(frm_scr),
        "form_score"      : int(frm_scr),
        "measurement_mode": measurement_mode,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main analysis function
# ─────────────────────────────────────────────────────────────────────────────

def analyse_broad_jump(
    path,
    is_video,
    output_path=None,
    session_id=None,
    source_filename="",
    progress_uid=None,
    # ── Manual homography calibration (optional) ───────────────────────────
    # Used only when ArUco markers are NOT detected.
    # image_pts : list of 4 pixel coords  [(x0,y0), …]
    # world_pts : list of 4 real-world coords [(X0,Y0), …] in metres
    calibration_image_pts=None,
    calibration_world_pts=None,
    # ── ArUco configuration (optional) ────────────────────────────────────
    # aruco_world_pts : dict {marker_id: (X_m, Y_m)}
    #                   defaults to DEFAULT_ARUCO_WORLD_PTS if None
    # use_aruco       : set False to skip ArUco detection entirely
    aruco_world_pts=None,
    use_aruco=True,
    # ── Homography validation ──────────────────────────────────────────────
    # homography_tolerance_m : max reprojection error allowed (metres)
    homography_tolerance_m=0.03,
):
    if not _YOLO_AVAILABLE:
        raise RuntimeError("ultralytics not installed. Run: pip install ultralytics")

    if not is_video:
        raise ValueError("Broad jump analysis requires a video file, not an image.")

    # ── Load YOLO model (yolov8s-pose) ────────────────────────────────────
    model_path = YOLO_MODEL_PATH
    if not os.path.exists(model_path):
        here = os.path.dirname(os.path.abspath(__file__))
        alt  = os.path.join(here, YOLO_MODEL_PATH)
        if os.path.exists(alt):
            model_path = alt
        else:
            # Auto-fallback to nano if small model not downloaded yet
            fallback = model_path.replace("yolov8s-pose", "yolov8n-pose")
            if os.path.exists(fallback):
                print(f"⚠️  {YOLO_MODEL_PATH} not found, falling back to {fallback}")
                model_path = fallback
            else:
                raise FileNotFoundError(
                    f"YOLO model not found at '{YOLO_MODEL_PATH}'. "
                    f"Run: python -c \"from ultralytics import YOLO; YOLO('{YOLO_MODEL_PATH}')\""
                )

    model = YOLO(model_path)

    _cap   = cv2.VideoCapture(path)
    fps    = _cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ── CHANGE 2: ArUco auto-detection on first frame ─────────────────────
    H                  = None
    aruco_image_pts    = None
    aruco_world_pts_found = None
    homo_validation    = None
    measurement_mode   = "pixel_scale"
    calibration_source = "none"

    if use_aruco:
        ret, first_frame = _cap.read()
        if ret:
            aruco_image_pts, aruco_world_pts_found, _corners, _ids = detect_aruco_markers(
                first_frame, aruco_world_pts
            )
            if aruco_image_pts is not None:
                H = build_homography(aruco_image_pts, aruco_world_pts_found)
                if H is not None:
                    # CHANGE 3: validate immediately
                    homo_validation = validate_homography(
                        H, aruco_image_pts, aruco_world_pts_found,
                        tolerance_m=homography_tolerance_m,
                    )
                    print_homography_report(homo_validation)
                    if homo_validation["valid"]:
                        measurement_mode   = "homography"
                        calibration_source = "aruco"
                        calibration_image_pts = aruco_image_pts
                        calibration_world_pts = aruco_world_pts_found
                    else:
                        # Validation failed — warn but still use H (let operator decide)
                        print("⚠️  ArUco homography validation failed. Falling back to manual calibration if provided.")
                        H = None
        _cap.release()
    else:
        _cap.release()

    # ── Fallback: manual calibration points ──────────────────────────────
    if H is None and calibration_image_pts is not None and calibration_world_pts is not None:
        H = build_homography(calibration_image_pts, calibration_world_pts)
        if H is not None:
            homo_validation = validate_homography(
                H, calibration_image_pts, calibration_world_pts,
                tolerance_m=homography_tolerance_m,
            )
            print_homography_report(homo_validation)
            if homo_validation["valid"]:
                measurement_mode   = "homography"
                calibration_source = "manual"
            else:
                print("⚠️  Manual calibration validation failed. Using pixel scale fallback.")
                H = None
                measurement_mode = "pixel_scale"

    use_homography = H is not None

    REFERENCE_WIDTH = 1280
    pixel_to_meter  = PIXEL_TO_METER * (REFERENCE_WIDTH / max(width, 1))
    min_px_dist     = int(width * MIN_PX_DIST_FRACTION)

    safety_exit_frames    = int(fps * SAFETY_EXIT_FACTOR)
    cooldown_frames_total = int(fps * COOLDOWN_FACTOR)

    detected_ok  = [False]
    wrong_events = []
    show_calib_overlay = [True]

    ax_hist = deque(maxlen=SMOOTHING)
    ay_hist = deque(maxlen=SMOOTHING)
    kx_hist = deque(maxlen=SMOOTHING)
    hx_hist = deque(maxlen=SMOOTHING)

    state            = [STATE_GROUNDED]
    ground_y_samples = deque(maxlen=30)
    ground_ankle_y   = [None]
    ground_frames    = [0]

    takeoff_ankle_x  = [None]
    takeoff_frame    = [0]

    airborne_frames  = [0]
    peak_airborne_y  = [None]
    peak_frame_b64   = [None]

    landing_buf_x    = [[]]
    landing_stable   = [0]
    cooldown_frames  = [0]

    jump_results   = []
    jump_count     = [0]
    all_jumps_m    = []
    per_frame_data = []
    total_frames   = [1]

    calib_src_label = {"aruco": "ARUCO", "manual": "MANUAL", "none": "SCALE"}
    live_hud = {
        "jump_no": "0",
        "dist":    "---",
        "form":    "---",
        "mode":    calib_src_label.get(calibration_source, "SCALE"),
    }

    def _push_jump_event(jump_data, frame_b64):
        if not progress_uid:
            return
        pct = min(94, int(len(per_frame_data) / max(1, total_frames[0]) * 90))
        set_progress(
            progress_uid, pct,
            f"Jump {jump_data['jump_no']} analysed — {jump_data['distance_m']:.2f}m",
            jump_event={**jump_data, "frame_b64": frame_b64},
        )

    def _compute_distance_m(ankle_x_takeoff, ankle_x_landing, ankle_y_ground):
        if use_homography:
            ground_y = ankle_y_ground if ankle_y_ground is not None else height - 10
            dist = world_distance(
                H,
                (ankle_x_takeoff, ground_y),
                (ankle_x_landing, ground_y),
            )
            if dist is not None:
                return dist
        px_dist = abs(ankle_x_landing - ankle_x_takeoff)
        return px_dist * pixel_to_meter

    def _landing_x_candidate(ankle_x_now):
        candidates = [ankle_x_now]
        if kx_hist:
            candidates.append(int(np.mean(kx_hist)))
        if hx_hist:
            candidates.append(int(np.mean(hx_hist)))
        return min(candidates)

    def _confirm_landing(ankle_x_now, current_frame):
        if airborne_frames[0] < MIN_AIRBORNE_FRAMES:
            return False

        lx      = int(np.median(landing_buf_x[0])) if landing_buf_x[0] else ankle_x_now
        lx      = _landing_x_candidate(lx)
        px_dist = abs(lx - takeoff_ankle_x[0])

        if px_dist < min_px_dist:
            return False

        distance_m = round(
            _compute_distance_m(takeoff_ankle_x[0], lx, ground_ankle_y[0]), 2
        )
        if not (MIN_JUMP_M <= distance_m <= MAX_JUMP_M):
            return False

        air_frames  = airborne_frames[0] + landing_stable[0]
        airborne_ms = round(air_frames / fps * 1000)

        if airborne_ms > MAX_AIRBORNE_MS:
            return False

        frm_scr = _form_score_single(distance_m)
        jump_count[0] += 1

        jump_data = _build_jump_dict(
            jump_count[0], distance_m, airborne_ms,
            takeoff_ankle_x[0], lx, px_dist, frm_scr,
            measurement_mode=measurement_mode,
        )
        jump_results.append(jump_data)
        all_jumps_m.append(distance_m)

        if peak_frame_b64[0]:
            snap_b64 = peak_frame_b64[0]
        else:
            blank    = np.zeros((height, width, 3), dtype=np.uint8)
            snap_b64 = frame_to_b64(blank)
        _push_jump_event(jump_data, snap_b64)

        live_hud["jump_no"] = str(jump_count[0])
        live_hud["dist"]    = f"{distance_m:.2f}m"
        live_hud["form"]    = f"{frm_scr}/10"
        return True

    # ── Per-frame processing ──────────────────────────────────────────────

    def pf(frame, fc, total):
        total_frames[0] = max(total, 1)

        # Show calibration/ArUco overlay on early frames
        if show_calib_overlay[0]:
            if calibration_source == "aruco" and aruco_image_pts:
                draw_aruco_overlay(
                    frame, _corners if '_corners' in dir() else [],
                    _ids   if '_ids'   in dir() else None,
                    aruco_image_pts, aruco_world_pts_found,
                )
            elif calibration_source == "manual" and calibration_image_pts:
                draw_calibration_overlay(frame, calibration_image_pts, calibration_world_pts)
            if fc > 90:
                show_calib_overlay[0] = False

        # ── Pose detection (yolov8s-pose) ─────────────────────────────
        results = model(frame, conf=CONFIDENCE, verbose=False)
        best_pts  = None
        best_area = 0

        for result in results:
            if result.keypoints is None:
                continue
            for kpts in result.keypoints.xy.cpu().numpy():
                pts   = kpts.astype(int)
                valid = pts[(pts[:, 0] > 0) & (pts[:, 1] > 0)]
                if len(valid) < 5:
                    continue
                area = ((valid[:, 0].max() - valid[:, 0].min()) *
                        (valid[:, 1].max() - valid[:, 1].min()))
                if area > best_area:
                    best_area = area
                    best_pts  = pts

        if best_pts is None or best_area < (width * height * 0.005):
            scale    = 2.0
            big      = cv2.resize(frame, (int(width * scale), int(height * scale)))
            results2 = model(big, conf=CONFIDENCE * 0.8, verbose=False)
            for result in results2:
                if result.keypoints is None:
                    continue
                for kpts in result.keypoints.xy.cpu().numpy():
                    pts   = (kpts / scale).astype(int)
                    valid = pts[(pts[:, 0] > 0) & (pts[:, 1] > 0)]
                    if len(valid) < 5:
                        continue
                    area = ((valid[:, 0].max() - valid[:, 0].min()) *
                            (valid[:, 1].max() - valid[:, 1].min()))
                    if area > best_area:
                        best_area = area
                        best_pts  = pts

        if best_pts is not None:
            detected_ok[0] = True
            pts = best_pts

            for pair in SKELETON:
                p1, p2 = pts[pair[0]], pts[pair[1]]
                if p1[0] > 0 and p1[1] > 0 and p2[0] > 0 and p2[1] > 0:
                    cv2.line(frame, tuple(p1), tuple(p2), SKELETON_COLOR, 2)
            for idx, p in enumerate(pts):
                if idx < 5:
                    continue
                if p[0] > 0 and p[1] > 0:
                    cv2.circle(frame, tuple(p), 4, JOINT_COLOR, -1)

            left_ankle  = pts[15]
            right_ankle = pts[16]
            valid_ankles = [a for a in [left_ankle, right_ankle] if a[0] > 0 and a[1] > 0]
            if valid_ankles:
                ax_hist.append(int(np.mean([a[0] for a in valid_ankles])))
                ay_hist.append(int(np.mean([a[1] for a in valid_ankles])))

            left_knee, right_knee = pts[13], pts[14]
            valid_knees = [k for k in [left_knee, right_knee] if k[0] > 0 and k[1] > 0]
            if valid_knees:
                kx_hist.append(int(np.mean([k[0] for k in valid_knees])))

            left_hip, right_hip = pts[11], pts[12]
            valid_hips = [h for h in [left_hip, right_hip] if h[0] > 0 and h[1] > 0]
            if valid_hips:
                hx_hist.append(int(np.mean([h[0] for h in valid_hips])))

        if not ax_hist:
            draw_footer_hud(frame, [
                ("JUMP #", live_hud["jump_no"]),
                ("DIST",   live_hud["dist"]),
                ("FORM",   live_hud["form"]),
                ("MODE",   live_hud["mode"]),
            ])
            draw_pcl_logo(frame)
            return frame

        ankle_x = int(np.mean(ax_hist))
        ankle_y = int(np.mean(ay_hist))

        if cooldown_frames[0] > 0:
            cooldown_frames[0] -= 1
            ground_y_samples.append(ankle_y)
            ground_ankle_y[0] = int(np.max(ground_y_samples))
            per_frame_data.append({"frame": fc, "distance_m": 0.0})
            draw_footer_hud(frame, [
                ("JUMP #", live_hud["jump_no"]),
                ("DIST",   live_hud["dist"]),
                ("FORM",   live_hud["form"]),
                ("MODE",   live_hud["mode"]),
            ])
            draw_pcl_logo(frame)
            return frame

        # ── State machine ─────────────────────────────────────────────
        if state[0] == STATE_GROUNDED:
            ground_y_samples.append(ankle_y)
            ground_ankle_y[0] = int(np.max(ground_y_samples))
            ground_frames[0] += 1
            takeoff_ankle_x[0] = ankle_x

            if (ground_frames[0] >= MIN_GROUND_FRAMES and
                    ground_ankle_y[0] is not None and
                    ankle_y < ground_ankle_y[0] - AIRBORNE_THRESHOLD_PX):
                state[0]           = STATE_AIRBORNE
                airborne_frames[0] = 0
                peak_airborne_y[0] = ankle_y
                peak_frame_b64[0]  = None
                landing_buf_x[0]   = []
                landing_stable[0]  = 0
                takeoff_frame[0]   = fc

        elif state[0] == STATE_AIRBORNE:
            airborne_frames[0] += 1

            if peak_airborne_y[0] is None or ankle_y < peak_airborne_y[0]:
                peak_airborne_y[0] = ankle_y
                peak_frame_b64[0]  = frame_to_b64(frame)

            if airborne_frames[0] > safety_exit_frames:
                state[0]           = STATE_GROUNDED
                ground_frames[0]   = 0
                ground_y_samples.clear()
                landing_buf_x[0]   = []
                landing_stable[0]  = 0
                airborne_frames[0] = 0

            elif airborne_frames[0] >= MIN_FRAMES_BEFORE_LANDING_CHECK:
                near_ground = (
                    ground_ankle_y[0] is not None and
                    ankle_y >= ground_ankle_y[0] - AIRBORNE_THRESHOLD_PX * LANDING_RETURN_FACTOR
                )
                if near_ground:
                    landing_stable[0] += 1
                    landing_buf_x[0].append(ankle_x)
                else:
                    if landing_stable[0] < 2:
                        landing_stable[0] = 0
                        landing_buf_x[0]  = []

                if landing_stable[0] >= LANDING_CONFIRM_FRAMES:
                    _confirm_landing(ankle_x, fc)
                    state[0]          = STATE_LANDED
                    landing_stable[0] = 0
                    landing_buf_x[0]  = []

        elif state[0] == STATE_LANDED:
            cooldown_frames[0] = cooldown_frames_total
            state[0]           = STATE_GROUNDED
            ground_frames[0]   = 0
            ground_y_samples.clear()
            airborne_frames[0] = 0
            peak_airborne_y[0] = None
            peak_frame_b64[0]  = None

        if takeoff_ankle_x[0] is not None and state[0] == STATE_AIRBORNE:
            live_dist = round(
                _compute_distance_m(takeoff_ankle_x[0], ankle_x, ground_ankle_y[0]), 3
            )
        else:
            live_dist = 0.0

        per_frame_data.append({"frame": fc, "distance_m": live_dist})

        if state[0] == STATE_AIRBORNE and takeoff_ankle_x[0] is not None:
            line_y = height - 55
            cv2.line(frame,
                     (takeoff_ankle_x[0], line_y),
                     (ankle_x, line_y),
                     DIST_LINE_COLOR, 2)
            cv2.circle(frame, (takeoff_ankle_x[0], line_y), 6, TAKEOFF_COLOR, -1)
            cv2.circle(frame, (ankle_x, line_y), 6, LANDING_COLOR, -1)

            if use_homography:
                mid_x = (takeoff_ankle_x[0] + ankle_x) // 2
                cv2.putText(
                    frame,
                    f"{live_dist:.2f} m",
                    (mid_x - 30, line_y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, DIST_LINE_COLOR, 2, cv2.LINE_AA,
                )

        draw_footer_hud(frame, [
            ("JUMP #", live_hud["jump_no"]),
            ("DIST",   live_hud["dist"]),
            ("FORM",   live_hud["form"]),
            ("MODE",   live_hud["mode"]),
        ])
        draw_pcl_logo(frame)
        return frame

    # ── RUN ───────────────────────────────────────────────────────────────
    snaps = process_video_or_image(
        path, is_video, pf,
        output_path=output_path,
        snap_pcts=[0.1, 0.3, 0.5, 0.7, 0.9],
        analysis_skip=1,
        progress_uid=progress_uid,
    )

    # ── Force-confirm if video ends mid-air ──────────────────────────────
    if (state[0] == STATE_AIRBORNE and
            airborne_frames[0] >= MIN_AIRBORNE_FRAMES and
            ax_hist):
        lx         = int(np.median(list(ax_hist)))
        lx         = _landing_x_candidate(lx)
        px_dist    = abs(lx - takeoff_ankle_x[0])
        distance_m = round(
            _compute_distance_m(takeoff_ankle_x[0], lx, ground_ankle_y[0]), 2
        )
        airborne_ms = round(airborne_frames[0] / fps * 1000)

        if (px_dist >= min_px_dist and
                MIN_JUMP_M <= distance_m <= MAX_JUMP_M and
                airborne_ms <= MAX_AIRBORNE_MS):
            frm_scr = _form_score_single(distance_m)
            jump_count[0] += 1
            jump_data = _build_jump_dict(
                jump_count[0], distance_m, airborne_ms,
                takeoff_ankle_x[0], lx, px_dist, frm_scr,
                measurement_mode=measurement_mode,
            )
            jump_results.append(jump_data)
            all_jumps_m.append(distance_m)
            blank_b64 = frame_to_b64(np.zeros((height, width, 3), dtype=np.uint8))
            _push_jump_event(jump_data, blank_b64)

    if not detected_ok[0]:
        raise ValueError(
            "No person detected in video. Please upload a side-angle video "
            "with full body visible (head to toe) and proper lighting."
        )

    if session_id:
        save_wrong_angle_log("broad_jump", session_id, source_filename, wrong_events)

    best_dist  = round(max(all_jumps_m), 2) if all_jumps_m else 0.0
    avg_dist   = round(sum(all_jumps_m) / len(all_jumps_m), 2) if all_jumps_m else 0.0
    form_score = _form_score_aggregate(all_jumps_m)
    issues, strengths = _feedback(jump_results, detected_ok[0])

    while len(snaps) < 5:
        snaps.append(snaps[-1] if snaps else "")

    step      = max(1, int(fps / 10))
    per_frame = per_frame_data[::step]

    best_str = f"{best_dist:.2f} m" if best_dist > 0 else "N/A"
    avg_str  = f"{avg_dist:.2f} m"  if avg_dist  > 0 else "N/A"

    return {
        "exercise"            : "Standing Broad Jump",
        "jump_count"          : jump_count[0],
        "correct_jumps"       : jump_count[0],
        "wrong_jumps"         : 0,
        "best_distance_m"     : best_dist,
        "avg_distance_m"      : avg_dist,
        "all_jumps_m"         : [round(j, 2) for j in all_jumps_m],
        "form_score"          : form_score,
        "per_jump"            : jump_results,
        "issues"              : issues,
        "strengths"           : strengths,
        "per_frame"           : per_frame,
        "snapshots"           : snaps,
        "wrong_angle_count"   : 0,
        "_wrong_events"       : wrong_events,
        "measurement_mode"    : measurement_mode,
        "homography_active"   : use_homography,
        "calibration_source"  : calibration_source,   # NEW: "aruco" | "manual" | "none"
        "homography_validation": homo_validation,      # NEW: full validation report dict
        "metrics": [
            {"label": "Jumps Detected", "value": str(jump_count[0])},
            {"label": "Best Jump",      "value": best_str},
            {"label": "Avg Jump",       "value": avg_str},
            {"label": "Form Score",     "value": f"{form_score}/10"},
            {"label": "Calib Source",   "value": calibration_source.capitalize()},
            {"label": "Measure Mode",   "value": "Homography" if use_homography else "Pixel Scale"},
            {
                "label": "Homo Error",
                "value": (
                    f"{homo_validation['max_error_m']*100:.1f} cm"
                    if homo_validation else "N/A"
                ),
            },
        ],
    }