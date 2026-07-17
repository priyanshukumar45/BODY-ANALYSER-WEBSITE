import cv2
import numpy as np
from utils import (
    mp_pose, calculate_angle,
    RollingMean, process_video_or_image,
    save_wrong_angle_log, draw_pose_skyblue,
)
from hud_overlay import draw_footer_hud, draw_pcl_logo

# Thresholds
DOWN_THRESH   = 125
UP_THRESH     = 150
MIN_VIS       = 0.3
DEPTH_OK      = 110
TRUNK_LEAN_OK = 30
WRONG_COLOR   = (0, 0, 220)


def _draw_wrong_hud(frame, wrong_reps, cx):
    h = frame.shape[0]
    hud_y = h - 55
    cv2.rectangle(frame, (cx - 40, hud_y - 5), (cx + 40, hud_y + 40), WRONG_COLOR, -1)
    cv2.putText(frame, "WRONG", (cx - 30, hud_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    cv2.putText(frame, str(wrong_reps), (cx - 10, hud_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)


def _trunk_lean(lm):
    hx = (lm[mp_pose.PoseLandmark.LEFT_HIP.value].x + lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x) / 2
    hy = (lm[mp_pose.PoseLandmark.LEFT_HIP.value].y + lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y) / 2
    sx = (lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x + lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x) / 2
    sy = (lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y + lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y) / 2
    return float(abs(np.degrees(np.arctan2(abs(sx - hx), max(hy - sy, 1e-6)))))


def _form_score(wrong_events, rep_count):
    if rep_count == 0:
        return 0
    return max(0, min(10, round(10 - (len(wrong_events) / rep_count) * 2.5)))


def analyse_walking_lunges(path, is_video, output_path=None,
                           session_id=None, source_filename="",
                           progress_uid=None):

    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    rep_count = correct_reps = wrong_reps = 0
    rep_min_knee = 180.0
    stage_local  = None
    knee_angles, wrong_events = [], []
    smoother_l, smoother_r = RollingMean(5), RollingMean(5)

    def pf(frame, fc, total):
        nonlocal rep_count, correct_reps, wrong_reps, stage_local, rep_min_knee

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if not res.pose_landmarks:
            return frame

        h, w, _ = frame.shape
        lm = res.pose_landmarks.landmark

        def pt(landmark):
            p = lm[landmark.value]
            return [p.x, p.y]

        l_angle = smoother_l.update(calculate_angle(pt(mp_pose.PoseLandmark.LEFT_HIP),
                                                    pt(mp_pose.PoseLandmark.LEFT_KNEE),
                                                    pt(mp_pose.PoseLandmark.LEFT_ANKLE)))
        r_angle = smoother_r.update(calculate_angle(pt(mp_pose.PoseLandmark.RIGHT_HIP),
                                                    pt(mp_pose.PoseLandmark.RIGHT_KNEE),
                                                    pt(mp_pose.PoseLandmark.RIGHT_ANKLE)))

        l_vis = lm[mp_pose.PoseLandmark.LEFT_KNEE.value].visibility
        r_vis = lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].visibility

        if l_vis >= MIN_VIS and r_vis >= MIN_VIS:
            knee_angle = (l_angle * l_vis + r_angle * r_vis) / (l_vis + r_vis)
        elif l_vis >= MIN_VIS:
            knee_angle = l_angle
        elif r_vis >= MIN_VIS:
            knee_angle = r_angle
        else:
            return frame

        knee_angles.append(knee_angle)
        rep_min_knee = min(rep_min_knee, knee_angle)

        leading = pt(mp_pose.PoseLandmark.LEFT_KNEE) if l_angle < r_angle else pt(mp_pose.PoseLandmark.RIGHT_KNEE)
        cx, cy = tuple(np.multiply(leading, [w, h]).astype(int))
        cv2.putText(frame, str(round(knee_angle, 1)), (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if knee_angle < DOWN_THRESH:
            stage_local = "down"
        elif knee_angle > UP_THRESH and stage_local == "down":
            stage_local = None
            rep_count  += 1
            rep_wrong   = False

            if rep_min_knee > DEPTH_OK:
                rep_wrong = True
                wrong_events.append({"frame": fc, "joint": "knee_depth",
                                     "angle_deg": round(rep_min_knee, 1),
                                     "note": f"Shallow lunge — {rep_min_knee:.0f}° (need < {DEPTH_OK}°)"})

            lean = _trunk_lean(lm)
            if lean > TRUNK_LEAN_OK:
                rep_wrong = True
                wrong_events.append({"frame": fc, "joint": "trunk_lean",
                                     "angle_deg": round(lean, 1),
                                     "note": f"Excessive trunk lean — {lean:.0f}° (max {TRUNK_LEAN_OK}°)"})

            wrong_reps   += int(rep_wrong)
            correct_reps += int(not rep_wrong)
            rep_min_knee  = 180.0

            # ✅ Rep complete hote hi TURANT same frame pe footer update karo
            _live_fs = f"{_form_score(wrong_events, rep_count)}/10"
            draw_footer_hud(frame, [
                ("REPS",    str(rep_count)),
                ("CORRECT", str(correct_reps)),
                ("WRONG",   str(wrong_reps)),
                ("STAGE",   str(stage_local or "---")),
                ("FORM",    _live_fs),
            ])

        draw_pose_skyblue(frame, res.pose_landmarks)

        live_fs = f"{_form_score(wrong_events, rep_count)}/10" if rep_count > 0 else "---"
        hud_positions = draw_footer_hud(frame, [
            ("REPS",    str(rep_count)),
            ("CORRECT", str(correct_reps)),
            ("WRONG",   str(wrong_reps)),
            ("STAGE",   str(stage_local or "---")),
            ("FORM",    live_fs),
        ])

        if wrong_reps > 0:
            wrong_x = (hud_positions[2]
                       if isinstance(hud_positions, (list, tuple)) and len(hud_positions) >= 3
                       else w * 2 // 5)
            _draw_wrong_hud(frame, wrong_reps, wrong_x)

        draw_pcl_logo(frame)
        return frame

    snaps = process_video_or_image(path, is_video, pf, output_path=output_path,
                                   analysis_skip=1, progress_uid=progress_uid)
    pose.close()

    if session_id:
        save_wrong_angle_log("walking_lunges", session_id, source_filename, wrong_events)

    avg_k = round(float(np.mean(knee_angles)), 1) if knee_angles else 0
    min_k = round(float(np.min(knee_angles)),  1) if knee_angles else 0
    trunk_vals = [e["angle_deg"] for e in wrong_events if e["joint"] == "trunk_lean"]
    avg_trunk  = round(float(np.mean(trunk_vals)), 1) if trunk_vals else 0

    issues, strengths = [], []
    if min_k > 130:
        issues.append(
            f"Lunge depth insufficient ({min_k}°) — aim for 90° knee bend")
    elif min_k < 90:
        strengths.append(f"Excellent lunge depth ({min_k}°)")
    else:
        strengths.append(f"Good lunge depth ({min_k}°)")

    if avg_trunk > TRUNK_LEAN_OK:
        issues.append(
            f"Excessive trunk lean (avg {avg_trunk}°) — keep chest up and core tight")
    elif avg_trunk > 0:
        strengths.append(f"Good trunk posture (avg lean {avg_trunk}°)")

    if rep_count == 0:
        issues.append("No reps detected — ensure full body is visible in frame")
    if not issues:
        issues = ["No major form issues detected"]

    # ✅ Directly rep_count use karo — last_hud_values nahi
    final_reps    = rep_count
    final_correct = correct_reps
    final_wrong   = wrong_reps
    form_score    = _form_score(wrong_events, final_reps)

    return {
        "exercise":        "Walking Lunges",
        "rep_count":       final_reps,
        "correct_reps":    final_correct,
        "wrong_reps":      final_wrong,
        "avg_knee_angle":  avg_k,
        "min_knee_angle":  min_k,
        "avg_trunk_angle": avg_trunk,
        "form_score":      form_score,
        "issues":          issues,
        "strengths":       strengths,
        "per_rep":         [],
        "snapshots":       snaps,
        "wrong_angle_count": len(wrong_events),
        "_wrong_events":   wrong_events,
        "metrics": [
            {"label": "Total Reps",     "value": str(final_reps)},
            {"label": "Correct Reps",   "value": str(final_correct)},
            {"label": "Wrong Reps",     "value": str(final_wrong)},
            {"label": "Avg Knee Angle", "value": f"{avg_k}°"},
            {"label": "Min Knee Depth", "value": f"{min_k}°"},
            {"label": "Avg Trunk Lean", "value": f"{avg_trunk}°"},
            {"label": "Form Score",     "value": f"{form_score}/10"},
        ],
    }