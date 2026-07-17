import cv2
import numpy as np
from utils import (
    mp_pose,
    get_landmark, calculate_angle, draw_angle_arc,
    RollingMean, process_video_or_image,
    save_wrong_angle_log, draw_pose_skyblue,
)
from hud_overlay import draw_footer_hud, draw_pcl_logo

# ════════════════════════════════════════════════════════════════
# FIXES vs module_squat v2
#
#  BUG A — stage starts as None, not "up":
#    When stage == None and avg_k < 120, stage → "down" immediately
#    on the very first frame (person is still standing up to start).
#    rep_max_knee is still 0 at that point, so lockout_ok is always
#    False for the first rep → counted as WRONG even if perfect.
#    Fix: initialise stage = "up". Add a guard: only enter "down"
#    from "up" (not from None).
#
#  BUG B — lockout_ok uses rep_max_knee which resets to 0:
#    After a rep completes, rep_max_knee resets to 0. If the next
#    rep is completed WITHOUT avg_k ever going above 145 in the
#    "up→down" transition phase, lockout_ok = False even if the
#    person stood up properly.
#    Fix: track rep_max_knee separately for the "up" phase only
#    (i.e. only count max when stage == "up" heading into the squat).
#    Actually cleaner fix: capture the STANDING max BEFORE entering
#    down, and also track max AFTER the down completes.
#    → Simplest robust fix: rep_max_knee tracks ALL frames in the rep
#    (up phase leading into it + down + up phase out of it). The
#    previous reset-to-0 approach missed the standing frames.
#
#  BUG C — stuck-in-down not handled:
#    If person squats but never stands up (bad lockout), stage stays
#    "down" forever and NO rep is recorded. The rep just vanishes.
#    Fix: stuck_threshold frame counter forces rep completion as WRONG.
#
#  BUG D — end-of-video rep dropped:
#    If video ends while stage == "down", the last rep is silently
#    dropped. Fix: force-complete at end if in "down" with valid depth.
#
#  BUG E — stage enters "down" from wrong starting position:
#    If the person starts the video already in a squat (avg_k < 120),
#    stage immediately goes "down" without a valid "up" start.
#    Fix: require at least one "up" confirmation frame (avg_k > 145)
#    before the first "down" is accepted.
# ════════════════════════════════════════════════════════════════

def analyse_squat(path, is_video, output_path=None,
                  session_id=None, source_filename="", progress_uid=None):

    pose = mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    rep_count    = 0
    correct_reps = 0
    wrong_reps   = 0
    stage        = "up"          # FIX A: start as "up", never None

    knee_angles  = []
    hip_angles   = []
    ankle_angles = []
    sway_values  = []
    frame_data   = []
    smoother     = RollingMean(3)
    wrong_events = []

    # Per-rep trackers
    rep_min_knee   = 180
    rep_max_knee   = 0
    rep_worst_sway = 0.0

    # FIX E: require confirmed standing start before first down
    seen_standing  = False   # True once avg_k > 145 observed

    # FIX C: stuck-in-down detector
    frames_in_down  = 0
    stuck_threshold = 120    # FIX: raised from 60 → 120 (~4 sec at 30fps) — prevents slow squat false forced reps

    total_frames = [0]

    # ── Helper: finalise a rep ────────────────────────────────────
    def finalise_rep(fc, forced=False):
        nonlocal rep_count, correct_reps, wrong_reps, stage
        nonlocal rep_min_knee, rep_max_knee, rep_worst_sway
        nonlocal frames_in_down

        rep_count     += 1
        stage          = "up"
        frames_in_down = 0

        depth_ok   = rep_min_knee < 120
        # FIX B: lockout_ok — person must reach standing again
        # For forced completion, lockout inherently failed
        lockout_ok = (rep_max_knee > 145) and not forced
        sway_ok    = rep_worst_sway < 0.10

        rep_correct = depth_ok and lockout_ok and sway_ok

        if rep_correct:
            correct_reps += 1
        else:
            wrong_reps += 1
            if not depth_ok:
                wrong_events.append({
                    "frame": fc, "joint": "knee_depth",
                    "angle_deg": round(rep_min_knee, 1),
                    "note": (f"Insufficient depth — min knee "
                             f"{rep_min_knee:.0f}° (need < 120°)")
                })
            if not lockout_ok:
                wrong_events.append({
                    "frame": fc, "joint": "knee_lockout",
                    "angle_deg": round(rep_max_knee, 1),
                    "note": (f"Did not stand fully — max knee "
                             f"{rep_max_knee:.0f}° (need > 145°)"
                             + (" [forced]" if forced else ""))
                })
            if not sway_ok:
                wrong_events.append({
                    "frame": fc, "joint": "hip_sway",
                    "angle_deg": round(rep_worst_sway, 3),
                    "note": (f"Hip/trunk sway — "
                             f"{rep_worst_sway:.3f} (limit 0.10)")
                })

        frame_data.append({
            "rep":        rep_count,
            "min_knee":   round(rep_min_knee, 1),
            "max_knee":   round(rep_max_knee, 1),
            "worst_sway": round(rep_worst_sway, 3),
            "depth_ok":   depth_ok,
            "lockout_ok": lockout_ok,
            "sway_ok":    sway_ok,
            "correct":    rep_correct,
            "forced":     forced,
        })

        # Reset for next rep
        rep_min_knee   = 180
        rep_max_knee   = 0
        rep_worst_sway = 0.0

    # ── Per-frame callback ────────────────────────────────────────
    def pf(frame, fc, total):
        nonlocal stage, frames_in_down, seen_standing
        nonlocal rep_min_knee, rep_max_knee, rep_worst_sway
        total_frames[0] = fc

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if not res.pose_landmarks:
            return frame

        lm = res.pose_landmarks.landmark

        # ── Landmarks ─────────────────────────────────────────────
        lh = get_landmark(lm, 23)
        lk = get_landmark(lm, 25)
        la = get_landmark(lm, 27)
        ls = get_landmark(lm, 11)
        lf = get_landmark(lm, 31)
        rh = get_landmark(lm, 24)
        rk = get_landmark(lm, 26)
        ra = get_landmark(lm, 28)

        # ── Knee angle — visibility weighted ──────────────────────
        l_k = calculate_angle(lh, lk, la)
        r_k = calculate_angle(rh, rk, ra)
        lv  = lm[25].visibility
        rv  = lm[26].visibility
        raw   = (l_k * lv + r_k * rv) / (lv + rv + 1e-8)
        avg_k = smoother.update(raw)
        knee_angles.append(avg_k)

        hip = calculate_angle(ls, lh, lk)
        hip_angles.append(hip)
        ank = calculate_angle(lk, la, lf)
        ankle_angles.append(ank)

        # ── Hip sway ───────────────────────────────────────────────
        hip_sway = abs(lm[23].y - lm[24].y)
        sway_values.append(hip_sway)

        # ── Per-rep trackers (ALL frames counted) ──────────────────
        rep_min_knee   = min(rep_min_knee, avg_k)
        rep_max_knee   = max(rep_max_knee, avg_k)
        rep_worst_sway = max(rep_worst_sway, hip_sway)

        # ── Derived flags ──────────────────────────────────────────
        knee_asym = abs(l_k - r_k)
        bad_k     = avg_k > 170 or knee_asym > 25
        bad_sway  = hip_sway > 0.08

        # ── FIX E: require confirmed standing before first squat ───
        if avg_k > 145:
            seen_standing = True

        # ── Stage machine ──────────────────────────────────────────
        if stage == "up":
            if avg_k < 120 and seen_standing:   # FIX A + FIX E
                stage          = "down"
                frames_in_down = 0

        elif stage == "down":
            frames_in_down += 1

            if avg_k > 145:
                # Normal rep completion — person stood back up
                finalise_rep(fc, forced=False)

            elif frames_in_down >= stuck_threshold:
                # FIX C: stuck too long → force wrong rep
                finalise_rep(fc, forced=True)

        # ── Drawing ────────────────────────────────────────────────
        draw_pose_skyblue(frame, res.pose_landmarks)
        draw_angle_arc(frame, lm[25], avg_k, bad=bad_k)
        draw_angle_arc(frame, lm[23], hip_sway * 100,
                       color=(0, 200, 255), bad=bad_sway)

        # ── HUD — navy footer + PCL logo ───────────────────────────
        live_min_k = round(min(knee_angles) if knee_angles else avg_k, 0)
        live_fs = "---"
        if rep_count > 0:
            live_fs = f"{max(4, min(10, round(10-(len(wrong_events)/rep_count)*1.5)))}/10"

        draw_footer_hud(frame, [
            ("REPS",    str(rep_count)),
            ("CORRECT", str(correct_reps)),
            ("WRONG",   str(wrong_reps)),
            ("FORM",    live_fs),
        ])
        draw_pcl_logo(frame)

        return frame

    # ── Run ────────────────────────────────────────────────────────
    snaps = process_video_or_image(path, is_video, pf, output_path=output_path,
        analysis_skip=1,
        progress_uid=progress_uid,
    )
    pose.close()

    # FIX D: force-complete any rep still in "down" at video end
    if stage == "down" and rep_min_knee < 120:
        finalise_rep(fc=total_frames[0], forced=True)

    if session_id:
        save_wrong_angle_log("squat", session_id, source_filename, wrong_events)

    avg_k  = round(np.mean(knee_angles),  1) if knee_angles  else 0
    min_k  = round(np.min(knee_angles),   1) if knee_angles  else 0
    avg_h  = round(np.mean(hip_angles),   1) if hip_angles   else 0
    avg_a  = round(np.mean(ankle_angles), 1) if ankle_angles else 0
    avg_sw = round(np.mean(sway_values),  3) if sway_values  else 0

    issues = []; strengths = []

    if min_k > 130:
        issues.append(
            f"Very shallow squat ({min_k}° min knee) — aim for parallel (≈90°)")
    elif min_k > 110:
        issues.append(f"Squat depth insufficient ({min_k}° min knee)")
    elif min_k < 70:
        strengths.append(f"Deep squat achieved ({min_k}° min knee)")
    else:
        strengths.append(f"Good squat depth ({min_k}° min knee)")

    if avg_sw > 0.10:
        issues.append(
            f"Hip sway / trunk lean detected (avg {avg_sw:.2f}) — brace core")
    elif avg_h >= 80:
        strengths.append(f"Excellent upright torso ({avg_h}° hip angle)")
    else:
        strengths.append(f"Good trunk position (sway {avg_sw:.2f})")

    if avg_a < 40:
        issues.append(f"Very restricted ankle mobility ({avg_a}°)")
    elif avg_a < 55:
        issues.append(f"Ankle mobility limiting depth ({avg_a}°)")
    else:
        strengths.append(f"Sufficient ankle dorsiflexion ({avg_a}°)")

    if correct_reps == rep_count and rep_count > 0:
        strengths.append("All reps completed with correct form!")
    elif correct_reps > 0:
        strengths.append(f"{correct_reps}/{rep_count} reps with good form")

    if not issues:
        issues = ["No major form issues detected"]

    if rep_count > 0:
        issue_rate = len(wrong_events) / rep_count
        form_score = max(4, min(10, round(10 - issue_rate * 1.5)))
    else:
        form_score = 4

    return {
        "exercise"         : "Squat",
        "rep_count"        : rep_count,
        "correct_reps"     : correct_reps,
        "wrong_reps"       : wrong_reps,
        "avg_knee_angle"   : avg_k,
        "min_knee_angle"   : min_k,
        "avg_hip_angle"    : avg_h,
        "avg_ankle_angle"  : avg_a,
        "form_score"       : form_score,
        "issues"           : issues,
        "strengths"        : strengths,
        "per_rep"          : frame_data,
        "snapshots"        : snaps,
        "wrong_angle_count": len(wrong_events),
        "_wrong_events"    : wrong_events,
        "metrics": [
            {"label": "Total Reps",       "value": str(rep_count)},
            {"label": "Correct Reps",     "value": str(correct_reps)},
            {"label": "Wrong Reps",       "value": str(wrong_reps)},
            {"label": "Avg Knee Angle",   "value": f"{avg_k}°"},
            {"label": "Min Knee (Depth)", "value": f"{min_k}°"},
            {"label": "Hip Angle",        "value": f"{avg_h}°"},
            {"label": "Ankle Angle",      "value": f"{avg_a}°"},
            {"label": "Avg Hip Sway",     "value": f"{avg_sw:.3f}"},
            {"label": "Form Score",       "value": f"{form_score}/10"},
        ],
    }