import cv2
import numpy as np
from utils import (
    mp_pose,
    get_landmark, calculate_angle, draw_angle_arc,
    RollingMean, process_video_or_image,
    save_wrong_angle_log, draw_pose_skyblue,
)
from hud_overlay import draw_footer_hud, draw_pcl_logo


# ---------------------------------------------------------------------------
# Step 1: Signal Smoother
# ---------------------------------------------------------------------------
class SignalSmoother:
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.prev  = None

    def update(self, x):
        if self.prev is None:
            self.prev = x
            return x
        self.prev = self.alpha * x + (1 - self.alpha) * self.prev
        return self.prev


# ---------------------------------------------------------------------------
# Step 2: Rep Segmenter
# ---------------------------------------------------------------------------
class RepSegmenter:
    def __init__(self):
        self.state  = "IDLE"
        self.buffer = []
        self.reps   = []

    def update(self, knee, vel, frame):
        self.buffer.append({
            "knee":  knee,
            "vel":   vel,
            "frame": frame,
        })

        if self.state == "IDLE":
            if knee < 120 and vel < -1.2:
                self.state  = "DESCENT"
                self.buffer = []

        elif self.state == "DESCENT":
            if knee < 120:
                self.state = "BOTTOM"

        elif self.state == "BOTTOM":
            if knee > 120:
                self.state = "ASCENT"

        elif self.state == "ASCENT":
            if knee > 145:
                self.reps.append(self.buffer)
                self.state  = "IDLE"
                completed   = self.buffer
                self.buffer = []
                return completed

        return None


# ---------------------------------------------------------------------------
# Step 3: Feature Engine
# ---------------------------------------------------------------------------
def extract_features(rep):
    knees = [f["knee"] for f in rep]
    vels  = [f["vel"]  for f in rep]

    return {
        "depth":      min(knees),
        "range":      max(knees) - min(knees),
        "stability":  np.std(knees),
        "smoothness": np.mean(np.abs(vels)),
        "control":    np.max(np.abs(vels)),
    }


# ---------------------------------------------------------------------------
# Step 4: Elite Scoring Model
# ---------------------------------------------------------------------------
def score_rep(feat):
    score = 100

    if feat["depth"] > 120:
        score -= 30

    if feat["range"] < 40:
        score -= 25

    if feat["stability"] > 3:
        score -= 20

    if feat["control"] > 4:
        score -= 25

    return max(0, score)


# ---------------------------------------------------------------------------
# Step 5: Elite Coach
# ---------------------------------------------------------------------------
def elite_coach(score, feat):
    msg = []

    if score >= 85:
        return "Elite rep. Perfect control and depth."

    if feat["depth"] > 120:
        msg.append("Go deeper into squat (below 90° knee angle)")

    if feat["stability"] > 3:
        msg.append("Reduce wobbling — control hip stability")

    if feat["range"] < 40:
        msg.append("Complete full range of motion")

    if feat["control"] > 4:
        msg.append("Move slower during descent")

    return " | ".join(msg)


# ---------------------------------------------------------------------------
# Debug Analyzer (from previous patch)
# ---------------------------------------------------------------------------
def analyze_rep_debug(frames, rep_metrics):
    issues = []

    if not frames:
        return issues

    knees = [f["knee"] for f in frames]
    vels  = [abs(f["vel"]) for f in frames]

    min_knee = min(knees)
    max_knee = max(knees)
    avg_vel  = sum(vels) / len(vels) if vels else 0

    if min_knee > 120:
        issues.append("Shallow depth")

    if avg_vel > 2.5:
        issues.append("Unstable movement")

    bottom_frames = sum(1 for k in knees if k < 120)
    if bottom_frames < 5:
        issues.append("No proper bottom hold")

    if (max_knee - min_knee) < 40:
        issues.append("Incomplete ROM")

    return issues


# ---------------------------------------------------------------------------
# AI Coach (from previous patch)
# ---------------------------------------------------------------------------
def ai_coach(issues):
    msg = []

    if "Shallow depth" in issues:
        msg.append("Go deeper — aim for 90° knee bend")

    if "Unstable movement" in issues:
        msg.append("Move slower to improve control")

    if "No proper bottom hold" in issues:
        msg.append("Hold bottom position for 1 second")

    if "Incomplete ROM" in issues:
        msg.append("Use full range of motion")

    if len(issues) == 0:
        msg.append("Excellent form — keep it consistent")

    return " | ".join(msg)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def analyse_single_leg_squat(path, is_video, output_path=None,
                              session_id=None, source_filename="", progress_uid=None):

    pose = mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    rep_count    = 0
    correct_reps = 0
    wrong_reps   = 0
    stage        = "up"

    knee_angles  = []
    hip_angles   = []
    pelvic_drops = []
    frame_data   = []
    wrong_events = []

    frame_buffer = []
    debug_log    = []

    # Step 1: replace RollingMean with SignalSmoother
    smoother  = SignalSmoother(alpha=0.3)

    # Step 2: rep segmenter
    segmenter = RepSegmenter()

    rep_min_knee   = 180.0
    rep_max_knee   = 0.0
    rep_worst_pelv = 0.0
    rep_min_trunk  = 180.0

    active_side_locked  = None
    warmup_left_angles  = []
    warmup_right_angles = []

    KNEE_VALGUS_LIMIT = 0.08
    rep_worst_valgus  = 0.0

    seen_standing        = False
    standing_frame_count = 0

    down_confirm_count = 0
    DOWN_CONFIRM       = 3
    STANDING_CONFIRM   = 10

    frames_in_down  = 0
    stuck_threshold = 120
    cooldown_frames = 0
    COOLDOWN        = 15

    total_frames = [0]

    WARMUP_FRAMES   = 60
    REP_START_ANGLE = 130
    warmup_angles  = []
    thresholds_set = False
    down_thresh    = 120.0
    up_thresh      = 145.0
    baseline_knee  = 160.0

    pelvic_baseline        = None
    pelvic_samples         = []
    PELVIC_BASELINE_FRAMES = 60
    TRUNK_LIMIT            = 40.0
    PELVIC_DROP_LIMIT      = 15.0

    prev_knee = [None]

    def to_bool(val):
        return bool(val)

    def to_float(val, ndigits=1):
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return 0.0
        return round(v, ndigits)

    def calc_pelvic(lm):
        hip_l_x = lm[23].x;  hip_l_y = lm[23].y
        hip_r_x = lm[24].x;  hip_r_y = lm[24].y
        hip_width  = float(np.linalg.norm(
            np.array([hip_r_x, hip_r_y]) - np.array([hip_l_x, hip_l_y])
        )) + 1e-6
        hip_y_diff = abs(hip_r_y - hip_l_y)
        return float(round((hip_y_diff / hip_width) * 100, 2))

    def landmarks_visible(lm, indices):
        return all(lm[i].visibility >= 0.70 for i in indices)

    def calc_valgus(lm, side):
        if side == "left":
            hip_x, knee_x, ankle_x = lm[23].x, lm[25].x, lm[27].x
            deviation = knee_x - (hip_x + ankle_x) / 2.0
        else:
            hip_x, knee_x, ankle_x = lm[24].x, lm[26].x, lm[28].x
            deviation = (hip_x + ankle_x) / 2.0 - knee_x
        return float(max(0.0, deviation))

    def finalise_rep(fc, forced=False):
        nonlocal rep_count, correct_reps, wrong_reps, stage
        nonlocal rep_min_knee, rep_max_knee, rep_worst_pelv
        nonlocal rep_worst_valgus, rep_min_trunk
        nonlocal frames_in_down, cooldown_frames

        print(
            f"REP {rep_count+1}",
            f"min_knee={rep_min_knee:.1f}",
            f"max_knee={rep_max_knee:.1f}",
            f"pelv={rep_worst_pelv:.1f}",
            f"valgus={rep_worst_valgus:.3f}",
            f"trunk={rep_min_trunk:.1f}",
            f"forced={forced}"
        )

        rep_count      += 1
        stage           = "up"
        frames_in_down  = 0
        cooldown_frames = COOLDOWN

        depth_ok    = to_bool(rep_min_knee < min(120, down_thresh + 5))
        lockout_ok  = to_bool(rep_max_knee > up_thresh)
        pelv_ok     = to_bool(rep_worst_pelv < PELVIC_DROP_LIMIT)
        valgus_ok   = to_bool(rep_worst_valgus < KNEE_VALGUS_LIMIT)
        trunk_ok    = to_bool(rep_min_trunk > TRUNK_LIMIT)
        rep_correct = to_bool(depth_ok and lockout_ok and pelv_ok and valgus_ok and trunk_ok)

        print(
            f"CHECKS -> "
            f"depth={depth_ok} "
            f"lockout={lockout_ok} "
            f"pelvis={pelv_ok} "
            f"valgus={valgus_ok} "
            f"trunk={trunk_ok}"
        )

        rep_issues    = analyze_rep_debug(frame_buffer, {"min_knee": rep_min_knee})
        coach_message = ai_coach(rep_issues)

        print(f"DEBUG ISSUES: {rep_issues}")
        print(f"COACH: {coach_message}")

        if rep_correct:
            correct_reps += 1
        else:
            wrong_reps += 1
            if not depth_ok:
                wrong_events.append({
                    "frame":     int(fc),
                    "joint":     "knee_depth",
                    "angle_deg": to_float(rep_min_knee, 1),
                    "note":      (f"Insufficient depth — "
                                  f"{rep_min_knee:.0f}° (need < {down_thresh+5:.0f}°)")
                })
            if not lockout_ok:
                wrong_events.append({
                    "frame":     int(fc),
                    "joint":     "knee_lockout",
                    "angle_deg": to_float(rep_max_knee, 1),
                    "note":      (f"Did not stand fully — "
                                  f"{rep_max_knee:.0f}° (need > {up_thresh:.0f}°)"
                                  + (" [forced/incomplete]" if forced else ""))
                })
            if not pelv_ok:
                wrong_events.append({
                    "frame":     int(fc),
                    "joint":     "pelvis",
                    "angle_deg": to_float(rep_worst_pelv, 1),
                    "note":      (f"Pelvic drop {rep_worst_pelv:.1f}% "
                                  f"(limit {PELVIC_DROP_LIMIT}%) — strengthen hip abductors")
                })
            if not valgus_ok:
                wrong_events.append({
                    "frame":     int(fc),
                    "joint":     "knee_valgus",
                    "angle_deg": to_float(rep_worst_valgus * 100, 1),
                    "note":      f"Knee valgus {rep_worst_valgus*100:.1f}% — cue knee out over little toe"
                })
            if not trunk_ok:
                wrong_events.append({
                    "frame":     int(fc),
                    "joint":     "trunk_lean",
                    "angle_deg": to_float(rep_min_trunk, 1),
                    "note":      f"Trunk lean this rep — hip angle {rep_min_trunk:.0f}° (need > {TRUNK_LIMIT:.0f}°)"
                })

        frame_data.append({
            "rep":         int(rep_count),
            "min_knee":    to_float(rep_min_knee, 1),
            "max_knee":    to_float(rep_max_knee, 1),
            "pelvic_drop": to_float(rep_worst_pelv, 1),
            "max_valgus":  to_float(rep_worst_valgus * 100, 1),
            "min_trunk":   to_float(rep_min_trunk, 1),
            "depth_ok":    to_bool(depth_ok),
            "lockout_ok":  to_bool(lockout_ok),
            "pelv_ok":     to_bool(pelv_ok),
            "valgus_ok":   to_bool(valgus_ok),
            "trunk_ok":    to_bool(trunk_ok),
            "correct":     to_bool(rep_correct),
            "forced":      to_bool(forced),
            "issues":      rep_issues,
            "coach":       coach_message,
        })

        rep_min_knee     = 180.0
        rep_max_knee     = 0.0
        rep_worst_pelv   = 0.0
        rep_worst_valgus = 0.0
        rep_min_trunk    = 180.0

        frame_buffer.clear()

    def pf(frame, fc, total):
        nonlocal stage, frames_in_down, seen_standing
        nonlocal standing_frame_count, cooldown_frames
        nonlocal rep_min_knee, rep_max_knee, rep_worst_pelv
        nonlocal rep_worst_valgus, rep_min_trunk
        nonlocal thresholds_set, down_thresh, up_thresh, baseline_knee
        nonlocal down_confirm_count, pelvic_baseline
        nonlocal active_side_locked
        total_frames[0] = fc

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if not res.pose_landmarks:
            return frame

        lm = res.pose_landmarks.landmark

        if not landmarks_visible(lm, [23, 24, 25, 26, 27, 28, 11]):
            return frame

        lh_l = get_landmark(lm, 23)
        lk_l = get_landmark(lm, 25)
        la_l = get_landmark(lm, 27)
        ls   = get_landmark(lm, 11)

        lh_r = get_landmark(lm, 24)
        lk_r = get_landmark(lm, 26)
        la_r = get_landmark(lm, 28)

        left_knee_raw  = float(calculate_angle(lh_l, lk_l, la_l))
        right_knee_raw = float(calculate_angle(lh_r, lk_r, la_r))

        if fc < WARMUP_FRAMES:
            warmup_left_angles.append(left_knee_raw)
            warmup_right_angles.append(right_knee_raw)

        if active_side_locked is None and fc >= WARMUP_FRAMES:
            if len(warmup_left_angles) >= 5 and len(warmup_right_angles) >= 5:
                motion_left  = float(np.std(warmup_left_angles))
                motion_right = float(np.std(warmup_right_angles))
                active_side_locked = "left" if motion_left > motion_right else "right"
            else:
                active_side_locked = "left" if left_knee_raw <= right_knee_raw else "right"

        if active_side_locked is not None:
            active_side = active_side_locked
        else:
            active_side = "left" if left_knee_raw <= right_knee_raw else "right"

        if active_side == "left":
            raw_k           = left_knee_raw
            active_lk       = lm[25]
            active_lh       = lh_l
            active_knee_idx = 25
        else:
            raw_k           = right_knee_raw
            active_lk       = lm[26]
            active_lh       = lh_r
            active_knee_idx = 26

        # Step 1: use SignalSmoother instead of RollingMean
        knee_k = float(smoother.update(raw_k))
        knee_angles.append(knee_k)

        vel = 0.0
        if prev_knee[0] is not None:
            vel = knee_k - prev_knee[0]
        prev_knee[0] = knee_k

        hip = float(calculate_angle(ls, active_lh,
                    get_landmark(lm, active_knee_idx)))
        hip_angles.append(hip)

        pelvic_raw = calc_pelvic(lm)
        pelvic_raw = np.clip(pelvic_raw, 0, 40)

        if fc < WARMUP_FRAMES:
            warmup_angles.append(knee_k)
        elif not thresholds_set and len(warmup_angles) >= 5:
            baseline_knee = float(np.percentile(warmup_angles, 90))
            if baseline_knee > 130:
                down_thresh = float(max(105, baseline_knee - 25))
                up_thresh   = float(max(135, baseline_knee - 10))
            thresholds_set = True

        if fc < PELVIC_BASELINE_FRAMES:
            pelvic_samples.append(pelvic_raw)
        if fc == PELVIC_BASELINE_FRAMES and pelvic_baseline is None:
            pelvic_baseline = float(np.median(pelvic_samples))

        base = pelvic_baseline if pelvic_baseline is not None else 0.0
        pelvic = float(round(max(0.0, pelvic_raw - base), 2))
        pelvic_drops.append(pelvic)

        rep_min_knee     = float(min(rep_min_knee, knee_k))
        rep_max_knee     = float(max(rep_max_knee, knee_k))
        rep_worst_pelv   = float(max(rep_worst_pelv, pelvic))
        rep_worst_valgus = float(max(rep_worst_valgus, calc_valgus(lm, active_side)))
        rep_min_trunk    = float(min(rep_min_trunk, hip))

        frame_buffer.append({
            "frame": fc,
            "knee":  knee_k,
            "vel":   vel,
            "stage": stage,
        })

        # Step 6: segmenter update + elite scoring
        completed_rep = segmenter.update(knee_k, vel, fc)
        if completed_rep is not None:
            feat  = extract_features(completed_rep)
            score = score_rep(feat)
            coach = elite_coach(score, feat)
            print(f"REP DONE")
            print(f"Score: {score}")
            print(f"Coach: {coach}")

        bad_k    = knee_k > 170
        bad_pelv = pelvic > (PELVIC_DROP_LIMIT * 0.7)

        if fc == WARMUP_FRAMES:
            seen_standing = True

        if knee_k > (up_thresh - 10):
            standing_frame_count += 1
            if standing_frame_count >= STANDING_CONFIRM:
                if not seen_standing:
                    print(f"STANDING frame={fc} knee={knee_k:.1f}")
                seen_standing = True
        else:
            standing_frame_count = 0

        if cooldown_frames > 0:
            cooldown_frames -= 1

        if stage == "up":
            if knee_k < min(REP_START_ANGLE, down_thresh):
                print(
                    f"DOWN CANDIDATE frame={fc} "
                    f"knee={knee_k:.1f} "
                    f"seen={seen_standing} "
                    f"cool={cooldown_frames}"
                )
            if (
                knee_k < down_thresh
                and seen_standing
                and cooldown_frames == 0
            ):
                down_confirm_count += 1
                if down_confirm_count >= DOWN_CONFIRM:
                    print(f"DOWN START frame={fc} knee={knee_k:.1f}")
                    stage              = "down"
                    frames_in_down     = 0
                    down_confirm_count = 0
            else:
                down_confirm_count = 0

        elif stage == "down":
            print(f"DOWN STATE frame={fc} knee={knee_k:.1f}")
            frames_in_down += 1

            if knee_k > up_thresh:
                print(f"REP COMPLETE frame={fc} knee={knee_k:.1f}")
                finalise_rep(fc, forced=False)

            elif frames_in_down >= stuck_threshold:
                finalise_rep(fc, forced=True)

        draw_pose_skyblue(frame, res.pose_landmarks)
        draw_angle_arc(frame, active_lk, knee_k, bad=bad_k)

        live_fs = "---"
        if rep_count > 0:
            live_error_rate = wrong_reps / rep_count
            score = max(1, min(10, round(10 - live_error_rate * 5)))
            live_fs = f"{score}/10"

        draw_footer_hud(frame, [
            ("REPS",    str(rep_count)),
            ("CORRECT", str(correct_reps)),
            ("WRONG",   str(wrong_reps)),
            ("STAGE",   stage.upper()),
            ("FORM",    live_fs),
        ])
        draw_pcl_logo(frame)

        return frame

    snaps = process_video_or_image(
        path, is_video, pf,
        output_path=output_path,
        analysis_skip=1,
        progress_uid=progress_uid,
    )
    pose.close()

    if stage == "down" and rep_min_knee < down_thresh + 10:
        finalise_rep(fc=total_frames[0], forced=True)

    if session_id:
        save_wrong_angle_log(
            "single_leg_squat", session_id, source_filename, wrong_events)

    if is_video and len(knee_angles) < 10:
        raise ValueError("No reliable single-leg squat motion detected.")

    avg_k = to_float(np.mean([r["min_knee"] for r in frame_data]), 1) if frame_data else 0.0
    min_k = to_float(np.min(knee_angles),   1) if knee_angles  else 0.0
    avg_h = to_float(np.mean([r["min_trunk"] for r in frame_data]), 1) if frame_data else 0.0
    avg_p = to_float(np.mean([r["pelvic_drop"] for r in frame_data]), 2) if frame_data else 0.0

    issues    = []
    strengths = []

    depth_target = down_thresh + 5
    if min_k > depth_target + 20:
        issues.append(
            f"Very shallow single-leg squat ({min_k}° min knee) — aim for ≈90°")
    elif min_k > depth_target:
        issues.append(f"Insufficient depth ({min_k}°) — aim for ≈90°")
    elif min_k < 75:
        strengths.append(f"Excellent single-leg squat depth ({min_k}°)")
    else:
        strengths.append(f"Good single-leg squat depth ({min_k}°)")

    if avg_p > PELVIC_DROP_LIMIT:
        issues.append(
            f"Pelvic drop detected ({avg_p:.1f}%) — strengthen hip abductors")
    elif avg_p < 5:
        strengths.append(f"Excellent pelvic stability ({avg_p:.1f}%)")
    else:
        strengths.append(f"Good pelvic control ({avg_p:.1f}%)")

    if avg_h < TRUNK_LIMIT - 10:
        issues.append(f"Severe trunk lean ({avg_h}°)")
    elif avg_h < TRUNK_LIMIT:
        issues.append(f"Excessive trunk lean ({avg_h}°)")
    else:
        strengths.append(f"Upright torso maintained ({avg_h}°)")

    if correct_reps == rep_count and rep_count > 0:
        strengths.append("All reps correct!")
    elif correct_reps > 0:
        strengths.append(f"{correct_reps}/{rep_count} reps with good form")

    if not issues:
        issues = ["No major form issues detected"]

    error_rate = wrong_reps / rep_count if rep_count > 0 else 1
    form_score = int(max(1, min(10, round(10 - error_rate * 5))))

    return {
        "exercise"         : "Single Leg Squat",
        "rep_count"        : int(rep_count),
        "correct_reps"     : int(correct_reps),
        "wrong_reps"       : int(wrong_reps),
        "avg_knee_angle"   : avg_k,
        "min_knee_angle"   : min_k,
        "avg_hip_angle"    : avg_h,
        "avg_pelvic_drop"  : avg_p,
        "form_score"       : form_score,
        "issues"           : issues,
        "strengths"        : strengths,
        "per_rep"          : frame_data,
        "snapshots"        : snaps,
        "wrong_angle_count": int(len(wrong_events)),
        "_wrong_events"    : wrong_events,
        "metrics": [
            # {"label": "Total Reps",        "value": str(rep_count)},
            # {"label": "Correct Reps",      "value": str(correct_reps)},
            # {"label": "Wrong Reps",        "value": str(wrong_reps)},
            # {"label": "Avg Knee Angle",    "value": f"{avg_k}°"},
            # {"label": "Min Knee (Depth)",  "value": f"{min_k}°"},
            # {"label": "Hip Angle",         "value": f"{avg_h}°"},
            # {"label": "Pelvic Drop",       "value": f"{avg_p}%"},
            # {"label": "Form Score",        "value": f"{form_score}/10"},
        ],
    }