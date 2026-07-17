import cv2
import numpy as np
from utils import (
    mp_pose, get_landmark, calculate_angle, draw_angle_arc,
    process_video_or_image, save_wrong_angle_log, draw_pose_skyblue,
    set_progress, frame_to_b64,
)
from hud_overlay import draw_footer_hud, draw_pcl_logo

# ── Height estimator (same as v4) ────────────────────────────
def _estimate_height_cm(lm, samples):
    MIN_VIS = 0.4
    def y(i): return lm[i].y
    def v(i): return lm[i].visibility

    hip_y = sh_y = ank_y = None
    if v(23) > MIN_VIS and v(24) > MIN_VIS: hip_y = (y(23)+y(24))/2
    elif v(23) > MIN_VIS: hip_y = y(23)
    elif v(24) > MIN_VIS: hip_y = y(24)
    if v(27) > MIN_VIS and v(28) > MIN_VIS: ank_y = (y(27)+y(28))/2
    elif v(27) > MIN_VIS: ank_y = y(27)
    elif v(28) > MIN_VIS: ank_y = y(28)
    if v(11) > MIN_VIS and v(12) > MIN_VIS: sh_y = (y(11)+y(12))/2
    elif v(11) > MIN_VIS: sh_y = y(11)
    elif v(12) > MIN_VIS: sh_y = y(12)

    est = None
    if hip_y is not None and ank_y is not None:
        span = abs(ank_y - hip_y)
        if span > 0.04: est = (span / 0.53) * 170.0
    if est is None and sh_y is not None and ank_y is not None:
        span = abs(ank_y - sh_y)
        if span > 0.07: est = (span / 0.85) * 170.0
    if est is None and sh_y is not None and hip_y is not None:
        span = abs(hip_y - sh_y)
        if span > 0.02: est = (span / 0.32) * 170.0
    if est is None and v(0) > MIN_VIS and ank_y is not None:
        span = abs(ank_y - y(0))
        if span > 0.08: est = (span / 0.92) * 170.0

    if est is not None:
        est = max(140.0, min(210.0, round(est, 0)))
        samples.append(est)
    if len(samples) >= 3:
        recent = samples[-30:]
        return float(sorted(recent)[len(recent)//2])
    return 0.0


def _score_landing(avg_la):
    if   avg_la >= 150: return 10
    elif avg_la >= 135: return 8
    elif avg_la >= 115: return 6
    elif avg_la >= 95:  return 4
    else:               return 2

def _score_form(takeoff_knees, landing_knees):
    bad_to = sum(1 for k in takeoff_knees if k > 145) if takeoff_knees else 0
    bad_la = sum(1 for k in landing_knees if k < 90)  if landing_knees else 0
    ref_n  = max(1, len(takeoff_knees) + len(landing_knees))
    bad_r  = (bad_to + bad_la) / ref_n
    return max(4, min(10, round(10 - bad_r * 8)))


def analyse_vertical_jump(path, is_video, output_path=None, session_id=None,
                           source_filename="", progress_uid=None):

    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    # ── Collected per-frame data ──────────────────────────────
    knee_angles_all = []
    hip_angles_all  = []
    wrong_events    = []
    all_hip_y       = []          # (fc, hip_y_norm)
    all_knee_fc     = []          # parallel to knee_angles_all
    fps_capture     = [30.0]
    height_samples  = []
    person_height_cm = [0.0]

    # ── Per-jump live tracking state ──────────────────────────
    # Baseline built from first 15% of frames
    _baseline_y   = [None]
    _baseline_buf = []
    _air_start_fc = [None]       # frame when airborne started
    _in_air       = [False]
    _peak_frame   = [None]       # best annotated frame during air
    _peak_elev    = [0.0]

    # All jumps detected so far
    jump_results  = []
    jump_counter  = [0]

    # ── HUD live state ────────────────────────────────────────
    live_hud = {"jmp_ht":"---","flt_time":"---","lnd_scr":"---","form":"---","jump_no":"0"}

    def _push_jump_event(jump_data, frame_b64):
        """Push SSE event with per-jump result immediately."""
        if not progress_uid:
            return
        pct = min(94, int(len(all_hip_y) / max(1, total_frames[0]) * 90))
        event = {
            "pct": pct,
            "label": f"Jump {jump_data['jump_no']} analysed — height {jump_data['height_cm']}cm",
            "jump_event": {**jump_data, "frame_b64": frame_b64}
        }
        set_progress(progress_uid, pct, event["label"], jump_event=event["jump_event"])

    total_frames = [1]

    def pf(frame, fc, total):
        nonlocal live_hud
        total_frames[0] = max(total, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if not res.pose_landmarks:
            draw_footer_hud(frame, _build_hud_items(live_hud))
            draw_pcl_logo(frame)
            return frame

        lm  = res.pose_landmarks.landmark
        lh  = get_landmark(lm, 23); lk = get_landmark(lm, 25); la = get_landmark(lm, 27)
        ls  = get_landmark(lm, 11); rh = get_landmark(lm, 24); rk = get_landmark(lm, 26)
        ra  = get_landmark(lm, 28)

        l_k   = calculate_angle(lh, lk, la)
        r_k   = calculate_angle(rh, rk, ra)
        avg_k = (l_k + r_k) / 2
        hip   = calculate_angle(ls, lh, lk)

        knee_angles_all.append(avg_k)
        hip_angles_all.append(hip)
        all_knee_fc.append(fc)

        cur_hip_y = (lm[23].y + lm[24].y) / 2
        all_hip_y.append((fc, cur_hip_y))

        h_est = _estimate_height_cm(lm, height_samples)
        if h_est > 0:
            person_height_cm[0] = h_est

        # ── Baseline: first 15% of frames ────────────────────
        if total > 0 and fc <= max(5, int(total * 0.15)):
            _baseline_buf.append(cur_hip_y)
            _baseline_y[0] = float(np.median(_baseline_buf))

        baseline = _baseline_y[0]
        fps_live  = fps_capture[0] if fps_capture[0] > 0 else 30.0

        # Draw skeleton + arcs
        draw_pose_skyblue(frame, res.pose_landmarks)
        draw_angle_arc(frame, lm[25], avg_k, bad=(avg_k > 150))
        draw_angle_arc(frame, lm[23], hip,   bad=(hip < 130), color=(0,200,255))

        # ── Per-jump airborne detection ───────────────────────
        if baseline is not None:
            elevation = baseline - cur_hip_y
            AIR_THRESH  = 0.06

            if not _in_air[0]:
                # Check entry into air
                if elevation > AIR_THRESH:
                    _in_air[0]       = True
                    _air_start_fc[0] = fc
                    _peak_frame[0]   = None
                    _peak_elev[0]    = elevation
            else:
                # In air — track peak frame
                if elevation > _peak_elev[0]:
                    _peak_elev[0]  = elevation
                    _peak_frame[0] = frame_to_b64(frame)

                # Check landing (elevation drops below half threshold for 3 frames)
                if elevation < AIR_THRESH * 0.5:
                    # Jump just completed
                    air_start = _air_start_fc[0]
                    air_end   = fc
                    air_frames = air_end - air_start

                    # Require at least 3 frames airborne
                    if air_frames >= 3:
                        flight_s   = air_frames / fps_live
                        flight_ms  = round(flight_s * 1000)
                        flight_ms  = max(0, min(900, flight_ms))
                        t_half     = flight_s / 2.0
                        height_cm  = round(0.5 * 9.81 * t_half**2 * 100, 1)
                        height_cm  = max(0.0, min(80.0, height_cm))

                        # Knee angles for this jump's phases
                        idx_start = max(0, air_start - int(fps_live * 0.8))
                        idx_air   = air_start
                        idx_land  = min(len(knee_angles_all)-1, air_end + int(fps_live))

                        # Map frame indices to array positions
                        def fc_to_pos(target_fc):
                            return min(range(len(all_knee_fc)),
                                       key=lambda i: abs(all_knee_fc[i]-target_fc),
                                       default=0)

                        pos_start = fc_to_pos(idx_start)
                        pos_air   = fc_to_pos(idx_air)
                        pos_land  = fc_to_pos(idx_land)

                        takeoff_k = knee_angles_all[pos_start:pos_air]
                        landing_k = knee_angles_all[pos_air:pos_land]

                        avg_to  = round(float(np.min(takeoff_k)),  1) if takeoff_k else 0.0
                        avg_la  = round(float(np.mean(landing_k)), 1) if landing_k else 0.0
                        lnd_scr = _score_landing(avg_la)
                        frm_scr = _score_form(takeoff_k, landing_k)

                        jump_counter[0] += 1
                        jno = jump_counter[0]

                        jump_data = {
                            "jump_no":       jno,
                            "height_cm":     height_cm,
                            "flight_ms":     flight_ms,
                            "takeoff_angle": avg_to,
                            "landing_angle": avg_la,
                            "landing_score": lnd_scr,
                            "form_score":    frm_scr,
                        }
                        jump_results.append(jump_data)

                        # Push SSE event immediately
                        peak_b64 = _peak_frame[0] or frame_to_b64(frame)
                        _push_jump_event(jump_data, peak_b64)

                        # Update HUD
                        live_hud = {
                            "jump_no":  str(jno),
                            "jmp_ht":   f"{height_cm}cm",
                            "flt_time": f"{flight_ms}ms",
                            "lnd_scr":  f"{lnd_scr}/10",
                            "form":     f"{frm_scr}/10",
                        }

                    _in_air[0]       = False
                    _air_start_fc[0] = None
                    _peak_frame[0]   = None
                    _peak_elev[0]    = 0.0

        # ── Draw jump counter overlay ─────────────────────────
        h_str = f"{int(person_height_cm[0])}cm" if person_height_cm[0] > 0 else "---"
        draw_footer_hud(frame, [
            ("JUMP #",   live_hud.get("jump_no","0")),
            ("JMP HT",   live_hud.get("jmp_ht","---")),
            ("FORM",     live_hud.get("form","---")),
        ])
        draw_pcl_logo(frame)
        return frame

    def _build_hud_items(h):
        return [
            ("JUMP #",   h.get("jump_no","0")),
            ("JMP HT",   h.get("jmp_ht","---")),
            ("FORM",     h.get("form","---")),
        ]

    # ── Capture FPS ───────────────────────────────────────────
    if is_video:
        _cap = cv2.VideoCapture(path)
        if _cap.isOpened():
            fps_capture[0] = _cap.get(cv2.CAP_PROP_FPS) or 30.0
        _cap.release()

    snaps = process_video_or_image(
        path, is_video, pf,
        output_path=output_path,
        snap_pcts=[0.1, 0.3, 0.5, 0.7, 0.9],
        analysis_skip=1,
        progress_uid=progress_uid,
    )
    pose.close()

    if session_id:
        save_wrong_angle_log("vertical_jump", session_id, source_filename, wrong_events)
    if is_video and len(all_hip_y) < 10:
        raise ValueError("No reliable vertical jump motion detected.")

    fps = fps_capture[0]

    # Finalize height
    if height_samples:
        all_s = sorted(height_samples)
        person_height_cm[0] = float(all_s[len(all_s)//2])

    # ── Aggregate metrics across all jumps ────────────────────
    jump_count    = len(jump_results)
    avg_height    = round(np.mean([j["height_cm"]     for j in jump_results]), 1) if jump_results else 0.0
    best_height   = round(max([j["height_cm"]         for j in jump_results]), 1) if jump_results else 0.0
    avg_flight    = round(np.mean([j["flight_ms"]     for j in jump_results]))    if jump_results else 0
    avg_lnd_scr   = round(np.mean([j["landing_score"] for j in jump_results]))   if jump_results else 0
    avg_frm_scr   = round(np.mean([j["form_score"]    for j in jump_results]))    if jump_results else 4
    avg_takeoff   = round(np.mean([j["takeoff_angle"] for j in jump_results]), 1) if jump_results else 0.0
    avg_landing   = round(np.mean([j["landing_angle"] for j in jump_results]), 1) if jump_results else 0.0

    # Keep v4 fallback if no live jumps detected
    if jump_count == 0 and len(all_hip_y) >= 10:
        hip_y_vals  = [y for _, y in all_hip_y]
        n           = len(hip_y_vals)
        base_n      = max(3, int(n * 0.15))
        standing_y  = float(np.median(hip_y_vals[:base_n]))
        hip_range   = max(hip_y_vals) - min(hip_y_vals)
        air_thresh  = max(0.008, hip_range * 0.20)
        min_air_f   = max(2, int(0.06 * fps))

        flags = [(standing_y - y) > air_thresh for _, y in all_hip_y]
        blocks = []
        in_b = False; bs = 0
        for i, flag in enumerate(flags):
            if flag and not in_b:  in_b=True; bs=i
            elif not flag and in_b: in_b=False; blocks.append((bs,i-1))
        if in_b: blocks.append((bs,len(flags)-1))
        blocks = [(s,e) for s,e in blocks if (e-s+1)>=min_air_f]

        if blocks:
            best         = max(blocks, key=lambda b:b[1]-b[0])
            air_s, air_e = best
            ft_s         = (all_hip_y[air_e][0] - all_hip_y[air_s][0]) / fps
            flight_ms    = max(0, min(900, round(ft_s*1000)))
            t_half       = ft_s / 2.0
            best_height  = max(0.0, min(80.0, round(0.5*9.81*t_half**2*100, 1)))
            avg_height   = best_height
            jump_count   = len(blocks)

            mid = n // 2
            avg_takeoff = round(float(np.min(knee_angles_all[:mid//2])),  1) if knee_angles_all else 0.0
            avg_landing = round(float(np.mean(knee_angles_all[mid:])),    1) if knee_angles_all else 0.0
            avg_lnd_scr = _score_landing(avg_landing)
            avg_frm_scr = _score_form(knee_angles_all[:mid//2], knee_angles_all[mid:])
            avg_flight  = flight_ms

    # ── Issues / Strengths ────────────────────────────────────
    issues = []; strengths = []

    if avg_takeoff > 160:
        issues.append(f"Almost no takeoff crouch ({avg_takeoff}°) — bend knees to ~90-110°")
    elif avg_takeoff > 145:
        issues.append(f"Shallow takeoff crouch ({avg_takeoff}°)")
    elif avg_takeoff > 0:
        strengths.append(f"Good pre-jump knee bend ({avg_takeoff}°)")

    if avg_landing > 0:
        if avg_landing < 90:
            issues.append(f"Very stiff landing ({avg_landing}°)")
        elif avg_landing < 115:
            issues.append(f"Hard landing — bend knees more on contact ({avg_landing}°)")
        else:
            strengths.append(f"Controlled landing ({avg_landing}°)")

    if best_height >= 50:   strengths.append(f"Elite jump height ({best_height}cm)")
    elif best_height >= 35: strengths.append(f"Good jump height ({best_height}cm)")
    elif best_height > 0:   issues.append(f"Low jump height ({best_height}cm) — improve explosive power")

    if jump_count >= 3:
        strengths.append(f"{jump_count} jumps detected and individually analysed")

    if not issues:
        issues = ["No major form issues detected"]

    h_str  = f"{int(person_height_cm[0])}cm" if person_height_cm[0] > 0 else "N/A"
    ht_str = f"{best_height}cm" if best_height > 0 else "N/A"
    ft_str = f"{avg_flight}ms"   if avg_flight  > 0 else "N/A"

    return {
        "exercise":          "Vertical Jump",
        "jump_count":        jump_count,
        "correct_jumps":     jump_count,
        "wrong_jumps":       0,
        "jump_height_cm":    best_height,
        "avg_height_cm":     avg_height,
        "flight_time_ms":    avg_flight,
        "avg_takeoff_angle": avg_takeoff,
        "avg_landing_angle": avg_landing,
        "person_height_cm":  person_height_cm[0],
        "landing_score":     avg_lnd_scr,
        "form_score":        avg_frm_scr,
        "per_jump":          jump_results,
        "issues":            issues,
        "strengths":         strengths,
        "snapshots":         snaps,
        "wrong_angle_count": len(wrong_events),
        "_wrong_events":     wrong_events,
        "metrics": [
            {"label": "Jumps Detected",  "value": str(jump_count)},
            {"label": "Best Height",     "value": ht_str},
            {"label": "Avg Height",      "value": f"{avg_height}cm"},
            {"label": "Person Height",   "value": h_str},
            {"label": "Form Score",      "value": f"{avg_frm_scr}/10"},
        ],
    }