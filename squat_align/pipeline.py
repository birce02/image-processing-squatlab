"""End-to-end pipeline: poses -> features -> repetitions -> DTW per repetition -> spatial alignment -> overlay video + metrics."""
import csv
import json
import os
import shutil
import subprocess

import cv2
import numpy as np

from .ffmpeg_util import find_ffmpeg
from . import features as fe
from . import pose as ps
from . import render as rd
from . import spatial as sp
from . import temporal as tp
from .pose import IDX, SEGMENTS

DIFF_DEG = 15.0          # a limb is "different" if its 2D direction differs by more than this after alignment
JOINT_DIST_FRAC = 0.07   # joint marker turns red if further than this fraction of the standing height
KNEE = fe.FEATURE_NAMES.index("knee")
TILT_LIMBS = ["l_trunk", "r_trunk", "l_thigh", "l_shank", "r_thigh", "r_shank"]
ARM_SEGMENTS = {"l_uarm", "l_farm", "r_uarm", "r_farm"}
MIN_LIMB_COVERAGE_PCT = 20.0
WEAK_LIMB_PCT = 50.0


# --------------------------------------------------------------------------- analysis
def _per_segment_error(ref_pts, usr_pts):
    """Mean 2D direction difference (deg) per limb over all frames -> shows WHICH limb differs."""
    out = {}
    for name, a, b in SEGMENTS:
        if name in rd.SKIP_COMPARE:
            continue
        e = []
        for t in range(len(ref_pts)):
            P, Q = ref_pts[t], usr_pts[t]
            if np.isnan(P[[IDX[a], IDX[b]]]).any() or np.isnan(Q[[IDX[a], IDX[b]]]).any():
                continue
            e.append(rd.angle_diff(rd.seg_angle(P, a, b), rd.seg_angle(Q, a, b)))
        out[name] = float(np.mean(e)) if e else float("nan")
    return out


def _limb_angle_error(ref_pts, usr_pts):
    v = [x for x in _per_segment_error(ref_pts, usr_pts).values() if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def _nme(ref_pts, usr_pts, height):
    d = np.linalg.norm(ref_pts - usr_pts, axis=2)
    return float(np.nanmean(d) / height)


def _rms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def _nanmin(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.min()) if x.size else float("nan")


def _signed_limb_medians(ref_pts, usr_pts, status):
    ends = {n: (a, b) for n, a, b in SEGMENTS}
    out = {}
    for name in TILT_LIMBS:
        a, b = ends[name]
        d = []
        for t in range(len(usr_pts)):
            if status[t].get(name, ("", 0.0))[0] in ("match", "diff"):
                x = rd.seg_angle(usr_pts[t], a, b) - rd.seg_angle(ref_pts[t], a, b)
                d.append((x + 180.0) % 360.0 - 180.0)
        out[name] = float(np.median(d)) if d else float("nan")
    return out


def _limb_stats(status, sl):
    hits, frames = {}, {}
    for i, t in enumerate(sl):
        for n, (st, _) in status[t].items():
            if st in ("match", "diff"):
                lab = rd.LABEL[n]
                hits.setdefault(lab, []).append(st == "match")
                frames.setdefault(lab, set()).add(i)
    match = {lab: float(100.0 * np.mean(v)) for lab, v in hits.items()}
    covered = {lab: float(100.0 * len(frames[lab]) / len(sl)) for lab in hits}
    eligible = {lab: v for lab, v in match.items() if covered[lab] >= MIN_LIMB_COVERAGE_PCT}
    weakest = min(eligible, key=eligible.get) if eligible else None
    return match, covered, weakest, (eligible[weakest] if weakest else None)


def analyze(ref_path, usr_path, ref_range=None, usr_range=None, anchor="ankle", rotation="none", proportions="adapt",
            ref_rep=None, split=True, drop_deg=12.0, pose="mediapipe", mirror="auto", cache_dir="cache", band=0.35, arm_weight=0.3, log=print):
    """arm_weight = weight of the four arm segments in the overall match (legs and trunk count 1.0).
    ref_range / usr_range = frame windows (pose is only computed inside them).
    ref_rep = 1-based number of the reference repetition to use as template (default: most typical one).
    split=False treats the whole window as ONE repetition."""
    log("1/4 pose estimation")
    R = ps.extract(ref_path, cache_dir, backend=pose, frames=ref_range, log=log)
    U = ps.extract(usr_path, cache_dir, backend=pose, frames=usr_range, log=log)
    FR, mR = fe.feature_matrix(R["w3d"], R["vis"], return_mask=True)
    FU, mU = fe.feature_matrix(U["w3d"], U["vis"], return_mask=True)
    ra, rb = ref_range or (0, len(FR))
    ua, ub = usr_range or (0, len(FU))
    rb, ub = min(rb, len(FR)), min(ub, len(FU))
    # a person filmed from the other side (facing the other way) is compared with a mirrored reference
    face_r = sp.facing(R["xy"][ra:rb], FR[ra:rb, KNEE] * 90) if mirror != "off" else 0
    face_u = sp.facing(U["xy"][ua:ub], FU[ua:ub, KNEE] * 90) if mirror != "off" else 0
    mirrored = mirror == "on" or (mirror == "auto" and face_r * face_u < 0)
    # camera viewpoint of each video: a 2D comparison cannot remove an arbitrary change of view
    yaw_r, yaw_u = sp.view_yaw(R["w3d"][ra:rb]), sp.view_yaw(U["w3d"][ua:ub])
    view_diff = abs(yaw_r - yaw_u) if np.isfinite(yaw_r) and np.isfinite(yaw_u) else float("nan")
    view = {"reference_deg": yaw_r, "user_deg": yaw_u, "reference_label": sp.view_label(yaw_r), "user_label": sp.view_label(yaw_u),
            "difference_deg": view_diff, "level": ("unknown" if not np.isfinite(view_diff) else "severe" if view_diff >= 55 else "warning" if view_diff >= 30 else "ok")}
    if view["level"] in ("warning", "severe"):
        log(f"   WARNING: different camera views (reference {view['reference_label']}, user {view['user_label']}, "
            f"{view_diff:.0f} deg apart) - differences shown may come from the view, not from the movement")
    if mirrored:
        R = sp.mirror_landmarks(R, R["w"])
        log(f"   reference mirrored horizontally (reference faces {'right' if face_r > 0 else 'left'}, user faces {'right' if face_u > 0 else 'left'})")
    fe.check_quality(FR, "reference", window=(ra, rb), ok=R["ok"])
    fe.check_quality(FU, "user", window=(ua, ub), ok=U["ok"])
    reps_r = [(ra + s, ra + e) for s, e in fe.segment_reps(FR[ra:rb], R["fps"], drop_deg=drop_deg, split=split)]
    reps_u = [(ua + s, ua + e) for s, e in fe.segment_reps(FU[ua:ub], U["fps"], drop_deg=drop_deg, split=split)]
    t_idx = (ref_rep - 1) if ref_rep else fe.choose_template(reps_r, FR)
    rs, re = reps_r[t_idx]
    us, ue = reps_u[0][0], reps_u[-1][1]
    n_ref, n_usr = re - rs, ue - us
    knee_cov_ref = float(mR[rs:re, KNEE].mean())
    rep_quality = []
    for s, e in reps_u:
        cov = float(mU[s:e, KNEE].mean())
        why = []
        if cov < fe.MIN_KNEE_COVERAGE:
            why.append(f"knee angle measured in only {100 * cov:.0f}% of the frames")
        if knee_cov_ref < fe.MIN_KNEE_COVERAGE:
            why.append(f"knee angle measured in only {100 * knee_cov_ref:.0f}% of the reference repetition")
        rep_quality.append(dict(reliable=not why, reason="; ".join(why), knee_measured_pct=100 * cov))
    if not any(q["reliable"] for q in rep_quality):
        user_pcts = ", ".join("%.0f%%" % q["knee_measured_pct"] for q in rep_quality)
        raise fe.PoseQualityError(
            "No repetition could be analysed reliably: the knee angle was measured in too few frames of every repetition "
            f"(user {user_pcts}, reference template {100 * knee_cov_ref:.0f}%). "
            "Make sure only one person is in the picture and the whole body (head to feet) is visible, then choose another "
            "part of the video (From/To) or another video.")
    for k, q in enumerate(rep_quality):
        if not q["reliable"]:
            log(f"   WARNING: repetition {k + 1} is unreliable ({q['reason']}); its numbers should not be trusted")
    log(f"   reference: {len(reps_r)} repetition(s), template = #{t_idx + 1} (frames {rs}-{re - 1}); user: {len(reps_u)} repetition(s), frames {us}-{ue - 1}")

    log("2/4 temporal alignment (DTW per repetition)")
    map_dtw = np.full(n_usr, rs)
    map_eq = np.full(n_usr, rs)
    map_lin = np.full(n_usr, rs)
    rep_id = np.full(n_usr, -1)
    reps = []
    for k, (s, e) in enumerate(reps_u):
        cols = fe.usable_features(np.isfinite(FR[rs:re]), np.isfinite(FU[s:e]))
        if len(cols):
            path, cost = tp.dtw_align(fe.fill_nan(FR[rs:re][:, cols]), fe.fill_nan(FU[s:e][:, cols]), band=band,
                                      weights=fe.FEATURE_WEIGHTS[cols])
        else:
            path, cost = np.stack([tp.linear_map(n_ref, e - s), np.arange(e - s)], axis=1), float("nan")
        sl = slice(s - us, e - us)
        map_dtw[sl] = rs + tp.playback_map(path, e - s)
        map_eq[sl] = rs + tp.equal_index_map(n_ref, e - s)
        map_lin[sl] = rs + tp.linear_map(n_ref, e - s)
        rep_id[sl] = k
        reps.append(dict(s=s, e=e, path=path, cost=cost, features=[fe.FEATURE_NAMES[c] for c in cols], **rep_quality[k]))
    disp_rep = np.maximum.accumulate(np.where(rep_id >= 0, rep_id, 0))      # rep number shown during rests

    log("3/4 spatial alignment")
    knee_r = FR[:, KNEE] * 90
    knee_u = FU[:, KNEE] * 90
    Hr = sp.standing_height(R["xy"][rs:re], knee_r[rs:re])
    Hu = sp.standing_height(U["xy"][us:ue], knee_u[us:ue])
    scale = Hu / Hr if (np.isfinite(Hu) and np.isfinite(Hr) and Hr > 0) else 1.0
    usr_xy = U["xy"][us:ue]
    usr_ok = U["ok"][us:ue]
    scales = sp.bone_scales(R["xy"][rs:re], knee_r[rs:re], usr_xy, knee_u[us:ue], scale) if proportions == "adapt" else None

    def ref_pts(tmap, spatial, adapt=True, rot=0.0):
        P = R["xy"][tmap]
        if not spatial:
            return sp.naive_normalised(P, (R["w"], R["h"]), (U["w"], U["h"]))
        if adapt and scales is not None:
            return sp.retarget(P, usr_xy, scales, anchor, rot)
        return sp.transform_reference(P, usr_xy, scale, anchor, rot)

    rot_deg = 0.0
    if rotation == "global":
        p0 = ref_pts(map_dtw, True)
        rot_deg = sp.estimate_rotation(p0, usr_xy, sp.anchor(p0, anchor), sp.anchor(usr_xy, anchor), 1.0)
    modes = {"none": (map_eq, False), "time": (map_dtw, False), "space": (map_eq, True), "both": (map_dtw, True)}
    pts = {m: ref_pts(tm, spc, True, rot_deg if spc else 0.0) for m, (tm, spc) in modes.items()}

    # ---- per-repetition statistics (what a trainee wants to know about a set)
    status = [rd.compare_segments(pts["both"][t], usr_xy[t], R["ok"][map_dtw[t]], usr_ok[t], DIFF_DEG) for t in range(n_usr)]
    tilt_hint = {"checked": rotation == "none", "suspected": False, "estimated_deg": None, "signed_median_diff_deg": None}
    if rotation == "none":
        medians = _signed_limb_medians(pts["both"], usr_xy, status)
        suspected, estimate = sp.tilt_suspicion(medians)
        tilt_hint.update(suspected=suspected, estimated_deg=estimate if suspected else None, signed_median_diff_deg=medians)
        if suspected:
            log(f"   NOTE: the camera may be tilted by about {abs(estimate):.0f} deg (trunk, thighs and shanks are all rotated the same way); "
                "if the camera really is tilted, try --rotation global")
    rep_stats = []
    for k, rp in enumerate(reps):
        sl = np.arange(rp["s"] - us, rp["e"] - us)
        limb_match, limb_covered, weakest, weakest_pct = _limb_stats(status, sl)
        judged = [(n, st, d) for t in sl for n, (st, d) in status[t].items() if st in ("match", "diff")]
        hit = np.array([st == "match" for _, st, _ in judged], float)
        wts = np.array([arm_weight if n in ARM_SEGMENTS else 1.0 for n, _, _ in judged])
        match = 100.0 * float(np.sum(wts * hit) / np.sum(wts)) if judged and np.sum(wts) > 0 else float("nan")
        match_equal = 100.0 * float(np.mean(hit)) if judged else float("nan")
        per = {}
        for n, st, d in judged:
            per.setdefault(rd.LABEL[n], []).append(d)
        worst = max(per.items(), key=lambda kv: np.mean(kv[1])) if per else ("-", [float("nan")])
        rep_stats.append(dict(
            rep=k + 1, user_frames=[int(rp["s"]), int(rp["e"])], duration_s=(rp["e"] - rp["s"]) / U["fps"],
            tempo_vs_template=((rp["e"] - rp["s"]) / U["fps"]) / (n_ref / R["fps"]),
            depth_knee_deg=_nanmin(knee_u[rp["s"]:rp["e"]]), template_depth_knee_deg=_nanmin(knee_r[rs:re]),
            pose_rmse_deg=_rms((FR[map_dtw[sl]] - FU[rp["s"]:rp["e"]]) * 90),
            match_pct=float(match), match_pct_equal_weights=float(match_equal), worst_limb=worst[0], worst_limb_deg=float(np.mean(worst[1])),
            reliable=rp["reliable"], reason=rp["reason"], knee_measured_pct=float(rp["knee_measured_pct"]),
            dtw_features="+".join(rp["features"]),
            limb_match_pct=limb_match, limb_judged_pct=limb_covered, weakest_limb=weakest, weakest_limb_match_pct=weakest_pct))

    metrics = {
        "pose_backend": pose,
        "arm_weight": arm_weight,
        "view": view,
        "reference_mirrored": bool(mirrored), "facing": {"reference": int(face_r), "user": int(face_u)},
        "pose_seconds": {"reference": R["seconds"], "user": U["seconds"]},
        "pose_fusion_stats": ({"reference": R["fusion_stats"], "user": U["fusion_stats"]} if pose == "fusion" else None),
        "n_user_reps": len(reps_u), "n_ref_reps": len(reps_r), "template_rep": t_idx + 1,
        "reference_frames": [int(rs), int(re)], "user_frames": [int(us), int(ue)],
        "dtw_cost": float(np.nansum([r["cost"] for r in reps])), "scale": scale, "rotation_deg": rot_deg, "anchor": anchor,
        "proportions": proportions,
        "bone_scale_vs_height_scale": ({k: v / scale for k, v in scales.items() if k != "global"} if scales else None),
        "standing_height_px": {"reference": Hr, "user": Hu},
        "feature_rmse_deg": {
            "equal_index": _rms((FR[map_eq] - FU[us:ue]) * 90),
            "linear": _rms((FR[map_lin] - FU[us:ue]) * 90),
            "dtw": _rms((FR[map_dtw] - FU[us:ue]) * 90),
        },
        "landmark_error_pct_of_height": {m: 100 * _nme(pts[m], usr_xy, Hu) for m in modes},
        "limb_angle_error_deg": {m: _limb_angle_error(pts[m], usr_xy) for m in modes},
        "per_limb_angle_error_deg_aligned": _per_segment_error(pts["both"], usr_xy),
        "missing_landmark_pct": {"reference": float(100 * (1 - R["ok"][rs:re].mean())), "user": float(100 * (1 - usr_ok.mean()))},
        "reps": rep_stats,
        "unreliable_reps": [r["rep"] for r in rep_stats if not r["reliable"]],
        "camera_tilt_hint": tilt_hint,
    }
    if scales is not None:      # same alignment WITHOUT the proportion adaptation, for comparison
        p_no = ref_pts(map_dtw, True, adapt=False, rot=rot_deg)
        metrics["landmark_error_pct_of_height"]["both_without_proportions"] = 100 * _nme(p_no, usr_xy, Hu)
    return dict(R=R, U=U, FR=FR, FU=FU, rs=rs, re=re, us=us, ue=ue, reps=reps, rep_id=rep_id, disp_rep=disp_rep,
                path=reps[0]["path"], map_dtw=map_dtw, map_eq=map_eq, map_lin=map_lin, scale=scale, rot=rot_deg, pts=pts,
                usr_xy=usr_xy, usr_ok=usr_ok, Hu=Hu, metrics=metrics, ref_path=ref_path, usr_path=usr_path, anchor=anchor, mirrored=bool(mirrored))


# --------------------------------------------------------------------------- rendering
def _frames(path, start, end):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(start, end):
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def _ref_thumbs(a, height):
    thumbs = {}
    need = set(a["map_dtw"].tolist()) | set(a["map_eq"].tolist())
    lo, hi = min(need), max(need)
    for i, f in enumerate(_frames(a["ref_path"], lo, hi + 1)):
        if lo + i in need:
            if a.get("mirrored"):
                f = f[:, ::-1]
            s = height / f.shape[0]
            thumbs[lo + i] = cv2.resize(f, (int(f.shape[1] * s), height), interpolation=cv2.INTER_AREA)
    return thumbs


def _open_writer(path, size, fps):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        raise RuntimeError("cannot open video writer")
    return w


def _finalize(path):
    """Re-encode to H.264 (playable in browsers / PowerPoint) when ffmpeg is installed."""
    ff = find_ffmpeg()
    if ff:
        tmp = path + ".tmp.mp4"
        r = subprocess.run([ff, "-nostdin", "-v", "error", "-y", "-i", path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "23", "-preset", "veryfast", "-movflags", "+faststart", tmp],
                           stdin=subprocess.DEVNULL, timeout=600)
        if r.returncode == 0:
            os.replace(tmp, path)


def _diff_list(status):
    """Unique (label, delta) of differing limbs, largest first."""
    best = {}
    for k, (sv, d) in status.items():
        if sv == "diff":
            lab = rd.LABEL[k]
            best[lab] = max(best.get(lab, 0), d)
    return sorted(best.items(), key=lambda kv: -kv[1])


def _panel(frame, a, t, mode, out_h, title, with_status=True, max_items=2):
    """One annotated panel for user frame index t (relative to the segment). Returns (image, diffs)."""
    f = out_h / frame.shape[0]
    img = cv2.resize(frame, (int(frame.shape[1] * f), out_h), interpolation=cv2.INTER_AREA)
    tmap = a["map_dtw"] if mode in ("time", "both") else a["map_eq"]
    rp = a["pts"][mode][t] * f
    up = a["usr_xy"][t] * f
    rok = a["R"]["ok"][tmap[t]]
    resting = a["rep_id"][t] < 0                     # between two repetitions: nothing is compared
    with_status = with_status and not resting
    st = rd.draw_overlay(img, rp, up, rok, a["usr_ok"][t], DIFF_DEG, JOINT_DIST_FRAC * a["Hu"] * f, with_status)
    rd.legend(img, title + ("  (resting)" if resting else ""))
    s = max(0.42, out_h / 1500)
    rd.put_text(img, f"ref frame {tmap[t]} <-> user frame {a['us'] + t}", (8, out_h - 10), s, (255, 255, 255))
    vw = a["metrics"].get("view", {})
    if vw.get("level") in ("warning", "severe"):
        rd.put_text(img, f"VIEW MISMATCH: ref {vw['reference_label']} / user {vw['user_label']} - differences unreliable",
                    (8, out_h - 10 - int(56 * s * 1.5)), s * 0.85, (40, 160, 255))
    k = a["rep_id"][t]
    if k >= 0 and not a["reps"][k].get("reliable", True):
        rd.put_text(img, f"UNRELIABLE REP {k + 1} (knee found in {a['reps'][k]['knee_measured_pct']:.0f}% of frames)",
                    (8, out_h - 10 - int(84 * s * 1.5)), s * 0.85, (0, 200, 255))
    diffs = _diff_list(st)
    if with_status and diffs and max_items:
        txt = "differs: " + ", ".join(f"{l} {d:.0f}deg" for l, d in diffs[:max_items])
        rd.put_text(img, txt, (8, out_h - 10 - int(28 * s * 1.5)), s * 0.9, rd.BAD_COL)
    return img, diffs


def _sidebar(a, t, thumbs, out_h, width, diffs):
    sb = np.full((out_h, width, 3), 22, np.uint8)
    tmap = a["map_dtw"]
    th = thumbs[tmap[t]]
    w = width - 12
    hbox = int(out_h * 0.42)
    k = min(w / th.shape[1], hbox / th.shape[0])
    th = cv2.resize(th, (int(th.shape[1] * k), int(th.shape[0] * k)))
    x0 = 6 + (w - th.shape[1]) // 2
    sb[6:6 + th.shape[0], x0:x0 + th.shape[1]] = th
    cv2.rectangle(sb, (x0, 6), (x0 + th.shape[1], 6 + th.shape[0]), rd.REF_COL, 2)
    rd.put_text(sb, f"matched reference frame #{tmap[t]}", (10, 6 + th.shape[0] + 18), 0.45, rd.REF_COL, bg=False)
    y = 6 + th.shape[0] + 30
    rep = a["reps"][a["disp_rep"][t]]
    cur = (min(max(a["us"] + t - rep["s"], 0), rep["e"] - rep["s"] - 1), tmap[t] - a["rs"])
    ins = rd.dtw_inset(w, rep["path"], cur, a["re"] - a["rs"], rep["e"] - rep["s"], a["rs"], rep["s"])
    sb[y:y + w, 6:6 + w] = ins
    y += w + 22
    fps_u, fps_r = a["U"]["fps"], a["R"]["fps"]
    rd.put_text(sb, f"user  frame {a['us'] + t:4d}  t={(a['us'] + t) / fps_u:5.2f}s", (8, y), 0.45, rd.USR_COL, bg=False); y += 20
    rd.put_text(sb, f"ref   frame {tmap[t]:4d}  t={tmap[t] / fps_r:5.2f}s", (8, y), 0.45, rd.REF_COL, bg=False); y += 28
    if a["rep_id"][t] < 0:
        rd.put_text(sb, "resting between repetitions", (8, y), 0.5, (200, 200, 200), bg=False); y += 22
        return sb
    rd.put_text(sb, "differences:" if diffs else "all limbs match", (8, y), 0.5, rd.BAD_COL if diffs else rd.OK_COL, bg=False); y += 22
    for lab, d in diffs[:5]:
        rd.put_text(sb, f" {lab}: {d:.0f} deg", (8, y), 0.45, (255, 255, 255), bg=False); y += 20
    return sb


def render_videos(a, out_dir, out_h=720, ablation_h=520, log=print):
    os.makedirs(out_dir, exist_ok=True)
    fps = a["U"]["fps"]
    n = a["ue"] - a["us"]
    nreps = len(a["reps"])
    thumbs = _ref_thumbs(a, 480)
    main_path = os.path.join(out_dir, "aligned_overlay.mp4")
    abl_path = os.path.join(out_dir, "ablation_comparison.mp4")
    wm = wa = None
    log("4/4 rendering videos")
    titles = [("none", "1) NO ALIGNMENT"), ("time", "2) TIME ONLY (DTW)"), ("space", "3) SPACE ONLY"), ("both", "4) TIME + SPACE")]
    for t, frame in enumerate(_frames(a["usr_path"], a["us"], a["ue"])):
        if t >= n:
            break
        ttl = (f"ALIGNED  rep {a['disp_rep'][t] + 1}/{nreps}" if nreps > 1 else "ALIGNED: DTW + spatial")
        img, diffs = _panel(frame, a, t, "both", out_h, ttl, max_items=0)
        main = np.hstack([img, _sidebar(a, t, thumbs, out_h, 250, diffs)])
        if wm is None:
            wm = _open_writer(main_path, (main.shape[1], main.shape[0]), fps)
        wm.write(main)
        row = np.hstack([_panel(frame, a, t, m, ablation_h, ttl2, with_status=(m == "both"))[0] for m, ttl2 in titles])
        if wa is None:
            wa = _open_writer(abl_path, (row.shape[1], row.shape[0]), fps)
        wa.write(row)
    wm.release(); wa.release()
    _finalize(main_path); _finalize(abl_path)
    return main_path, abl_path


# --------------------------------------------------------------------------- reports
def save_reports(a, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    m = a["metrics"]
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(m, fh, indent=2)
    with open(os.path.join(out_dir, "frame_correspondence.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["user_frame", "user_time_s", "repetition", "ref_frame_dtw", "ref_time_s", "ref_frame_equal_index"])
        for t in range(a["ue"] - a["us"]):
            w.writerow([a["us"] + t, round((a["us"] + t) / a["U"]["fps"], 3), int(a["rep_id"][t]) + 1 if a["rep_id"][t] >= 0 else "",
                        int(a["map_dtw"][t]), round(a["map_dtw"][t] / a["R"]["fps"], 3), int(a["map_eq"][t])])
    with open(os.path.join(out_dir, "reps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(m["reps"][0].keys()))
        w.writeheader()
        w.writerows([{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in m["reps"]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    FR, FU = a["FR"] * 90, a["FU"] * 90
    tu = np.arange(a["us"], a["ue"])
    ax[0].plot(tu, FU[a["us"]:a["ue"], KNEE], label="user knee angle", c="tab:orange")
    ax[0].plot(tu, FR[a["map_eq"], KNEE], "--", label="reference, equal frame index", c="tab:gray")
    ax[0].set_title("Before: equal frame numbers"); ax[0].set_xlabel("user frame"); ax[0].set_ylabel("knee angle (deg)"); ax[0].legend()
    ax[1].plot(tu, FU[a["us"]:a["ue"], KNEE], label="user knee angle", c="tab:orange")
    ax[1].plot(tu, FR[a["map_dtw"], KNEE], "--", label="reference, DTW-matched", c="tab:blue")
    ax[1].set_title("After: DTW-matched frames"); ax[1].set_xlabel("user frame"); ax[1].legend()
    ax[2].plot(tu, a["map_dtw"], c="k", label="DTW playback map")
    ax[2].plot(tu, a["map_lin"], ":", c="tab:gray", label="linear time scaling (per rep)")
    ax[2].plot(tu, a["map_eq"], "-.", c="tab:red", label="equal frame index (per rep)")
    ax[2].set_title("Matched reference frame for every user frame"); ax[2].set_xlabel("user frame"); ax[2].set_ylabel("reference frame"); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "temporal_alignment.png"), dpi=90); plt.close()
    lim = m["per_limb_angle_error_deg_aligned"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(list(lim.keys()), list(lim.values()), color=["tab:red" if v > DIFF_DEG else "tab:green" for v in lim.values()])
    ax.axhline(DIFF_DEG, ls="--", c="gray"); ax.set_ylabel("mean direction difference (deg)")
    ax.set_title("After alignment: which limbs still differ (red > %d deg)" % DIFF_DEG)
    plt.xticks(rotation=30); plt.tight_layout(); plt.savefig(os.path.join(out_dir, "limb_differences.png"), dpi=90); plt.close()
    reps = m["reps"]
    if len(reps) > 1:
        x = [r["rep"] for r in reps]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
        ax[0].plot(x, [r["depth_knee_deg"] for r in reps], "o-", c="tab:orange", label="user")
        if np.isfinite(reps[0]["template_depth_knee_deg"]):
            ax[0].axhline(reps[0]["template_depth_knee_deg"], c="tab:blue", ls="--", label="reference template")
        dep = [v for v in [r["depth_knee_deg"] for r in reps] + [reps[0]["template_depth_knee_deg"]] if np.isfinite(v)]
        if dep:
            ax[0].set_ylim(min(dep) - 15, max(dep) + 15)
        ax[0].set_title("Depth (lowest knee angle, lower = deeper)"); ax[0].set_xlabel("repetition"); ax[0].legend()
        ax[1].plot(x, [r["duration_s"] for r in reps], "o-", c="tab:orange")
        ax[1].set_title("Duration of each repetition (s)"); ax[1].set_xlabel("repetition")
        ax[2].plot(x, [r["match_pct"] for r in reps], "o-", c="tab:green")
        ax[2].set_ylim(0, 100); ax[2].set_title("Limbs matching the reference (%)"); ax[2].set_xlabel("repetition")
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, "reps.png"), dpi=90); plt.close()


def key_frame_png(a, out_dir, ts=None):
    """Still image strip: 4 modes for a frame of maximal knee flexion (for the report)."""
    kk = fe.fill_nan(a["FU"][a["us"]:a["ue"], KNEE])
    t = int(np.argmin(kk)) if ts is None else ts
    frame = next(_frames(a["usr_path"], a["us"] + t, a["us"] + t + 1))
    titles = [("none", "1) NO ALIGNMENT"), ("time", "2) TIME ONLY (DTW)"), ("space", "3) SPACE ONLY"), ("both", "4) TIME + SPACE")]
    row = np.hstack([_panel(frame, a, t, m, 560, ttl, with_status=(m == "both"))[0] for m, ttl in titles])
    cv2.imwrite(os.path.join(out_dir, "ablation_keyframe.png"), row)
    return t


def difficult_frame_png(a, out_dir):
    """Frame with the most low-confidence landmarks (reference or user) -> shows how uncertainty is displayed."""
    n = a["ue"] - a["us"]
    lost = np.array([(~a["R"]["ok"][a["map_dtw"][t]]).sum() + (~a["usr_ok"][t]).sum() for t in range(n)])
    t = int(np.argmax(lost))
    frame = next(_frames(a["usr_path"], a["us"] + t, a["us"] + t + 1))
    img, _ = _panel(frame, a, t, "both", 720, f"difficult frame ({lost[t]} landmarks uncertain)")
    cv2.imwrite(os.path.join(out_dir, "difficult_frame.png"), img)
    return t, int(lost[t])


_ANALYZE_KEYS = ("mirror", "ref_range", "usr_range", "anchor", "rotation", "proportions", "ref_rep", "split", "drop_deg", "pose", "cache_dir", "band", "arm_weight")


def run(ref_path, usr_path, out_dir="outputs/demo", **kw):
    a = analyze(ref_path, usr_path, **{k: v for k, v in kw.items() if k in _ANALYZE_KEYS})
    save_reports(a, out_dir)
    render_videos(a, out_dir)
    key_frame_png(a, out_dir)
    difficult_frame_png(a, out_dir)
    return a
