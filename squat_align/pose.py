"""Pose estimation with three interchangeable back-ends + landmark cleaning.

  mediapipe : MediaPipe Pose (BlazePose GHUM, model_complexity=1), 2D + 3D world landmarks, one person
  yolo      : Ultralytics YOLOv8n-pose (COCO-17 keypoints), 2D only, several people -> the main person is tracked
  fusion    : both. Per landmark: if the two agree they are averaged (confidence weighted); if they disagree the
              more confident one wins; a landmark missed by one is taken from the other. Joint angles still come
              from MediaPipe's 3D world landmarks (YOLO has no 3D).

Selected landmarks (13): nose, shoulders, elbows, wrists, hips, knees, ankles.
Outputs per video:
  xy   (T, 13, 2)  pixel coordinates (image space)
  w3d  (T, 13, 3)  MediaPipe world landmarks (metres, hip-centred) -> used for view-robust joint angles
  vis  (T, 13)     MediaPipe visibility
  ok   (T, 13)     True where the landmark is reliable (visible, inside frame) BEFORE interpolation
"""
import hashlib
import os
import time

import cv2
import numpy as np
from scipy.signal import savgol_filter

# MediaPipe index -> our short name
MP_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
NAMES = ["nose", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr",
         "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an"]
IDX = {n: i for i, n in enumerate(NAMES)}

# skeleton segments (name, from, to) used for drawing and for per-segment comparison
SEGMENTS = [
    ("sh", "l_sh", "r_sh"), ("hips", "l_hip", "r_hip"),
    ("l_trunk", "l_sh", "l_hip"), ("r_trunk", "r_sh", "r_hip"),
    ("l_uarm", "l_sh", "l_el"), ("l_farm", "l_el", "l_wr"),
    ("r_uarm", "r_sh", "r_el"), ("r_farm", "r_el", "r_wr"),
    ("l_thigh", "l_hip", "l_kn"), ("l_shank", "l_kn", "l_an"),
    ("r_thigh", "r_hip", "r_kn"), ("r_shank", "r_kn", "r_an"),
]

VIS_THRESHOLD = 0.5      # below -> landmark treated as missing
MAX_GAP_SECONDS = 0.5    # longer gaps are NOT interpolated (stay NaN, excluded from comparison)
SMOOTH_WINDOW = 9        # Savitzky-Golay window (frames), polyorder 2


def video_info(path):
    cap = cv2.VideoCapture(path)
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
                n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def _interp_gaps(track, valid, max_gap):
    """Linear interpolation of short gaps; gaps longer than max_gap stay NaN.
    track: (T, D) ; valid: (T,) bool"""
    T = len(track)
    out = track.copy()
    out[~valid] = np.nan
    idx = np.arange(T)
    vi = idx[valid]
    if len(vi) < 2:
        return out
    for d in range(track.shape[1]):
        out[:, d] = np.interp(idx, vi, track[valid, d])
    # re-blank gaps that are too long (and everything before first / after last valid frame)
    run_start = None
    for t in range(T + 1):
        miss = t < T and not valid[t]
        if miss and run_start is None:
            run_start = t
        if not miss and run_start is not None:
            gap = t - run_start
            if gap > max_gap or run_start == 0 or t == T:
                out[run_start:t] = np.nan
            run_start = None
    return out


def _smooth(track, window=SMOOTH_WINDOW):
    """Savitzky-Golay smoothing on each continuous (non-NaN) segment."""
    out = track.copy()
    good = ~np.isnan(track).any(axis=1)
    T = len(track)
    t = 0
    while t < T:
        if not good[t]:
            t += 1
            continue
        s = t
        while t < T and good[t]:
            t += 1
        seg = slice(s, t)
        n = t - s
        w = window if n >= window else (n if n % 2 == 1 else n - 1)
        if w >= 5:
            out[seg] = savgol_filter(track[seg], w, 2, axis=0, mode="interp")
    return out


def clean(xy, w3d, vis, size, fps, vis3d=None, thr=VIS_THRESHOLD, margin=0.0):
    """Low-confidence handling: mask -> interpolate short gaps -> smooth. Returns cleaned arrays + ok mask.
    vis3d: confidence of the 3D landmarks if it differs from the 2D one (fusion)."""
    W, H = size
    T, K, _ = xy.shape
    ok = vis >= thr
    mx, my = margin * W, margin * H          # landmarks a little outside the picture (feet at the edge) can still be right
    inside = (xy[..., 0] >= -mx) & (xy[..., 0] <= W - 1 + mx) & (xy[..., 1] >= -my) & (xy[..., 1] <= H - 1 + my)
    ok &= inside
    ok3 = ok if vis3d is None else (vis3d >= thr)   # same mask as 2D unless the 3D track has its own confidence
    max_gap = max(2, int(MAX_GAP_SECONDS * fps))
    xy_c = np.zeros_like(xy)
    w_c = np.zeros_like(w3d)
    for k in range(K):
        xy_c[:, k] = _smooth(_interp_gaps(xy[:, k], ok[:, k], max_gap))
        w_c[:, k] = _smooth(_interp_gaps(w3d[:, k], ok3[:, k], max_gap))
    return xy_c, w_c, ok


# --------------------------------------------------------------------------- raw back-ends
YOLO_WEIGHTS = os.path.join("models", "yolov8n-pose.pt")
COCO_IDS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]   # same order as NAMES


def _raw_mediapipe(path, info, frames, model_complexity=1):
    import mediapipe as mp  # imported here so the other back-ends work without it

    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=model_complexity,
                                  smooth_landmarks=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(path)
    xy, w3d, vis = [], [], []
    W, H = info["w"], info["h"]
    i = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if frames is not None and not (frames[0] <= i < frames[1]):
            xy.append(np.full((13, 2), np.nan)); w3d.append(np.full((13, 3), np.nan)); vis.append(np.zeros(13))
            continue
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks is None:
            xy.append(np.full((13, 2), np.nan)); w3d.append(np.full((13, 3), np.nan)); vis.append(np.zeros(13))
            continue
        lm = res.pose_landmarks.landmark
        wl = res.pose_world_landmarks.landmark
        xy.append(np.array([[lm[j].x * W, lm[j].y * H] for j in MP_IDS]))
        w3d.append(np.array([[wl[j].x, wl[j].y, wl[j].z] for j in MP_IDS]))
        vis.append(np.array([lm[j].visibility for j in MP_IDS]))
    cap.release()
    pose.close()
    return np.array(xy), np.array(w3d), np.array(vis)


def _load_yolo():
    from ultralytics import YOLO
    if os.path.exists(YOLO_WEIGHTS):
        return YOLO(YOLO_WEIGHTS)
    os.makedirs(os.path.dirname(YOLO_WEIGHTS), exist_ok=True)
    model = YOLO("yolov8n-pose.pt")                      # downloads the 7 MB weights on first use
    if os.path.exists("yolov8n-pose.pt"):
        os.replace("yolov8n-pose.pt", YOLO_WEIGHTS)
    return model


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _raw_yolo(path, info, frames):
    """YOLOv8-pose. Several people may be detected: the person with the largest box is taken in the first
    frame, afterwards the detection that overlaps most with the previous one (simple tracking)."""
    model = _load_yolo()
    cap = cv2.VideoCapture(path)
    xy, vis = [], []
    prev = None
    i = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if frames is not None and not (frames[0] <= i < frames[1]):
            xy.append(np.full((13, 2), np.nan)); vis.append(np.zeros(13))
            continue
        r = model(frame, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            xy.append(np.full((13, 2), np.nan)); vis.append(np.zeros(13))
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        kp = r.keypoints.xy.cpu().numpy()
        kc = r.keypoints.conf.cpu().numpy()
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        if prev is None:
            j = int(np.argmax(area))
        else:
            score = np.array([_iou(prev, b) for b in boxes]) + 1e-6 * area
            j = int(np.argmax(score))
        prev = boxes[j]
        xy.append(kp[j][COCO_IDS].astype(float)); vis.append(kc[j][COCO_IDS].astype(float))
    cap.release()
    xy, vis = np.array(xy), np.array(vis)
    zero = (xy == 0).all(axis=2)            # YOLO writes (0,0) for keypoints it does not output
    vis[zero] = 0
    xy[zero] = np.nan
    w3d = np.concatenate([xy / info["h"], np.zeros(xy.shape[:2] + (1,))], axis=2)    # 2D only: z = 0
    return xy, w3d, vis


def _raw(path, info, backend, frames, cache_dir, log):
    """Raw landmarks of one back-end, cached (.npz) because inference is the slow part."""
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.md5((os.path.abspath(path) + str(os.path.getmtime(path)) + backend + str(frames)).encode()).hexdigest()[:10]
    cpath = os.path.join(cache_dir, os.path.splitext(os.path.basename(path))[0] + "_" + backend + "_" + key + ".npz")
    if os.path.exists(cpath):
        d = dict(np.load(cpath))
        log(f"  [cache] {os.path.basename(path)} ({backend})")
        return d["xy"], d["w3d"], d["vis"], float(d["seconds"])
    t0 = time.time()
    fn = _raw_yolo if backend == "yolo" else _raw_mediapipe
    xy, w3d, vis = fn(path, info, frames)
    sec = time.time() - t0
    np.savez_compressed(cpath, xy=xy, w3d=w3d, vis=vis, seconds=sec)
    log(f"  pose [{backend}]: {os.path.basename(path)}  {len(xy)} frames in {sec:.0f} s")
    return xy, w3d, vis, sec


def fuse(xa, va, xb, vb, tol_torso=0.25, thr=VIS_THRESHOLD):
    """Combine MediaPipe (a) and YOLO (b) 2D landmarks. Returns fused xy, vis and agreement statistics.
    tol = tol_torso x (shoulder-hip distance): within it the two estimates agree and are averaged with their
    confidences as weights; beyond it the more confident one is taken."""
    oa, ob = va >= thr, vb >= thr
    torso = np.nanmedian(np.linalg.norm((xa[:, 1] + xa[:, 2]) / 2 - (xa[:, 7] + xa[:, 8]) / 2, axis=1))
    if not np.isfinite(torso) or torso <= 0:
        torso = np.nanmedian(np.linalg.norm((xb[:, 1] + xb[:, 2]) / 2 - (xb[:, 7] + xb[:, 8]) / 2, axis=1))
    tol = tol_torso * torso
    d = np.linalg.norm(xa - xb, axis=2)
    both = oa & ob & np.isfinite(d)
    agree = both & (d <= tol)
    xa0, xb0 = np.nan_to_num(xa), np.nan_to_num(xb)
    w = (va / (va + vb + 1e-9))[..., None]
    out = np.full_like(xa, np.nan)
    vis = np.zeros_like(va)
    m = agree
    out[m] = (w * xa0 + (1 - w) * xb0)[m]; vis[m] = np.maximum(va, vb)[m]
    pick_a = both & ~agree & (va >= vb)
    pick_b = both & ~agree & (va < vb)
    out[pick_a] = xa[pick_a]; vis[pick_a] = va[pick_a]
    out[pick_b] = xb[pick_b]; vis[pick_b] = vb[pick_b]
    only_a, only_b = oa & ~ob, ob & ~oa
    out[only_a] = xa[only_a]; vis[only_a] = va[only_a]
    out[only_b] = xb[only_b]; vis[only_b] = vb[only_b]
    stats = dict(
        mediapipe_ok_pct=float(100 * oa.mean()), yolo_ok_pct=float(100 * ob.mean()),
        fused_ok_pct=float(100 * (vis >= thr).mean()),
        both_ok_pct=float(100 * both.mean()),
        median_distance_pct_torso=float(100 * np.nanmedian(d[both] / torso)) if both.any() else float("nan"),
        agree_pct_of_both=float(100 * agree.sum() / max(1, both.sum())),
        filled_by_yolo_pct=float(100 * only_b.mean()), filled_by_mediapipe_pct=float(100 * only_a.mean()))
    return out, vis, stats


LEGS = [(7, 9, 11), (8, 10, 12)]        # hip, knee, ankle of the left and the right leg
TARGET_LEG_COVERAGE = 0.6               # below this the confidence threshold is relaxed (0.5 -> 0.3 -> 0.15)


def leg_coverage(ok, window=None):
    """Share of frames in which at least one whole leg (hip, knee, ankle) is reliable."""
    a, b = window if window else (0, len(ok))
    sl = ok[a:b]
    if len(sl) == 0:
        return 0.0
    return float((sl[:, list(LEGS[0])].all(axis=1) | sl[:, list(LEGS[1])].all(axis=1)).mean())


def _pseudo_3d(xy, w3d, vis3d, vis, thr):
    """Fusion fallback: in frames where MediaPipe has no complete leg in 3D, use the fused 2D landmarks scaled to
    metres (z = 0) so that YOLO's landmarks still count for the joint angles."""
    usable = np.zeros(len(xy), bool)
    for l in LEGS:
        usable |= (vis3d[:, list(l)] >= thr).all(axis=1)
    both = usable & np.isfinite(xy).all(axis=(1, 2)) & np.isfinite(w3d).all(axis=(1, 2))
    if both.sum() < 5 or usable.all():
        return w3d, vis3d, 0
    t3 = np.linalg.norm((w3d[both, 1] + w3d[both, 2]) / 2 - (w3d[both, 7] + w3d[both, 8]) / 2, axis=1)
    t2 = np.linalg.norm((xy[both, 1] + xy[both, 2]) / 2 - (xy[both, 7] + xy[both, 8]) / 2, axis=1)
    scale = float(np.median(t3 / np.maximum(t2, 1e-6)))
    w, v = w3d.copy(), vis3d.copy()
    use2d = ~usable & (vis >= thr).any(axis=1)
    w[use2d] = np.concatenate([xy[use2d] * scale, np.zeros(xy[use2d].shape[:2] + (1,))], axis=2)
    v[use2d] = vis[use2d]
    return w, v, int(use2d.sum())


def extract(path, cache_dir="cache", backend="mediapipe", frames=None, log=print):
    """Landmarks of a video with the chosen back-end ('mediapipe', 'yolo' or 'fusion'). Returns dict with
    xy (T,13,2), w3d (T,13,3), vis, ok (cleaned) and info. frames=(a, b): only those frames are processed.
    The confidence threshold is 0.5; if fewer than 60% of the frames have one reliable leg (low resolution, dark
    clothes, side view) it is relaxed to 0.3 and then 0.15 so that the video can still be analysed."""
    info = video_info(path)
    size, fps = (info["w"], info["h"]), info["fps"]
    extra = {}
    if backend == "mediapipe":
        xy0, w0, vis0, sec = _raw(path, info, "mediapipe", frames, cache_dir, log)
    elif backend == "yolo":
        xy0, w0, vis0, sec = _raw(path, info, "yolo", frames, cache_dir, log)
    elif backend == "fusion":
        xa, w0, va, s1 = _raw(path, info, "mediapipe", frames, cache_dir, log)
        xb, _, vb, s2 = _raw(path, info, "yolo", frames, cache_dir, log)
        sec = s1 + s2
    else:
        raise ValueError("backend must be mediapipe, yolo or fusion")
    best = None
    for thr, margin in ((VIS_THRESHOLD, 0.0), (0.3, 0.04), (0.15, 0.08)):
        vis3d, n2d = None, 0
        if backend == "fusion":
            xy, vis, stats = fuse(xa, va, xb, vb, thr=thr)
            w3, vis3d, n2d = _pseudo_3d(xy, w0, np.where(np.isnan(w0).any(axis=2), 0.0, va), vis, thr)
            extra["fusion_stats"] = stats
        else:
            xy, w3, vis = xy0, w0, vis0
        vis = np.where(np.isnan(xy).any(axis=2), 0.0, vis)
        xy_c, w_c, ok = clean(np.nan_to_num(xy), np.nan_to_num(w3), vis, size, fps, thr=thr,
                              vis3d=None if vis3d is None else np.where(np.isnan(w3).any(axis=2), 0.0, vis3d), margin=margin)
        cov = leg_coverage(ok, frames)
        cand = dict(xy_raw=xy, xy=xy_c, w3d=w_c, vis=vis, ok=ok, backend=backend, seconds=sec, vis_threshold=thr, margin=margin, leg_coverage=cov)
        if n2d:
            cand["pseudo3d_frames"] = n2d
        if best is None or cov > best["leg_coverage"]:
            best = cand
        if cov >= TARGET_LEG_COVERAGE:
            break
    out = best
    out.update(extra)
    out.update(info)
    note = f", confidence threshold relaxed to {out['vis_threshold']}" if out["vis_threshold"] != VIS_THRESHOLD else ""
    log(f"  landmarks [{backend}] {os.path.basename(path)}: {len(out['xy'])} frames, landmark-ok {out['ok'].mean() * 100:.1f}%{note}")
    return out
