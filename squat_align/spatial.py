"""Spatial (geometric) alignment: bring reference landmarks into the USER image coordinate system.

One consistent whole-body similarity transform for every joint:
    P_ref'(t) = A_usr(t) + s * R * ( P_ref(map(t)) - A_ref(map(t)) )
  * A      anchor point of the body, recomputed every frame  -> handles a person standing at a different
           position / walking inside the image.  Default anchor = mid-ankle (feet are planted in a squat).
           'pelvis' (mid-hip) is available; it hides depth differences because the pelvis is forced to coincide.
  * s      ONE scale for the whole sequence = user standing height / reference standing height,
           where standing height = vertical distance mid-shoulder -> mid-ankle in upright frames
           (vertical extents are hardly affected by a yaw difference of the cameras).
  * R      rotation.  Default: none (an upright camera is assumed; trunk lean is a real difference we want to see).
           'global': ONE rotation for the whole sequence from orthogonal Procrustes (scipy) on all matched,
           centred and scaled frames, reflection forbidden (det = +1) and limited to +-15 deg.
Nothing is fitted per limb, so real differences between the two movements stay visible.

Body proportions (optional, proportions='adapt'; run.py and the web page default to 'none' = one scale only): people have different trunk / thigh / shank lengths.
The reference skeleton is rebuilt with the USER's trunk, thigh and shank lengths (measured ONCE per video
in the standing frames, where these bones are vertical, so the camera yaw does not matter) while keeping every
bone DIRECTION of the reference. Bone lengths are constants of a person, not fitted per frame, so a real
difference in joint angles is never hidden; only differences caused by body build disappear.
"""
import numpy as np
from scipy.linalg import orthogonal_procrustes

from .pose import IDX


def mid(xy, a, b):
    return (xy[:, IDX[a]] + xy[:, IDX[b]]) / 2


def anchor(xy, mode="ankle"):
    """Anchor trajectory (T,2). Where the anchor landmarks are lost (long gaps are left NaN by the cleaning
    step) the trajectory is bridged linearly and held constant at the ends: the feet/pelvis do not jump
    during a short occlusion, so the overlay stays visible instead of disappearing."""
    a = mid(xy, "l_an", "r_an") if mode == "ankle" else mid(xy, "l_hip", "r_hip")
    return bridge(a)


def bridge(a):
    """Linear interpolation over NaN rows, constant at the ends."""
    good = ~np.isnan(a).any(axis=1)
    if good.any() and not good.all():
        idx = np.arange(len(a))
        a = np.stack([np.interp(idx, idx[good], a[good, d]) for d in range(2)], axis=1)
    return a


def standing_height(xy, knee_deg):
    """Median vertical mid-shoulder -> mid-ankle distance over the most upright frames."""
    h = np.abs(mid(xy, "l_an", "r_an")[:, 1] - mid(xy, "l_sh", "r_sh")[:, 1])
    good = ~np.isnan(h)
    level = np.nanpercentile(knee_deg[good], 95)          # standing level of the knee angle
    sel = good & (knee_deg >= level - 6.0)               # frames within 6 deg of it (independent of clip length)
    return float(np.median(h[sel]))


def estimate_rotation(ref_pts, usr_pts, anchor_ref, anchor_usr, s, limit_deg=15.0):
    """Single rotation (degrees) for the whole sequence: orthogonal Procrustes without reflection."""
    A = (ref_pts - anchor_ref[:, None, :]) * s
    B = usr_pts - anchor_usr[:, None, :]
    good = ~(np.isnan(A).any(axis=(1, 2)) | np.isnan(B).any(axis=(1, 2)))
    A, B = A[good].reshape(-1, 2), B[good].reshape(-1, 2)
    R, _ = orthogonal_procrustes(A, B)
    if np.linalg.det(R) < 0:           # forbid reflection
        U, _, Vt = np.linalg.svd(A.T @ B)
        D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
    ang = np.degrees(np.arctan2(R[0, 1], R[0, 0]))
    return float(np.clip(ang, -limit_deg, limit_deg))


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def transform_reference(ref_pts, usr_pts, scale, anchor_mode="ankle", rotation_deg=0.0):
    """ref_pts, usr_pts: (T,K,2) already frame-matched (ref_pts[t] belongs to usr_pts[t]).
    Returns the reference landmarks expressed in the user image."""
    a_ref = anchor(ref_pts, anchor_mode)
    a_usr = anchor(usr_pts, anchor_mode)
    Rm = rot(rotation_deg)
    rel = (ref_pts - a_ref[:, None, :]) * scale
    # row-vector convention: p' = p @ R.T  (R rotates counter-clockwise in image axes)
    return rel @ Rm.T + a_usr[:, None, :]


def naive_normalised(ref_pts, ref_size, usr_size):
    """'No spatial alignment' baseline: just rescale normalised image coordinates to the user image."""
    return ref_pts * np.array([usr_size[0] / ref_size[0], usr_size[1] / ref_size[1]])


# --------------------------------------------------------------------------- body proportions
def _bone_lengths(xy, knee_deg):
    """Median 2D length (pixels) of trunk, thigh, shank in the most upright frames."""
    level = np.nanpercentile(knee_deg, 95)
    sel = knee_deg >= level - 6.0
    d = lambda a, b: np.linalg.norm(a - b, axis=1)
    P = lambda n: xy[:, IDX[n]]
    L = {"trunk": d(mid(xy, "l_sh", "r_sh"), mid(xy, "l_hip", "r_hip")),
         "thigh": (d(P("l_hip"), P("l_kn")) + d(P("r_hip"), P("r_kn"))) / 2,
         "shank": (d(P("l_kn"), P("l_an")) + d(P("r_kn"), P("r_an"))) / 2}
    return {k: float(np.nanmedian(v[sel])) for k, v in L.items()}


def bone_scales(ref_xy, ref_knee, usr_xy, usr_knee, g, limit=(0.75, 1.33)):
    """Scale factor per bone group. 'global' = height ratio g; trunk/thigh/shank = user/reference length,
    kept within `limit` x g so that a failed measurement cannot distort the skeleton."""
    lr, lu = _bone_lengths(ref_xy, ref_knee), _bone_lengths(usr_xy, usr_knee)
    sc = {"global": g}
    for k in ("trunk", "thigh", "shank"):
        v = lu[k] / lr[k] if (np.isfinite(lu[k]) and np.isfinite(lr[k]) and lr[k] > 0) else g
        sc[k] = float(np.clip(v, limit[0] * g, limit[1] * g))
    return sc


def retarget(ref_pts, usr_pts, scales, anchor_mode="ankle", rotation_deg=0.0):
    """Reference skeleton rebuilt with the user's bone lengths (forward kinematics from the pelvis), bone
    directions unchanged, then rotated (optional, about the pelvis) and translated so that the anchor point
    coincides with the user's anchor in every frame."""
    g = scales["global"]
    P = lambda n: ref_pts[:, IDX[n]]
    M = (P("l_hip") + P("r_hip")) / 2
    S = (P("l_sh") + P("r_sh")) / 2
    out = np.full_like(ref_pts, np.nan)
    put = lambda n, v: out.__setitem__((slice(None), IDX[n]), v)
    put("l_hip", (P("l_hip") - M) * g); put("r_hip", (P("r_hip") - M) * g)
    St = (S - M) * scales["trunk"]
    put("l_sh", St + (P("l_sh") - S) * g); put("r_sh", St + (P("r_sh") - S) * g)
    put("nose", St + (P("nose") - S) * g)
    for side in ("l", "r"):
        hip, sh = out[:, IDX[side + "_hip"]], out[:, IDX[side + "_sh"]]
        kn = hip + (P(side + "_kn") - P(side + "_hip")) * scales["thigh"]
        put(side + "_kn", kn)
        put(side + "_an", kn + (P(side + "_an") - P(side + "_kn")) * scales["shank"])
        el = sh + (P(side + "_el") - P(side + "_sh")) * g
        put(side + "_el", el)
        put(side + "_wr", el + (P(side + "_wr") - P(side + "_el")) * g)
    out = out @ rot(rotation_deg).T
    a_usr = anchor(usr_pts, anchor_mode)
    a_out = (out[:, IDX["l_an"]] + out[:, IDX["r_an"]]) / 2 if anchor_mode == "ankle" else (out[:, IDX["l_hip"]] + out[:, IDX["r_hip"]]) / 2
    return out + (a_usr - bridge(a_out))[:, None, :]


# --------------------------------------------------------------------------- facing direction / mirroring
LR_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11]      # nose stays, left <-> right for every pair


def facing(xy, knee_deg):
    """+1 if the person faces to the right of the image, -1 to the left, 0 if it cannot be told.
    In the deep part of a squat the knees are in front of the hips; otherwise the nose is compared with the hips."""
    hip = np.nanmean(xy[:, [7, 8]], axis=1)
    kn = np.nanmean(xy[:, [9, 10]], axis=1)
    sh = np.nanmean(xy[:, [1, 2]], axis=1)
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    if not np.isfinite(torso) or torso <= 0:
        return 0
    stand = np.nanpercentile(knee_deg, 95)
    deep = np.nonzero(knee_deg < stand - 12)[0]
    for rows, a, b in ((deep, kn[:, 0], hip[:, 0]), (np.arange(len(xy)), xy[:, 0, 0], hip[:, 0])):
        if len(rows) == 0:
            continue
        d = np.nanmedian((a - b)[rows]) / torso
        if np.isfinite(d) and abs(d) > 0.08:
            return 1 if d > 0 else -1
    return 0


def tilt_suspicion(signed_medians, min_abs=4.0, max_spread=5.0):
    v = np.array(list(signed_medians.values()), float)
    if len(v) == 0 or not np.isfinite(v).all():
        return False, float("nan")
    same_sign = bool((v > 0).all() or (v < 0).all())
    suspected = same_sign and float(np.abs(v).min()) >= min_abs and float(v.max() - v.min()) <= max_spread
    return bool(suspected), float(np.mean(v))


def view_yaw(w3d):
    """Camera view of the body from the 3D shoulder and hip lines: ~0 = seen from the front/back, ~90 = seen from the side
    (median over the frames where the landmarks are known; nan if they never are)."""
    vals = []
    for i, j in ((1, 2), (7, 8)):
        v = np.asarray(w3d)[:, i] - np.asarray(w3d)[:, j]
        ok = np.isfinite(v).all(axis=1)
        if ok.any():
            vals.append(np.median(np.degrees(np.arctan2(np.abs(v[ok, 2]), np.abs(v[ok, 0])))))
    return float(np.mean(vals)) if vals else float("nan")


def view_label(yaw):
    if not np.isfinite(yaw):
        return "unknown"
    return "front" if yaw < 25 else ("three-quarter" if yaw < 65 else "side")


def mirror_landmarks(P, width):
    """Mirror a pose dict horizontally and swap left/right, so that the near limb still meets the near limb."""
    Q = dict(P)
    for k in ("xy", "xy_raw"):
        if k in P:
            m = np.array(P[k], float)
            m[..., 0] = (width - 1) - m[..., 0]
            Q[k] = m[:, LR_SWAP]
    for k in ("w3d", "vis", "ok"):
        if k in P:
            Q[k] = np.array(P[k])[:, LR_SWAP]
    return Q
