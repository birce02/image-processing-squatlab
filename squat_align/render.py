"""Drawing: reference skeleton (blue) + user skeleton (orange) on the user frame.
Matched limbs get a green halo, visibly different limbs a red halo with the angle difference.
Limbs whose landmarks were low-confidence in either video are drawn grey/thin and are NOT judged."""
import cv2
import numpy as np

from .pose import IDX, SEGMENTS

REF_COL = (255, 140, 20)     # BGR  blue
USR_COL = (20, 150, 255)     # BGR  orange
OK_COL = (90, 210, 90)       # green  = matched
BAD_COL = (50, 50, 255)      # red    = different
UNC_COL = (150, 150, 150)    # grey   = uncertain
SKIP_COMPARE = {"sh", "hips"}
LABEL = {"l_trunk": "trunk", "r_trunk": "trunk", "l_uarm": "L upper arm", "l_farm": "L forearm", "r_uarm": "R upper arm",
         "r_farm": "R forearm", "l_thigh": "L thigh", "l_shank": "L shank", "r_thigh": "R thigh", "r_shank": "R shank"}


def seg_angle(p, a, b):
    d = p[IDX[b]] - p[IDX[a]]
    return np.degrees(np.arctan2(d[1], d[0]))


def angle_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def compare_segments(ref_pts, usr_pts, ref_ok, usr_ok, diff_deg):
    """-> dict seg -> (status, delta_deg) with status in {'match','diff','uncertain'}."""
    out = {}
    for name, a, b in SEGMENTS:
        if name in SKIP_COMPARE:
            continue
        ia, ib = IDX[a], IDX[b]
        pts = [ref_pts[ia], ref_pts[ib], usr_pts[ia], usr_pts[ib]]
        if any(np.isnan(p).any() for p in pts):
            out[name] = ("uncertain", np.nan)
            continue
        d = angle_diff(seg_angle(ref_pts, a, b), seg_angle(usr_pts, a, b))
        if not (ref_ok[ia] and ref_ok[ib] and usr_ok[ia] and usr_ok[ib]):
            out[name] = ("uncertain", d)
        else:
            out[name] = ("diff" if d > diff_deg else "match", d)
    return out


def _line(img, p, q, col, th):
    if np.isnan(p).any() or np.isnan(q).any():
        return
    cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), col, th, cv2.LINE_AA)


def draw_overlay(img, ref_pts, usr_pts, ref_ok, usr_ok, diff_deg=15.0, joint_dist_px=None, show_status=True):
    """Draw both skeletons on `img` (in place). Returns the segment comparison dict."""
    H = img.shape[0]
    th = max(2, H // 240)
    status = compare_segments(ref_pts, usr_pts, ref_ok, usr_ok, diff_deg)
    if show_status:
        halo = img.copy()
        for name, a, b in SEGMENTS:
            if name in SKIP_COMPARE or name not in status:
                continue
            st = status[name][0]
            col = {"match": OK_COL, "diff": BAD_COL, "uncertain": UNC_COL}[st]
            _line(halo, usr_pts[IDX[a]], usr_pts[IDX[b]], col, th * 5)
            _line(halo, ref_pts[IDX[a]], ref_pts[IDX[b]], col, th * 5)
        img[:] = cv2.addWeighted(halo, 0.45, img, 0.55, 0)
    for name, a, b in SEGMENTS:
        unc = status.get(name, ("", 0))[0] == "uncertain"
        _line(img, ref_pts[IDX[a]], ref_pts[IDX[b]], UNC_COL if unc else REF_COL, th)
        _line(img, usr_pts[IDX[a]], usr_pts[IDX[b]], UNC_COL if unc else USR_COL, th)
    for k in range(len(ref_pts)):
        for pts, col in ((ref_pts, REF_COL), (usr_pts, USR_COL)):
            if not np.isnan(pts[k]).any():
                cv2.circle(img, tuple(int(v) for v in pts[k]), th + 2, col, -1, cv2.LINE_AA)
                cv2.circle(img, tuple(int(v) for v in pts[k]), th + 2, (255, 255, 255), 1, cv2.LINE_AA)
    if joint_dist_px is not None and show_status:
        for k in range(len(ref_pts)):
            if k != 0 and not (np.isnan(ref_pts[k]).any() or np.isnan(usr_pts[k]).any()):   # k=0 nose: face landmark, view dependent
                if np.linalg.norm(ref_pts[k] - usr_pts[k]) > joint_dist_px:
                    cv2.circle(img, tuple(int(v) for v in usr_pts[k]), th * 5, BAD_COL, th, cv2.LINE_AA)
    return status


def put_text(img, text, org, scale=0.55, col=(255, 255, 255), th=1, bg=True):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    if bg:
        cv2.rectangle(img, (x - 3, y - h - 3), (x + w + 3, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)
    return w


def legend(img, title=None):
    s = max(0.45, img.shape[0] / 1500)
    y = int(24 * s * 1.5)
    if title:
        put_text(img, title, (8, y), s * 1.05, (255, 255, 255), 1)
        y += int(26 * s * 1.5)
    for txt, col in (("REFERENCE (blue)", REF_COL), ("USER (orange)", USR_COL)):
        cv2.rectangle(img, (8, y - int(12 * s * 1.3)), (8 + int(14 * s * 1.3), y), col, -1)
        put_text(img, txt, (12 + int(16 * s * 1.3), y), s, col, 1)
        y += int(24 * s * 1.5)
    for txt, col in (("limb matches", OK_COL), ("limb differs", BAD_COL), ("uncertain", UNC_COL)):
        cv2.rectangle(img, (8, y - int(10 * s * 1.3)), (8 + int(14 * s * 1.3), y), col, -1)
        put_text(img, txt, (12 + int(16 * s * 1.3), y), s * 0.9, (255, 255, 255), 1)
        y += int(22 * s * 1.5)


def dtw_inset(size, path, cur, n_ref, n_usr, ref_start, usr_start):
    """Small image of the warping path with the current (user frame, ref frame) point."""
    img = np.full((size, size, 3), 25, np.uint8)
    sx = (size - 20) / max(1, n_usr - 1)
    sy = (size - 20) / max(1, n_ref - 1)
    pts = np.array([[10 + j * sx, size - 10 - i * sy] for i, j in path], np.int32)
    cv2.polylines(img, [pts], False, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(img, (10, size - 10), (size - 10, 10), (80, 80, 80), 1, cv2.LINE_AA)   # equal-index diagonal
    j, i = cur
    cv2.circle(img, (int(10 + j * sx), int(size - 10 - i * sy)), 5, BAD_COL, -1, cv2.LINE_AA)
    put_text(img, "DTW path", (4, 14), 0.4, bg=False)
    put_text(img, "user time ->", (size - 78, size - 14), 0.35, bg=False)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), (120, 120, 120), 1)
    return img
