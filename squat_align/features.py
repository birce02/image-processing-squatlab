"""Joint-angle features (from 3D world landmarks -> much less sensitive to camera viewpoint than 2D angles)
and automatic detection of the movement segment (onset / end)."""
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from .pose import IDX

# feature name, DTW weight.  Legs + trunk define the squat phase; arms are weak cues (people hold them differently).
FEATURES = [("knee", 1.0), ("hip", 1.0), ("trunk", 1.0), ("shoulder", 0.4), ("elbow", 0.3)]
FEATURE_NAMES = [f for f, _ in FEATURES]
FEATURE_WEIGHTS = np.array([w for _, w in FEATURES])
MIN_KNEE_COVERAGE = 0.7
MIN_FEATURE_COVERAGE = 0.5


def _angle(a, b, c):
    """Angle at b (degrees) between segments b->a and b->c.  Works on (T,3) arrays."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def joint_angles(w3d, vis=None, tolerant=False):
    """Returns dict name -> (T,) angle in degrees. Left/right are averaged, weighted by visibility."""
    P = lambda n: w3d[:, IDX[n]]
    out = {}
    pairs = {
        "knee": [(("l_hip", "l_kn", "l_an")), (("r_hip", "r_kn", "r_an"))],
        "hip": [(("l_sh", "l_hip", "l_kn")), (("r_sh", "r_hip", "r_kn"))],
        "shoulder": [(("l_el", "l_sh", "l_hip")), (("r_el", "r_sh", "r_hip"))],
        "elbow": [(("l_sh", "l_el", "l_wr")), (("r_sh", "r_el", "r_wr"))],
    }
    for name, (L, R) in pairs.items():
        aL, aR = _angle(*(P(n) for n in L)), _angle(*(P(n) for n in R))
        if vis is None:
            wL = np.ones(len(aL)); wR = np.ones(len(aR))
        else:
            wL = np.minimum.reduce([vis[:, IDX[n]] for n in L]) + 1e-3
            wR = np.minimum.reduce([vis[:, IDX[n]] for n in R]) + 1e-3
        if not tolerant:
            out[name] = np.nanmean([aL, aR], axis=0) if vis is None else (aL * wL + aR * wR) / (wL + wR)
            continue
        # tolerant: a side whose landmarks are missing (e.g. the far leg in a side view) must not cancel the other side
        wL = np.where(np.isfinite(aL), wL, 0.0)
        wR = np.where(np.isfinite(aR), wR, 0.0)
        tot = wL + wR
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(tot > 0, (np.nan_to_num(aL) * wL + np.nan_to_num(aR) * wR) / np.where(tot > 0, tot, 1), np.nan)
    if tolerant:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mid_sh = np.nanmean([P("l_sh"), P("r_sh")], axis=0)
            mid_hip = np.nanmean([P("l_hip"), P("r_hip")], axis=0)
    else:
        mid_sh = (P("l_sh") + P("r_sh")) / 2
        mid_hip = (P("l_hip") + P("r_hip")) / 2
    trunk = mid_sh - mid_hip
    out["trunk"] = np.degrees(np.arccos(np.clip(np.abs(trunk[:, 1]) / (np.linalg.norm(trunk, axis=1) + 1e-9), 0, 1)))
    return out


def feature_matrix(w3d, vis=None, return_mask=False):
    """(T, F) matrix scaled to ~[0,2] (degrees / 90), interpolated over NaN frames.
    A joint angle uses both sides when both are visible (weighted by visibility) and the visible side alone when
    the other one is hidden (far leg in a side view). Requiring both sides would drop exactly the deep-squat
    frames, where the far leg is hidden, and fill them by interpolation from standing frames."""
    a = joint_angles(w3d, vis, tolerant=True)
    M = np.stack([a[n] for n in FEATURE_NAMES], axis=1) / 90.0
    measured = np.isfinite(M)
    idx = np.arange(len(M))
    for j in range(M.shape[1]):
        bad = ~measured[:, j]
        if bad.any() and (~bad).any():
            M[bad, j] = np.interp(idx[bad], idx[~bad], M[~bad, j])
    return (M, measured) if return_mask else M


def usable_features(measured_ref, measured_usr, min_frac=MIN_FEATURE_COVERAGE):
    frac = np.minimum(np.mean(measured_ref, axis=0), np.mean(measured_usr, axis=0))
    return np.nonzero(frac >= min_frac)[0]


def detect_motion_segment(feat, fps, drop_deg=12.0, pad_s=0.35, min_len_s=0.8):
    """Automatic movement onset/end: frames where the knee angle is more than `drop_deg`
    degrees below its standing level (95th percentile).  The longest such run (merged over
    short pauses) is the squat; `pad_s` seconds are added at both ends so the stand-up is included.
    Returns (start, end) frame indices (end exclusive)."""
    knee = feat[:, FEATURE_NAMES.index("knee")] * 90.0
    stand = np.nanpercentile(knee, 95)
    active = knee < stand - drop_deg
    # merge short interruptions (< 0.4 s)
    gap = int(0.4 * fps)
    idx = np.nonzero(active)[0]
    if len(idx) == 0:
        return 0, len(knee)
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > gap:
            runs.append((s, p)); s = i
        p = i
    runs.append((s, p))
    # take the span from the first to the last run that is long enough (repetitions stay together)
    runs = [r for r in runs if (r[1] - r[0]) / fps >= min_len_s] or runs
    s, e = runs[0][0], runs[-1][1]
    pad = int(pad_s * fps)
    return max(0, s - pad), min(len(knee), e + pad + 1)


class PoseQualityError(ValueError):
    """The landmarks of a video are too incomplete to analyse; the message tells the user what to change."""


def check_quality(feat, name, min_valid=0.4, window=None, ok=None):
    """Raise PoseQualityError when the knee angle (needed to find the squats) exists in too few frames."""
    a, b = window if window else (0, len(feat))
    knee = feat[a:b, FEATURE_NAMES.index("knee")]
    pct = 100.0 * np.isfinite(knee).mean() if len(knee) else 0.0
    if pct < 100 * min_valid:
        detail = ""
        if ok is not None:
            sl = ok[a:b]
            names = {"hips": (7, 8), "knees": (9, 10), "ankles": (11, 12), "shoulders": (1, 2), "wrists": (5, 6)}
            detail = " Found: " + ", ".join(f"{k} {100 * sl[:, list(v)].any(axis=1).mean():.0f}%" for k, v in names.items()) + "."
        raise PoseQualityError(
            f"The {name} video cannot be analysed: hips, knees and ankles were found in only {pct:.0f}% of the frames.{detail} "
            "The whole body (head to feet) must be visible and not cropped. Choose another video, or use the From/To "
            "fields to select a part where the whole body is in the picture.")
    return pct


def fill_nan(x):
    """Linear interpolation over NaN rows of a (T,) or (T,F) array (edges repeat the nearest value)."""
    x = np.array(x, float)
    cols = x.reshape(len(x), -1)
    t = np.arange(len(x))
    for j in range(cols.shape[1]):
        ok = np.isfinite(cols[:, j])
        if ok.all():
            continue
        cols[:, j] = np.interp(t, t[ok], cols[ok, j]) if ok.any() else 0.0
    return cols.reshape(x.shape)


# --------------------------------------------------------------------------- repetitions (sets of several squats)
def segment_reps(feat, fps, drop_deg=12.0, pad_s=0.35, min_len_s=0.8, min_prom_frac=0.5, split=True):
    """Split a clip into repetitions -> list of (start, end) frame ranges (end exclusive).

    1. active = knee angle more than `drop_deg` below the standing level (95th percentile); interruptions
       shorter than 0.4 s are bridged, runs shorter than `min_len_s` are discarded.
    2. inside a run the knee-angle valleys are the repetition bottoms (find_peaks on -knee, prominence at least
       `min_prom_frac` of the squat depth, so a small bounce at the bottom does NOT count as a new repetition).
       Two valleys are separated at the highest point between them (continuous reps without standing up fully).
    3. each repetition gets `pad_s` seconds of standing before/after (never overlapping its neighbour).
    split=False returns one segment from the first to the last movement (old single-repetition behaviour)."""
    knee = feat[:, FEATURE_NAMES.index("knee")] * 90.0
    n = len(knee)
    if np.isnan(knee).any():
        if np.isfinite(knee).sum() < max(8, 0.4 * n):
            raise PoseQualityError("The knee angle could not be measured in most frames: the whole body must be visible.")
        knee = fill_nan(knee)
    w = max(5, int(0.25 * fps) | 1)
    ks = savgol_filter(knee, w if w < n else (n - 1) | 1, 2) if n > 7 else knee
    stand = np.nanpercentile(ks, 95)
    idx = np.nonzero(ks < stand - drop_deg)[0]
    if len(idx) == 0:
        return [(0, n)]
    gap = int(0.4 * fps)
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > gap:
            runs.append((s, p)); s = i
        p = i
    runs.append((s, p))
    long_runs = [r for r in runs if (r[1] - r[0]) / fps >= min_len_s]
    runs = long_runs or [max(runs, key=lambda r: r[1] - r[0])]
    if not split:
        runs = [(runs[0][0], runs[-1][1])]
    reps = []                               # [start, end_exclusive, start_is_run_edge, end_is_run_edge]
    for (a, b) in runs:
        seg = ks[a:b + 1]
        depth = stand - seg.min()
        peaks = []
        if split and len(seg) > 4:
            peaks, _ = find_peaks(-seg, prominence=min_prom_frac * depth, distance=max(1, int(0.6 * fps)))
        if len(peaks) <= 1:
            reps.append([a, b + 1, True, True])
            continue
        cuts = [a] + [a + pa + int(np.argmax(seg[pa:pb + 1])) for pa, pb in zip(peaks[:-1], peaks[1:])] + [b + 1]
        for k, (c0, c1) in enumerate(zip(cuts[:-1], cuts[1:])):
            reps.append([c0, c1, k == 0, k == len(cuts) - 2])
    pad = int(pad_s * fps)
    out = []
    for k, (a, b, ea, eb) in enumerate(reps):
        lo = out[-1][1] if out else 0
        hi = reps[k + 1][0] if k + 1 < len(reps) else n
        a2 = max(lo, a - pad) if ea else a
        b2 = min(hi, b + pad) if eb else b
        out.append((int(a2), int(b2)))
    return out


def choose_template(reps, feat):
    """Index of the most typical repetition (medoid of depth and duration) = reference template."""
    if len(reps) == 1:
        return 0
    knee = fill_nan(feat[:, FEATURE_NAMES.index("knee")]) * 90.0
    v = np.array([[knee[a:b].min(), 30.0 * np.log(max(1, b - a))] for a, b in reps])
    d = np.linalg.norm(v[:, None] - v[None], axis=2).sum(1)
    return int(np.argmin(d))
