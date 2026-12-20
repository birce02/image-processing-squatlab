"""Temporal alignment with Dynamic Time Warping (tslearn.metrics.dtw_path).

Both sequences are joint-angle feature vectors (knee, hip, trunk lean, shoulder, elbow).
Weighted features: x -> sqrt(w) * x, so the Euclidean DTW cost is the weighted squared distance.
The warping path is many-to-many; for playback we need exactly one reference frame per USER frame
(the user's timeline is shown), obtained by taking the median of the reference indices matched
to that user frame and enforcing monotonicity.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from tslearn.metrics import dtw_path

from .features import FEATURE_WEIGHTS


def dtw_align(F_ref, F_usr, band=0.35, weights=None):
    """F_ref (N,F), F_usr (M,F)  ->  path list[(i_ref, j_usr)], total cost.
    Sakoe-Chiba band (fraction of the longer sequence) prevents absurd warps but allows
    different speeds and pauses."""
    w = np.sqrt(FEATURE_WEIGHTS if weights is None else weights)
    radius = max(5, int(band * max(len(F_ref), len(F_usr))))
    path, cost = dtw_path(F_ref * w, F_usr * w, global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
    return np.array(path), float(cost)


def playback_map(path, n_usr, smooth=5):
    """For each user frame j -> matched reference frame index (float -> rounded int), monotone."""
    ref_of_usr = np.zeros(n_usr)
    for j in range(n_usr):
        ref_of_usr[j] = np.median(path[path[:, 1] == j, 0])
    ref_of_usr = np.maximum.accumulate(ref_of_usr)
    if smooth > 1:
        ref_of_usr = uniform_filter1d(ref_of_usr, smooth, mode="nearest")
        ref_of_usr = np.maximum.accumulate(ref_of_usr)
    return np.rint(ref_of_usr).astype(int)


def equal_index_map(n_ref, n_usr):
    """Baseline 1: same frame number (clipped at the end of the reference)."""
    return np.minimum(np.arange(n_usr), n_ref - 1)


def linear_map(n_ref, n_usr):
    """Baseline 2: only start/end aligned, constant speed ratio (cannot handle pauses)."""
    return np.rint(np.arange(n_usr) * (n_ref - 1) / max(1, n_usr - 1)).astype(int)
