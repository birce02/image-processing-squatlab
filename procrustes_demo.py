"""Why ONE consistent transform and not a per-frame Procrustes fit?
    python procrustes_demo.py  ->  outputs/tests/procrustes_demo.json/.png
Experiment: the 'user' is the reference skeleton moved (shift), scaled (0.8x), with ONE deliberate mistake: the whole
upper body (head, shoulders, arms) leans 25 deg further forward about the hips in every frame. A good aligner must
(1) keep that error visible and (2) not invent errors in the legs.
  ours       : one scale for the whole video (standing height) + translation anchored at the ankles
  procrustes : the classic per-frame fit (translation + scale + orthogonal rotation via scipy.linalg.orthogonal_procrustes)
               which minimises the distance of all joints in every frame."""
import json
import os

import numpy as np
from scipy.linalg import orthogonal_procrustes

from squat_align import features as fe
from squat_align import pose as ps
from squat_align import render as rd
from squat_align import spatial as sp

REF = "data/videos/ceacf42d27dc.mp4"
OUT = "outputs/tests"
IDX = ps.IDX


def rot2(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s], [s, c]])


def procrustes_frame(P, Q):
    """Fit P (reference joints) onto Q (user joints): scale, rotation (det +1), translation."""
    ok = ~(np.isnan(P).any(1) | np.isnan(Q).any(1))
    mp, mq = P[ok].mean(0), Q[ok].mean(0)
    A, B = P[ok] - mp, Q[ok] - mq
    R, _ = orthogonal_procrustes(A, B)
    if np.linalg.det(R) < 0:
        U, _, Vt = np.linalg.svd(A.T @ B)
        U[:, -1] *= -1
        R = U @ Vt
    s = np.trace((A @ R).T @ B) / np.sum(A ** 2)
    return (P - mp) @ R * s + mq


def main():
    R = ps.extract(REF, "cache", log=lambda *_: None)
    FR = fe.feature_matrix(R["w3d"], R["vis"])
    rs, re = fe.segment_reps(FR, R["fps"])[0]
    P = R["xy"][rs:re].copy()
    knee = FR[rs:re, fe.FEATURE_NAMES.index("knee")] * 90
    usr = P.copy()
    upper = [IDX[n] for n in ("nose", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr")]
    pel = (P[:, IDX["l_hip"]] + P[:, IDX["r_hip"]]) / 2
    for j in upper:                                                        # the deliberate error: forward lean +25 deg
        usr[:, j] = pel + (P[:, j] - pel) @ rot2(25).T
    g0 = 0.8
    usr = usr * g0 + np.array([200.0, 60.0])
    H = sp.standing_height(usr, knee)
    g = H / sp.standing_height(P, knee)
    ours = sp.transform_reference(P, usr, g, "ankle")
    proc = np.array([procrustes_frame(P[t], usr[t]) for t in range(len(P))])

    names = [n for n, _, _ in ps.SEGMENTS if n not in rd.SKIP_COMPARE]
    allok = np.ones(13, bool)
    def seg_stats(X):
        return np.array([[rd.compare_segments(X[t], usr[t], allok, allok, 15.0)[n][1] for n in names] for t in range(len(X))])
    Do, Dp = seg_stats(ours), seg_stats(proc)
    legs = [i for i, n in enumerate(names) if "thigh" in n or "shank" in n]
    trunk = [i for i, n in enumerate(names) if "trunk" in n]
    jd = lambda X: np.linalg.norm(X - usr, axis=2) / H * 100
    Jo, Jp = jd(ours), jd(proc)
    f = lambda D, c: float(np.nanmean(D[:, c]))
    res = dict(
        scale_true=g0, scale_ours=float(g), true_error_deg=25.0,
        segment_angle_diff_deg={n: dict(ours=f(Do, [i]), procrustes=f(Dp, [i])) for i, n in enumerate(names)},
        trunk_difference_deg=dict(ours=f(Do, trunk), procrustes=f(Dp, trunk)),
        leg_difference_deg_should_be_0=dict(ours=f(Do, legs), procrustes=f(Dp, legs)),
        leg_segments_falsely_flagged_pct=dict(ours=float(100 * np.nanmean(Do[:, legs] > 15)), procrustes=float(100 * np.nanmean(Dp[:, legs] > 15))),
        mean_joint_distance_pct_height=dict(ours=float(np.nanmean(Jo)), procrustes=float(np.nanmean(Jp))))
    # the real pair: how much of the difference does a per-frame fit remove?
    from squat_align.pipeline import analyze
    a = analyze(REF, "data/videos/6a098baef63d.mp4", usr_range=(0, 210), log=lambda *_: None)
    Ux, Ut = a["U"]["xy"][a["us"]:a["ue"]], a["map_dtw"]
    Rp = a["R"]["xy"][Ut]
    ours_r = sp.transform_reference(Rp, Ux, a["metrics"]["scale"], "ankle")
    proc_r = np.array([procrustes_frame(Rp[t], Ux[t]) for t in range(len(Rp))])
    Hu = sp.standing_height(Ux, a["FU"][a["us"]:a["ue"], 0] * 90)
    res["real_pair_joint_error_pct_height"] = dict(
        ours=float(np.nanmean(np.linalg.norm(ours_r - Ux, axis=2)) / Hu * 100),
        procrustes=float(np.nanmean(np.linalg.norm(proc_r - Ux, axis=2)) / Hu * 100))
    json.dump(res, open(os.path.join(OUT, "procrustes_demo.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = int(np.argmin(knee))                                                  # deepest frame
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=150, sharex=True, sharey=True)
    for ax, X, title in ((axs[0], ours, "ours: one scale, no per-frame rotation"), (axs[1], proc, "per-frame Procrustes fit")):
        for _, a_, b_ in ps.SEGMENTS:
            for Y, c, lw in ((X, "#257de0", 2.2), (usr, "#f47230", 2.2)):
                ax.plot([Y[t, IDX[a_], 0], Y[t, IDX[b_], 0]], [Y[t, IDX[a_], 1], Y[t, IDX[b_], 1]], color=c, lw=lw, solid_capstyle="round")
        ax.set_title(title, fontsize=8, color="#191919"); ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
    axs[0].text(0.0, -0.02, "blue = reference   orange = user (upper body leaning 25 deg more)", transform=axs[0].transAxes, fontsize=7, color="#666666", va="top")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "procrustes_demo.png"))


if __name__ == "__main__":
    main()
