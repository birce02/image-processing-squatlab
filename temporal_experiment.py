"""Why DTW, and why these features?  Temporal-alignment methods compared against ground truth.
    python temporal_experiment.py   ->  outputs/tests/temporal_methods.csv/.md/.png
Same inputs for every method (MediaPipe landmarks of the reference and of each test video, repetition windows from
segment_reps). Error = RMS joint-angle difference (5 angles, degrees) between the reference frame the method
picks and the TRUE reference frame known from how the test video was made."""
import csv
import json
import os

import numpy as np
from tslearn.metrics import dtw_path

from squat_align import features as fe
from squat_align import pose as ps
from squat_align import temporal as tp

REF = "data/videos/ceacf42d27dc.mp4"
TRUTH = json.load(open("data/test_cases/truth.json"))
OUT = "outputs/tests"
CASES = ["speed", "scale_shift", "combined", "occlusion", "tilt", "set10"]
quiet = lambda *_: None
KNEE = fe.FEATURE_NAMES.index("knee")


def raw_landmarks(xy):
    """Pelvis-centred, torso-scaled 2D landmark coordinates, flattened (no angles)."""
    pel = (xy[:, 7] + xy[:, 8]) / 2
    tor = np.linalg.norm((xy[:, 1] + xy[:, 2]) / 2 - pel, axis=1)
    s = np.nanmedian(tor)
    return ((xy - pel[:, None, :]) / s).reshape(len(xy), -1)


def dtw_map(A, B, w, band=0.35):
    """A: reference rep (N,F), B: user rep (M,F), w: feature weights -> one reference index per user frame."""
    sw = np.sqrt(np.asarray(w, float))
    radius = max(5, int(band * max(len(A), len(B))))
    path, _ = dtw_path(A * sw, B * sw, global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
    return tp.playback_map(np.array(path), len(B))


def keypoints(knee, thr=12.0):
    """onset / bottom / end of a repetition from the knee angle alone."""
    stand = np.nanpercentile(knee, 95)
    below = np.where(knee < stand - thr)[0]
    if len(below) < 3:
        return [0, int(np.nanargmin(knee)), len(knee) - 1]
    return [0, int(below[0]), int(np.nanargmin(knee)), int(below[-1]), len(knee) - 1]


def keypose_map(kr, ku):
    a, b = keypoints(kr), keypoints(ku)
    if len(a) != len(b):
        a, b = [a[0], a[len(a) // 2], a[-1]], [b[0], b[len(b) // 2], b[-1]]
    return np.rint(np.interp(np.arange(len(ku)), b, a)).astype(int)


def main():
    R = ps.extract(REF, "cache", log=quiet)
    FR = fe.feature_matrix(R["w3d"], R["vis"])
    common = FR * 90
    reps_r = fe.segment_reps(FR, R["fps"])
    rs, re = reps_r[fe.choose_template(reps_r, FR)]
    RAWR = raw_landmarks(R["xy"])
    W5 = np.array(fe.FEATURE_WEIGHTS)
    sel = lambda *names: [fe.FEATURE_NAMES.index(n) for n in names]
    methods = {
        "equal frame index": None, "linear (start/end)": None, "key poses (onset-bottom-end)": None,
        "DTW knee only": ("F", sel("knee"), None),
        "DTW knee+hip+trunk": ("F", sel("knee", "hip", "trunk"), None),
        "DTW 5 angles, unweighted": ("F", list(range(5)), np.ones(5)),
        "DTW 5 angles, weighted (ours)": ("F", list(range(5)), W5),
        "DTW raw landmark coordinates": ("RAW", None, None),
    }
    err = {m: {} for m in methods}
    for case in CASES:
        U = ps.extract(f"data/test_cases/{case}.mp4", "cache", log=quiet)
        FU = fe.feature_matrix(U["w3d"], U["vis"])
        RAWU = raw_landmarks(U["xy"])
        r_true = np.array(TRUTH[case]["ref_frame"])
        core = fe.detect_motion_segment(FR, R["fps"], pad_s=0.0)
        acc = {m: [] for m in methods}
        for s, e in fe.segment_reps(FU, U["fps"]):
            n_ref, n_usr = re - rs, e - s
            rt = r_true[np.clip(np.arange(s, e), 0, len(r_true) - 1)]
            ok = (rt >= core[0]) & (rt <= core[1])
            truth = common[np.rint(rt[ok]).astype(int)]
            for m, spec in methods.items():
                if m == "equal frame index":
                    mp = rs + tp.equal_index_map(n_ref, n_usr)
                elif m == "linear (start/end)":
                    mp = rs + tp.linear_map(n_ref, n_usr)
                elif m.startswith("key poses"):
                    mp = rs + keypose_map(common[rs:re, KNEE], FU[s:e, KNEE] * 90)
                else:
                    kind, cols, w = spec
                    if kind == "RAW":
                        A, B, ww = RAWR[rs:re], RAWU[s:e], np.ones(RAWR.shape[1])
                    else:
                        A, B = FR[rs:re][:, cols], FU[s:e][:, cols]
                        ww = W5[cols] if w is None else np.asarray(w)[cols] if len(w) == 5 else w
                    mp = rs + dtw_map(A, B, ww)
                acc[m].append((common[np.clip(mp[ok], 0, len(common) - 1)] - truth) ** 2)
        for m in methods:
            d = np.concatenate(acc[m])
            err[m][case] = float(np.sqrt(np.nanmean(d)))
    rows = [dict(method=m, **{c: err[m][c] for c in CASES}, mean=float(np.mean([err[m][c] for c in CASES]))) for m in methods]
    with open(os.path.join(OUT, "temporal_methods.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, "temporal_methods.md"), "w") as fh:
        fh.write("| Method | " + " | ".join(CASES) + " | mean |\n|---|" + "---|" * (len(CASES) + 1) + "\n")
        for r in rows:
            fh.write(f"| {r['method']} | " + " | ".join(f"{r[c]:.1f}" for c in CASES) + f" | **{r['mean']:.1f}** |\n")
    for r in rows:
        print(f"{r['method']:34s}", " ".join(f"{r[c]:6.1f}" for c in CASES), f"| mean {r['mean']:.1f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows_s = sorted(rows, key=lambda r: -r["mean"])
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=150)
    cols = ["#257de0" if "ours" in r["method"] else "#9c9c9c" for r in rows_s]
    ax.barh([r["method"] for r in rows_s], [r["mean"] for r in rows_s], color=cols, height=0.6)
    for i, r in enumerate(rows_s):
        ax.text(r["mean"] + 0.4, i, f"{r['mean']:.1f}", va="center", fontsize=8, color="#191919")
    ax.set_xlabel("mean joint-angle error vs ground truth (deg), 6 test videos", fontsize=8, color="#666666")
    ax.tick_params(labelsize=8, colors="#191919")
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    ax.set_title("Temporal alignment: lower is better", fontsize=9, loc="left", color="#191919")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "temporal_methods.png"))


if __name__ == "__main__":
    main()
