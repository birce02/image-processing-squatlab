"""Run all test cases and write outputs/tests/results.{csv,md}.
    python evaluate.py            # numbers + figures + videos
    python evaluate.py --no-video # numbers only (fast)
"""
import argparse
import csv
import json
import os

import numpy as np

from squat_align import features as fe
from squat_align import pose as ps
from squat_align import spatial as sp
from squat_align.pipeline import analyze, difficult_frame_png, key_frame_png, render_videos, save_reports

REF = "data/videos/ceacf42d27dc.mp4"
REAL_USER = "data/videos/6a098baef63d.mp4"
TRUTH = json.load(open("data/test_cases/truth.json")) if os.path.exists("data/test_cases/truth.json") else {}
OUT = "outputs/tests"


def frame_errors(a, truth, core):
    r_true = np.array(truth["ref_frame"])
    t = np.arange(a["ue"] - a["us"])
    rt = r_true[np.clip(a["us"] + t, 0, len(r_true) - 1)]
    sel = (rt >= core[0]) & (rt <= core[1])
    res, pose = {}, {}
    FR = a["FR"] * 90
    truth_pose = FR[np.rint(rt[sel]).astype(int)]
    for k in ("dtw", "lin", "eq"):
        m = a["map_" + k]
        res[k] = float(np.mean(np.abs(m[sel] - rt[sel])))                       # frame-index error
        pose[k] = float(np.sqrt(np.mean((FR[m[sel]] - truth_pose) ** 2)))       # pose error: matched vs true reference frame (deg)
    return res, pose, int(sel.sum())


def proportion_test(seed=0):
    """Body-proportion adaptation, controlled: the user skeleton is the reference skeleton rebuilt with
    different bone lengths (trunk x0.88, thigh x1.18, shank x1.10), shifted, 0.8x smaller, 1 px noise.
    Compares the plain similarity transform with the proportion-adapted one."""
    R = ps.extract(REF, "cache", log=lambda *_: None)
    FR = fe.feature_matrix(R["w3d"], R["vis"])
    rs, re = fe.segment_reps(FR, R["fps"])[0]
    P = R["xy"][rs:re]
    knee = FR[rs:re, fe.FEATURE_NAMES.index("knee")] * 90
    g0 = 0.8
    true = {"global": g0, "trunk": 0.88 * g0, "thigh": 1.18 * g0, "shank": 1.10 * g0}
    rng = np.random.default_rng(seed)
    target = np.repeat((np.tile([60.0, 30.0], (len(P), 1)) + sp.anchor(P))[:, None, :], P.shape[1], axis=1)   # where the user's feet are
    usr = sp.retarget(P, target, true, "ankle") + rng.normal(0, 1.0, P.shape)
    g = sp.standing_height(usr, knee) / sp.standing_height(P, knee)
    est = sp.bone_scales(P, knee, usr, knee, g)
    H = sp.standing_height(usr, knee)
    nme = lambda X: float(np.nanmean(np.linalg.norm(X - usr, axis=2)) / H * 100)
    plain = sp.transform_reference(P, usr, g, "ankle")
    adapted = sp.retarget(P, usr, est, "ankle")
    return dict(true_factors_vs_height={k: true[k] / g0 for k in ("trunk", "thigh", "shank")},
                estimated_factors_vs_height={k: est[k] / g for k in ("trunk", "thigh", "shank")},
                landmark_error_plain_pct=nme(plain), landmark_error_adapted_pct=nme(adapted))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    rows = []
    cases = [("speed", "none", "Different movement speed + pause"),
             ("scale_shift", "none", "Different position and scale"),
             ("combined", "none", "Speed + position + scale"),
             ("occlusion", "none", "Lower body hidden for 1.3 s"),
             ("tilt", "none", "Camera tilted 8 deg, rotation off"),
             ("tilt", "global", "Camera tilted 8 deg, global Procrustes rotation"),
             ("set10", "none", "Set of 10 repetitions that get slower")]
    FRfull = None
    for name, rot, desc in cases:
        a = analyze(REF, f"data/test_cases/{name}.mp4", rotation=rot, log=lambda *_: None)
        if FRfull is None:
            FRfull = a["FR"]
            core = fe.detect_motion_segment(FRfull, a["R"]["fps"], pad_s=0.0)
        fe_err, pe, n_eval = frame_errors(a, TRUTH[name], core)
        m = a["metrics"]
        row = dict(case=name + ("" if rot == "none" or name != "tilt" else "_rot"), description=desc,
                   frame_err_equal_index=fe_err["eq"], frame_err_linear=fe_err["lin"], frame_err_dtw=fe_err["dtw"],
                   pose_err_equal_index=pe["eq"], pose_err_linear=pe["lin"], pose_err_dtw=pe["dtw"],
                   landmark_err_none=m["landmark_error_pct_of_height"]["none"],
                   landmark_err_time=m["landmark_error_pct_of_height"]["time"],
                   landmark_err_space=m["landmark_error_pct_of_height"]["space"],
                   landmark_err_both=m["landmark_error_pct_of_height"]["both"],
                   scale_est=m["scale"], scale_true=TRUTH[name]["scale"], rot_est=m["rotation_deg"],
                   rot_true=TRUTH[name]["angle"], missing_pct_user=m["missing_landmark_pct"]["user"], n_eval=n_eval,
                   n_reps_found=m["n_user_reps"], n_reps_true=TRUTH[name].get("n_reps", 1))
        rows.append(row)
        tag = name if not (name == "tilt" and rot == "global") else "tilt_rot"
        print(f"{tag:12s} frame err (eq/lin/dtw) {fe_err['eq']:.1f}/{fe_err['lin']:.1f}/{fe_err['dtw']:.1f}  pose err deg {pe['eq']:.1f}/{pe['lin']:.1f}/{pe['dtw']:.1f}  "
              f"lm err none/both {row['landmark_err_none']:.1f}/{row['landmark_err_both']:.1f}%  "
              f"scale {row['scale_est']:.3f} (true {row['scale_true']})  rot {row['rot_est']:.1f} (true {row['rot_true']})")
        if not args.no_video:
            d = os.path.join(OUT, tag)
            save_reports(a, d)
            key_frame_png(a, d)
            if tag in ("speed", "combined", "occlusion", "tilt_rot", "set10"):
                render_videos(a, d, log=lambda *_: None)
        if name == "set10":
            d = np.array([r["duration_s"] for r in m["reps"]])
            print("   set10 reps found", m["n_user_reps"], "durations", d.round(2).tolist(),
                  "corr with true slowdown", round(float(np.corrcoef(d, TRUTH[name]["rep_slowdown"])[0, 1]), 4),
                  "match%", [round(r["match_pct"]) for r in m["reps"]])
            set_info = dict(durations_s=d.tolist(), true_slowdown=TRUTH[name]["rep_slowdown"],
                            corr=float(np.corrcoef(d, TRUTH[name]["rep_slowdown"])[0, 1]), reps=m["reps"])
    # reference that is itself a set: the template is chosen automatically
    a2 = analyze("data/test_cases/set10.mp4", "data/test_cases/speed.mp4", log=lambda *_: None)
    print("reference = set of", a2["metrics"]["n_ref_reps"], "reps -> template rep", a2["metrics"]["template_rep"],
          "feature rmse (equal/linear/dtw)", [round(v, 1) for v in a2["metrics"]["feature_rmse_deg"].values()])
    ptest = proportion_test()
    print("proportion test", json.dumps(ptest))
    # real pair (two different people, different cameras)
    a = analyze(REF, REAL_USER, usr_range=(0, 210), log=lambda *_: None)
    m = a["metrics"]
    print("real pair", json.dumps({k: m[k] for k in ("feature_rmse_deg", "landmark_error_pct_of_height", "limb_angle_error_deg", "per_limb_angle_error_deg_aligned", "missing_landmark_pct")}, indent=1))
    if not args.no_video:
        d = os.path.join(OUT, "real_pair")
        save_reports(a, d); key_frame_png(a, d); difficult_frame_png(a, d); render_videos(a, d, log=lambda *_: None)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    json.dump(dict(rows=rows, real_pair=m, set10=set_info, proportion_test=ptest,
                   template_test=dict(n_ref_reps=a2["metrics"]["n_ref_reps"], template_rep=a2["metrics"]["template_rep"])),
              open(os.path.join(OUT, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
