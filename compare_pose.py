"""Compare the three pose back-ends (mediapipe / yolo / fusion) on all test videos.
    python compare_pose.py
Writes outputs/tests/pose_backends.csv, .md and pose_backends.png.
Pose error is measured in ONE common space for all back-ends (MediaPipe 3D angles of the reference video) so the
numbers are comparable: matched reference frame vs the true reference frame of the test video (ground truth)."""
import csv
import json
import os

import numpy as np

from squat_align import features as fe
from squat_align import pose as ps
from squat_align.pipeline import analyze

REF = "data/videos/ceacf42d27dc.mp4"
REAL = "data/videos/6a098baef63d.mp4"
TRUTH = json.load(open("data/test_cases/truth.json"))
OUT = "outputs/tests"
CASES = ["speed", "scale_shift", "combined", "occlusion", "tilt", "set10"]
BACKENDS = ["mediapipe", "yolo", "fusion"]
quiet = lambda *_: None


def main():
    os.makedirs(OUT, exist_ok=True)
    Rmp = ps.extract(REF, "cache", backend="mediapipe", log=quiet)
    common = fe.feature_matrix(Rmp["w3d"], Rmp["vis"]) * 90          # common space (deg)
    core = fe.detect_motion_segment(common / 90, Rmp["fps"], pad_s=0.0)
    rows = []
    for case in CASES + ["real_pair"]:
        usr = REAL if case == "real_pair" else f"data/test_cases/{case}.mp4"
        for b in BACKENDS:
            a = analyze(REF, usr, usr_range=(0, 210) if case == "real_pair" else None, pose=b, log=quiet)
            m = a["metrics"]
            row = dict(case=case, backend=b, missing_pct_user=m["missing_landmark_pct"]["user"],
                       landmark_err_both=m["landmark_error_pct_of_height"]["both"],
                       feature_rmse_dtw=m["feature_rmse_deg"]["dtw"], n_reps=m["n_user_reps"],
                       seconds=m["pose_seconds"]["user"] + m["pose_seconds"]["reference"], pose_err_dtw=np.nan)
            if case in TRUTH:
                r_true = np.array(TRUTH[case]["ref_frame"])
                t = np.arange(a["ue"] - a["us"])
                rt = r_true[np.clip(a["us"] + t, 0, len(r_true) - 1)]
                sel = (rt >= core[0]) & (rt <= core[1])
                mp = a["map_dtw"]
                ref_f = np.clip(mp[sel], 0, len(common) - 1)
                tru_f = common[np.rint(rt[sel]).astype(int)]
                row["pose_err_dtw"] = float(np.sqrt(np.nanmean((common[ref_f] - tru_f) ** 2)))
            if b == "fusion":
                st = m["pose_fusion_stats"]["user"]
                row.update(agree_median_pct_torso=st["median_distance_pct_torso"], agree_pct=st["agree_pct_of_both"],
                           filled_by_yolo_pct=st["filled_by_yolo_pct"], filled_by_mediapipe_pct=st["filled_by_mediapipe_pct"])
            rows.append(row)
            print(f"{case:12s} {b:10s} missing {row['missing_pct_user']:5.1f}%  lm err {row['landmark_err_both']:5.2f}%  "
                  f"pose err {row['pose_err_dtw']:5.2f}  rmse {row['feature_rmse_dtw']:5.2f}  reps {row['n_reps']}  {row['seconds']:.0f}s", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "backend"), k))
    with open(os.path.join(OUT, "pose_backends.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    json.dump(rows, open(os.path.join(OUT, "pose_backends.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
