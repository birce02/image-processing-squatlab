"""Command line entry point.

Examples:
    # two local files, one repetition each
    python run.py --reference data/videos/ceacf42d27dc.mp4 --user data/videos/6a098baef63d.mp4 --user-range 0 210

    # a YouTube link as reference, your own set of several repetitions as user video
    python run.py --reference "https://www.youtube.com/watch?v=XXXXXXXXXXX" --ref-time 12 30 --user my_set.mp4
"""
import argparse
import json

from squat_align.features import PoseQualityError
from squat_align.pipeline import run
from squat_align.source import resolve


def main():
    ap = argparse.ArgumentParser(description="Align and overlay a reference squat and a user squat (one repetition or a whole set).")
    ap.add_argument("--reference", required=True, help="reference video: file or link (YouTube...)")
    ap.add_argument("--user", required=True, help="user video: file or link; may contain several repetitions")
    ap.add_argument("--ref-time", nargs=2, type=float, metavar=("START_S", "END_S"), help="use only this part of the reference (seconds)")
    ap.add_argument("--user-time", nargs=2, type=float, metavar=("START_S", "END_S"), help="use only this part of the user video (seconds)")
    ap.add_argument("--ref-range", nargs=2, type=int, metavar=("START", "END"), help="same, as frame numbers")
    ap.add_argument("--user-range", nargs=2, type=int, metavar=("START", "END"), help="same, as frame numbers")
    ap.add_argument("--ref-rep", type=int, help="if the reference contains several repetitions: use this one (1-based) as template (default: the most typical)")
    ap.add_argument("--no-split", action="store_true", help="do not split into repetitions: treat the selected part as ONE movement")
    ap.add_argument("--min-drop", type=float, default=12.0, dest="drop_deg",
                    help="a movement counts as a repetition when the knee angle drops this many degrees below standing (default 12; lower it for very shallow squats)")
    ap.add_argument("--pose", choices=["mediapipe", "yolo", "fusion"], default="mediapipe",
                    help="pose estimator: mediapipe (default), yolo (YOLOv8-pose) or fusion (both combined)")
    ap.add_argument("--mirror", choices=["auto", "off", "on"], default="auto",
                    help="auto (default): if the two people face opposite directions the reference is mirrored; off / on = never / always")
    ap.add_argument("--arm-weight", type=float, default=0.3, help="weight of the arm segments in the overall match (legs and trunk = 1); the whole body is still compared and drawn")
    ap.add_argument("--proportions", choices=["adapt", "none"], default="none",
                    help="'none' (default): the reference skeleton is only moved and scaled as a whole; 'adapt': it also gets the user's trunk/thigh/shank lengths, directions unchanged")
    ap.add_argument("--anchor", choices=["ankle", "pelvis"], default="ankle", help="body point that is centred (default ankle)")
    ap.add_argument("--rotation", choices=["none", "global"], default="none",
                    help="'global' = one Procrustes rotation for the whole clip (use only for a tilted camera)")
    ap.add_argument("--band", type=float, default=0.35, help="DTW Sakoe-Chiba band as fraction of the sequence length")
    ap.add_argument("--out", default="outputs/demo", help="output folder")
    ap.add_argument("--cache", default="cache", help="pose cache folder")
    args = ap.parse_args()

    ref_path = resolve(args.reference)
    usr_path = resolve(args.user)

    def window(path, seconds, frames):
        if frames:
            return tuple(frames)
        if seconds:
            import cv2
            fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 30.0
            return int(seconds[0] * fps), int(seconds[1] * fps)
        return None

    try:
        a = run(ref_path, usr_path, args.out, ref_range=window(ref_path, args.ref_time, args.ref_range),
                usr_range=window(usr_path, args.user_time, args.user_range), ref_rep=args.ref_rep, split=not args.no_split, drop_deg=args.drop_deg, pose=args.pose, mirror=args.mirror,
                proportions=args.proportions, arm_weight=args.arm_weight, anchor=args.anchor, rotation=args.rotation, cache_dir=args.cache, band=args.band)
    except PoseQualityError as e:
        raise SystemExit("ERROR: " + str(e))
    m = a["metrics"]
    print(json.dumps({k: m[k] for k in ("n_user_reps", "n_ref_reps", "template_rep", "scale", "bone_scale_vs_height_scale",
                                         "feature_rmse_deg", "landmark_error_pct_of_height")}, indent=2))
    for r in m["reps"]:
        weak = ("weakest {weakest_limb} {weakest_limb_match_pct:.0f}%".format(**r) if r["weakest_limb"] else "weakest limb: not enough data")
        flag = "" if r["reliable"] else "  UNRELIABLE ({reason})".format(**r)
        print("rep {rep:2d}  {duration_s:5.2f}s  depth {depth_knee_deg:5.1f} deg  overall match {match_pct:5.1f}%  {weak}  worst: {worst_limb} ({worst_limb_deg:.0f} deg){flag}".format(weak=weak, flag=flag, **r))
        if r["weakest_limb"] and r["weakest_limb_match_pct"] < 50:
            high = "Overall match is high, but" if r["match_pct"] >= 70 else "Note:"
            print("        !! {} {} differs (only {:.0f}% match)".format(high, r["weakest_limb"], r["weakest_limb_match_pct"]))
    hint = m["camera_tilt_hint"]
    if hint["suspected"]:
        print("NOTE: the camera may be tilted by about {:.0f} deg - try --rotation global".format(abs(hint["estimated_deg"])))
    print("outputs written to", args.out)


if __name__ == "__main__":
    main()
