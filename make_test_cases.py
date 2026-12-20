"""Generate controlled test videos from the reference video, with KNOWN ground truth.
 speed       : slow descent (x1.8), 1 s pause near the bottom, slow bottom (x2), faster ascent (x0.8)
 scale_shift : person smaller (x0.7) and shifted in the image
 combined    : speed + scale/shift
 occlusion   : combined + lower body hidden for ~1.3 s (landmarks lost)
 tilt        : combined time warp + camera rotated by 8 deg (rotation correction case)
 set10       : a set of 10 repetitions that get slower (x0.9 -> x1.6, fatigue), person smaller and shifted
Ground truth: for every test-video frame u the reference frame r(u) it was made from.
"""
import json
import os
import sys

import cv2
import numpy as np

SRC = "data/videos/ceacf42d27dc.mp4"
OUT = "data/test_cases"
S0, S1 = 300, 505                       # source frames used (contains stand-still, squat, stand-still)
# time-warp recipe, in SOURCE frame numbers: ("play", from, to, slow-down factor) or ("hold", frame, n_output_frames)
OPS = [("play", 300, 331, 1.0),      # standing
       ("play", 331, 425, 1.8),      # slow descent
       ("hold", 425, 30),            # 1 s pause near the bottom
       ("play", 425, 445, 2.0),      # slow bottom
       ("play", 445, 482, 0.8),      # faster ascent
       ("play", 482, 505, 1.0)]      # standing


def time_warp_map():
    """r(u): source frame (relative to S0) for each output frame u (float)."""
    r_of_u = []
    for op in OPS:
        if op[0] == "play":
            _, a, b, f = op
            n = int(round((b - a) * f))
            r_of_u += list(a - S0 + np.arange(n) / f)
        else:
            _, a, n = op
            r_of_u += [a - S0] * n
    return np.array(r_of_u)          # relative to S0


def set_warp_map(n_reps=10, f_first=0.9, f_last=1.6, rest=10, a=320, b=495):
    """A set of n_reps repetitions that get slower (fatigue): rep k plays source frames a..b at speed 1/f_k,
    with `rest` frames of standing between repetitions.  Returns r(u) relative to S0 and the factors."""
    fs = np.linspace(f_first, f_last, n_reps)
    r = []
    for f in fs:
        n = int(round((b - a) * f))
        r += list(a - S0 + np.arange(n) / f)
        r += [a - S0] * rest
    return np.array(r), fs


def blend_frame(frames, r):
    r = float(np.clip(r, 0, len(frames) - 1))
    i = int(np.floor(r)); j = min(i + 1, len(frames) - 1); w = r - i
    return cv2.addWeighted(frames[i], 1 - w, frames[j], w, 0) if w > 1e-3 else frames[i]


def affine(frame, scale=1.0, shift=(0, 0), angle=0.0):
    h, w = frame.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += shift
    return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def write(path, frames, fps=30):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def main():
    os.makedirs(OUT, exist_ok=True)
    cap = cv2.VideoCapture(SRC)
    cap.set(cv2.CAP_PROP_POS_FRAMES, S0)
    src = [cap.read()[1] for _ in range(S0, S1)]
    cap.release()
    h, w = src[0].shape[:2]
    r_warp = time_warp_map()
    n = len(r_warp)
    r_ident = np.arange(len(src), dtype=float)
    r_set, set_factors = set_warp_map()
    cases = {
        "speed": dict(r=r_warp, scale=1.0, shift=(0, 0), angle=0.0, occlude=None),
        "scale_shift": dict(r=r_ident, scale=0.7, shift=(70, 40), angle=0.0, occlude=None),
        "combined": dict(r=r_warp, scale=0.7, shift=(-60, 30), angle=0.0, occlude=None),
        "occlusion": dict(r=r_warp, scale=0.7, shift=(-60, 30), angle=0.0, occlude=(120, 160)),
        "tilt": dict(r=r_warp, scale=1.0, shift=(0, 0), angle=8.0, occlude=None),
        "set10": dict(r=r_set, scale=0.8, shift=(30, 20), angle=0.0, occlude=None),
    }
    truth = {}
    for name, c in cases.items():
        frames = []
        for u, r in enumerate(c["r"]):
            f = blend_frame(src, r)
            f = affine(f, c["scale"], c["shift"], c["angle"])
            if c["occlude"] and c["occlude"][0] <= u < c["occlude"][1]:
                f = f.copy(); f[int(0.55 * h):] = (200, 200, 200)       # lower body hidden
            frames.append(f)
        write(f"{OUT}/{name}.mp4", frames)
        truth[name] = dict(ref_frame=[float(S0 + r) for r in c["r"]], scale=c["scale"], shift=list(c["shift"]),
                           angle=c["angle"], occlude=c["occlude"])
        if name == "set10":
            truth[name]["n_reps"] = len(set_factors); truth[name]["rep_slowdown"] = [float(x) for x in set_factors]
        print(name, len(frames), "frames")
    json.dump(truth, open(f"{OUT}/truth.json", "w"))


if __name__ == "__main__":
    main()
