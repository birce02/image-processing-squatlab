# Squat Alignment: reference vs. user overlay

Image Processing term project. A reference squat and a user's squat **set** (one repetition or many) are **aligned in time** (Dynamic Time Warping on joint angles, repetition by repetition) and **in space** (one whole-body translation + ONE scale for the whole skeleton; no limb is scaled or moved on its own), then drawn together on the user's video. Matching limbs get a green halo, visibly different limbs a red one, and every repetition gets its own numbers (depth, duration, % of limbs matching).

> Movement: bodyweight squat (the instructor allowed it instead of a yoga pose).

> **About this repository:** it holds the source code only. The input videos (YouTube, see section 7), the generated outputs and the YOLO model file are not included: the videos belong to their creators. Download the videos with the links in section 7 (the web interface's "YouTube link" tab or `python run.py --reference <link> ...` saves them into `data/videos/`), and `yolov8n-pose.pt` downloads itself the first time `--pose fusion` is used. `python make_test_cases.py` and `python evaluate.py` recreate the test videos and results.

## 1. Setup

Python **3.10 – 3.12** (tested on 3.12 on Windows and in a Linux sandbox; the pinned mediapipe 0.10.18 is not available for Python 3.13+).

```
python -m venv .venv
.venv\Scripts\activate          # Windows      (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Critical versions used for the results below: mediapipe 0.10.18, numpy 1.26.4, scipy 1.17.1, tslearn 0.11.0, OpenCV 4.11, matplotlib 3.11, yt-dlp (only for links).
**No model download is needed for the default (MediaPipe) run**: the MediaPipe Pose model (`pose_landmark_full.tflite`, BlazePose GHUM, `model_complexity=1`) is inside the mediapipe pip wheel. The only model download is `yolov8n-pose.pt` (about 6 MB, from Ultralytics, saved into `models/`), and only when `--pose yolo` or `--pose fusion` is used for the first time.
`ffmpeg` is optional: if it is on the PATH the output videos are re-encoded to H.264 so they play everywhere.

## 2. Run

**Demo (two local files, one repetition each):**
```
python run.py --reference data/videos/ceacf42d27dc.mp4 --user data/videos/6a098baef63d.mp4 --user-range 0 210 --out outputs/demo
```
(or `run_demo.bat` / `./run_demo.sh`). About 40 s on a laptop CPU, no GPU. `--user-range 0 210` is needed because this user video ends with a YouTube end card.

**A set of several repetitions** (10-repetition test video that gets slower, made by `make_test_cases.py`):
```
python run.py --reference data/videos/ceacf42d27dc.mp4 --user data/test_cases/set10.mp4 --out outputs/set10
```
The set is split into repetitions automatically, each repetition is aligned to the reference separately, and a table with depth, duration, overall match and the weakest limb is printed and saved (`reps.csv`, `reps.png`).

**Any YouTube squat video (link instead of a file):**
```
python run.py --reference "https://www.youtube.com/watch?v=XXXXXXXXXXX" --ref-time 12 30 --user "https://www.youtube.com/watch?v=YYYYYYYYYYY" --user-time 5 80
```
Links are downloaded with yt-dlp (up to 720p) into `data/videos/` and logged with title, uploader, URL and date in `data/videos/sources.csv` (ready-made credits). `--ref-time` / `--user-time` (seconds) cut the video to the squats, so intros are skipped and pose estimation only runs on the selected part. *The download step could not be tested in the development sandbox (no internet access to YouTube); the rest of the pipeline was tested on local files.*

**Your own recording:** `python run.py --reference ref.mp4 --user me.mp4 --out outputs/mine`. Film both from a similar, fixed side or three-quarter view with the whole body in the image.

## 2b. Web interface

```
python app.py          # opens http://127.0.0.1:5000   (or run_web.bat / ./run_web.sh)
```
Everything above in the browser: choose the **reference** and **your video** from the included videos, **upload a file**, paste a **YouTube link** (yt-dlp) or **record with your camera** (browser camera, 5 s countdown, works on localhost); optional time window per video; all settings (pose estimator, repetition threshold, proportions, anchor, rotation, template repetition, DTW band); progress per step; result page with the aligned video, per-repetition table, limb differences, figures, downloads; a **History** page (saved in `outputs/web/`) and a **Test evidence** page with the tables of all experiments. Recordings and uploads are converted to H.264 mp4 with ffmpeg (install ffmpeg for camera recordings and .mov/.webm files). Flask serves the page on your own computer only (127.0.0.1); nothing is sent anywhere except the YouTube download.

### Outputs (`outputs/<name>/`)

| File | Content |
|---|---|
| `aligned_overlay.mp4` | **The result.** User video + reference skeleton (blue) over user skeleton (orange); green/red limb halos; sidebar with the *matched reference frame*, the DTW path of the current repetition, the frame correspondence, the repetition counter and the list of differing limbs. Nothing is compared while resting between repetitions |
| `ablation_comparison.mp4` | 4 panels of the same frames: 1) no alignment, 2) time only (DTW), 3) space only, 4) time + space |
| `reps.csv`, `reps.png` | per repetition: duration, tempo vs. template, depth (lowest knee angle), pose RMSE, overall match (`match_pct`), per-limb match (`limb_match_pct`), weakest limb, worst limb, `reliable` / `reason` |
| `frame_correspondence.csv` | user frame -> matched reference frame (DTW) and the equal-index frame for comparison, e.g. user frame 112 (3.73 s) <-> reference frame 428 (14.27 s) |
| `temporal_alignment.png` | knee angle before / after DTW and the matched reference frame of every user frame |
| `ablation_keyframe.png`, `difficult_frame.png`, `limb_differences.png` | still images for the report |
| `metrics.json` | all numbers (see 5) |

### Command line options

| Option | Default | Meaning |
|---|---|---|
| `--reference`, `--user` | required | file or link |
| `--mirror` | `auto` | `auto`: if the reference person and the user face opposite directions (filmed from the other side) the reference is mirrored horizontally with left/right swapped; `off` / `on` |
| `--pose` | `mediapipe` | pose estimator: `mediapipe`, `yolo` (YOLOv8-pose) or `fusion` (both combined, see 4.5) |
| `--ref-time A B`, `--user-time A B` | whole video | seconds to use (frame numbers: `--ref-range`, `--user-range`) |
| `--ref-rep N` | most typical | if the reference itself is a set: which repetition is the template (1-based) |
| `--no-split` | off | treat the selected part as ONE movement |
| `--min-drop` | `12` | knee-angle drop (deg) that counts as a repetition; lower it for very shallow squats |
| `--proportions none\|adapt` | `none` | `none`: the reference skeleton gets ONE scale for the whole body; `adapt` (optional): it is rebuilt with the user's trunk/thigh/shank lengths (4.3) |
| `--arm-weight` | `0.3` | weight of the four arm segments in the overall match (`match_pct`); legs and trunk count 1. The whole body is still compared and drawn; `1` = every limb counts the same (`match_pct_equal_weights` always keeps that value) |
| `--anchor ankle\|pelvis` | `ankle` | body point that is made to coincide (4.3) |
| `--rotation none\|global` | `none` | `global` = one Procrustes rotation for the whole clip (tilted camera only) |
| `--band` | `0.35` | DTW Sakoe-Chiba band as a fraction of the sequence length |
| `--out`, `--cache` | `outputs/demo`, `cache` | output folder, pose cache (`.npz`, makes re-runs fast) |

Other key constants (in code): landmark visibility threshold 0.5 (`pose.py`), interpolate gaps up to 0.5 s, Savitzky-Golay window 9 / order 2, repetition prominence 50 % of the squat depth and 0.35 s padding (`features.py`), limb "differs" if its direction differs by more than 15 deg, joint ring if farther than 7 % of body height (`pipeline.py`).

## 3. Reproduce the evidence (test cases)

```
python make_test_cases.py     # builds data/test_cases/*.mp4 + truth.json from the reference video
python evaluate.py            # numbers, figures and videos in outputs/tests/   (--no-video = numbers only, ~1 min)
python compare_pose.py        # mediapipe vs yolo vs fusion on all test videos      -> outputs/tests/pose_backends.*  (~10 min, first run downloads the 7 MB YOLO weights)
python temporal_experiment.py # why DTW / why these features: 8 temporal methods vs ground truth -> temporal_methods.*
python procrustes_demo.py     # one consistent transform vs per-frame Procrustes      -> procrustes_demo.*
```

## 4. How it works

```
video -> MediaPipe Pose -> clean landmarks -> joint-angle features -> split into repetitions
      -> DTW of every repetition against the reference template -> frame map (one ref frame per user frame)
      -> 2D pixels -> whole-body transform (translation + ONE scale [+ optional proportions] [+ optional rotation]) -> overlay
```

### 4.1 Pose estimation and cleaning (`squat_align/pose.py`)
13 landmarks: nose, shoulders, elbows, wrists, hips, knees, ankles. 2D pixel positions are used for drawing, MediaPipe's 3D *world* landmarks for angles (less sensitive to the camera view than 2D angles).
**Low confidence / missing landmarks:** visibility < 0.5 or outside the image -> missing. Gaps up to 0.5 s are interpolated linearly; longer gaps stay missing. Then Savitzky-Golay smoothing. Limbs with a landmark that was missing (in either video) are drawn **grey** and are **not judged** as matching or different; if the anchor point is lost the last reliable position is bridged so the overlay does not disappear.

### 4.2 Repetitions and temporal alignment (`features.py`, `temporal.py`)
Features per frame (degrees / 90): knee angle, hip angle, trunk lean, shoulder (arm raise) angle, elbow angle; weights 1, 1, 1, 0.4, 0.3 (legs and trunk define the squat phase, arms are held differently by different people). Left/right are averaged, weighted by visibility.
**Repetitions:** movement = knee angle more than 12 deg below its standing level. Inside it, the knee-angle valleys are the bottoms of the repetitions (a bounce at the bottom smaller than half the squat depth is *not* a new repetition); neighbouring repetitions are cut at the highest point between them, 0.35 s of standing is added at both ends. If the reference is a set too, the most typical repetition (median depth and duration) is the template (`--ref-rep` to choose).
**DTW:** every user repetition is aligned to the template with `tslearn.metrics.dtw_path` (Sakoe-Chiba band 35 %). The path is many-to-many; for each user frame the *median* of its matched reference frames is used, made monotone and smoothed over 5 frames. Different speeds, pauses and a slowing-down set are handled because the path may be flat or steep anywhere, not just offset. Frames between repetitions (rest) show the template's first frame and are not compared.

### 4.3 Spatial alignment (`spatial.py`)
`P_ref' = A_usr(t) + R * ( rebuilt reference skeleton )`: one **consistent whole-body** transform, nothing fitted per frame or per limb.
* **Translation:** per frame, mid-ankle of the reference is moved onto the mid-ankle of the user (feet stay planted in a squat, so depth differences stay visible; `--anchor pelvis` would force the hips to coincide and hide them). Handles a person standing at a different image position.
* **Scale:** ONE factor for the whole clip = user standing height / reference standing height (mid-shoulder to mid-ankle, vertical distance, in the most upright frames; vertical extent is little affected by a yaw difference).
* **Body proportions, optional** (`--proportions adapt`, NOT the default of `run.py` and the web page; the default `none` uses one scale for the whole body and nothing else): people have different trunk / thigh / shank lengths. These three lengths are measured ONCE per video in the standing frames (the bones are vertical there, so the camera yaw does not matter) and the reference skeleton is rebuilt from the pelvis with the *user's* lengths while every bone *direction* of the reference is kept. So differences caused by body build disappear, differences in joint angles stay. Factors are limited to 0.75 - 1.33 of the height scale.
* **Rotation:** none by default (upright camera assumed; trunk lean is a real difference to show). With `--rotation global`, a single angle is estimated for the whole clip by `scipy.linalg.orthogonal_procrustes` on all matched, centred and scaled frames; reflection is forbidden (det = +1) and the angle is limited to +-15 deg.

### 4.4 Drawing (`render.py`, `pipeline.py`)
Reference = blue, user = orange. Per limb the 2D direction difference is computed after alignment: <= 15 deg green halo, > 15 deg red halo (+ angle in the sidebar), uncertain grey. Joints farther than 7 % of body height get a red ring (nose excluded: it depends on the view). Per repetition, `match_pct` ("overall match" in the web interface) is the weighted share of (frame x limb) pairs that are green: legs and trunk count 1, the four arm segments count `--arm-weight` (default 0.3), because a squat is mostly legs and trunk and the arm landmarks (hands on a bar, behind the head) are the least reliable. The whole body is still compared and drawn; `match_pct_equal_weights` keeps the plain average (arms = 1). It is an average over all limbs and frames, so one clearly wrong limb can hide behind a high value (a left arm 45 deg off gives about 90 %); `weakest_limb` is not weighted and still shows it. Therefore `limb_match_pct` gives the match per limb (keys = the labels of `render.LABEL`, the two trunk sides are pooled) and `weakest_limb` / `weakest_limb_match_pct` name the least matching limb. A limb that was judged in fewer than 20 % of the frames is not chosen (`weakest_limb` is `null` = not enough data). Below 50 % a red warning is shown in the web page and `run.py` prints it ("overall match is high, but L upper arm differs"). The percentage says the movement looks like the reference, not that the squat is performed correctly.

**Unreliable repetitions.** Joint angles that could not be measured are NaN. For every repetition, a feature that is NaN in more than half of its frames (in the reference template or in the user repetition) is removed from that repetition's DTW on both sides (the weights follow), the remaining gaps are filled with `features.fill_nan` for the DTW only; reported numbers are never computed from the filled values of this step. If the knee angle was measured in less than 70 % of the frames of a repetition (or of the reference template), the repetition gets `reliable: false` and a short `reason` in `metrics.json` / `reps.csv`; the log, the video ("UNRELIABLE REP k") and the web page warn about it. If no repetition is reliable, a `PoseQualityError` explains what to change (one person, whole body visible, another part of the video or another video). `depth_knee_deg`, `pose_rmse_deg` and `feature_rmse_deg` ignore NaN values.

**Camera tilt hint.** With `--rotation none` (default) the tool only suggests a correction, it never applies one: for the six limbs left/right trunk, thighs and shanks the median of the SIGNED direction difference (user minus reference, after alignment) is computed. If all six have the same sign, each is at least 4 deg, and the largest and smallest differ by at most 5 deg, `camera_tilt_hint` in `metrics.json` has `suspected: true` and `estimated_deg`, the log and the web page say "the camera may be tilted by about X deg, try rotation global". A real trunk lean does not trigger it (only the trunk rotates, the legs do not).

### 4.5 Second pose estimator and fusion (`pose.py`, `--pose`)
Besides MediaPipe Pose the project can use **YOLOv8-pose** (Ultralytics, COCO-17 keypoints, weights `yolov8n-pose.pt` downloaded automatically into `models/`; several people may be in the image, the person is followed by box overlap). It gives 2D points only, so its angles are 2D.
**Fusion** (`--pose fusion`) runs both: for every landmark, if the two estimates are closer than 25% of the torso length they are averaged (weighted by confidence), if they disagree the more confident one wins, and a landmark that only one of them found is taken from that one. Joint angles still come from MediaPipe's 3D world landmarks. Default stays `mediapipe` (fastest, no PyTorch needed); the choice is documented by the experiment in 5.1. If `ultralytics` is not installed only `--pose mediapipe` works.

## 5. Results

Real pair (reference: side view, studio; user: three-quarter view, gym; 1 repetition, 155 user frames; produced with `python run.py ...`, i.e. one scale for the whole body):

| | equal frame index | linear time scaling | DTW |
|---|---|---|---|
| joint-angle RMSE of matched frames (deg) | 17.8 | 18.1 | **15.5** |

| landmark error (% of body height) | no alignment | time only | space only | time + space |
|---|---|---|---|---|
| real pair | 10.1 | 10.2 | 8.8 | **7.4** |

The gain on the real pair is moderate: two different people with different cameras. After alignment legs (3-9 deg) and trunk (3-4 deg) agree, the arms differ (12-31 deg: extended vs bent) - the real difference stays visible (`limb_differences.png`). The two people have almost the same proportions (trunk / thigh / shank factors 1.02 / 0.97 / 1.01), so the proportion adaptation changes little here: 7.4 % with one scale only (`run.py` default, the demo command) and 7.5 % with `--proportions adapt` (the setting `evaluate.py` still uses, see below).

**Deliberate leg error** (the brief's "visible movement difference"): the same reference against a user who squats with a wrong leg technique on purpose (knees far forward, heels up, much too deep; `lWQZKhnkTEY.mp4`, the first two repetitions):
```
python run.py --reference data/videos/ceacf42d27dc.mp4 --ref-time 10.2 16.8 --user data/videos/lWQZKhnkTEY.mp4 --user-time 0 7.4 --out outputs/wrong_leg
```

| | correct user, MediaPipe (demo) | wrong-leg user, MediaPipe | correct user, **fusion** | wrong-leg user, **fusion** |
|---|---|---|---|---|
| reference / user window (s) | whole / 0-7 | 10.2-16.8 / 0-7.4 | 11.5-14.9 / 0-6.7 | 11.5-14.9 / 0-7.4 |
| repetitions | 1 | 2 | 1 | 2 |
| depth (lowest knee angle), reference 94 deg | 88 deg | **54 / 45 deg** | 88 deg | **54 / 45 deg** |
| overall match (arms weight 0.3) | 89 % | 69 / 77 % | 81 % | **55 / 55 %** |
| **weakest limb** | L forearm 10 % | **L shank 42 / 44 %** | R upper arm 0 % | **L thigh 36 %** / L upper arm 33 % |
| legs, mean direction difference (thigh / shank) | 8-9 / 3-4 deg | 3-10 / 9-16 deg | 12-15 / 5-7 deg | **19-21 / 15-16 deg** |
| pose RMSE equal / linear / DTW (deg) | 17.8 / 18.1 / **15.5** | 30.9 / 23.8 / **23.5** | 23.4 / 25.0 / **22.7** | 26.1 / 25.8 / **23.5** |
| landmark error none -> time + space | 10.1 % -> **7.4 %** | 18.7 % -> **13.9 %** | 11.3 % -> **9.5 %** | 13.5 % -> **11.7 %** |
| missing landmarks (user) | 0.2 % | 32 % | 0 % | 18 % |
| camera views / mirrored | 3/4 + 3/4 / no | 3/4 + side / **yes** | 3/4 + 3/4 / no | 3/4 + side / **yes** |

Fusion commands (same reference window for both users):
```
python run.py --reference data/videos/ceacf42d27dc.mp4 --ref-time 11.5 14.9 --user data/videos/6a098baef63d.mp4 --user-time 0 6.7 --pose fusion --out outputs/correct_fusion
python run.py --reference data/videos/ceacf42d27dc.mp4 --ref-time 11.5 14.9 --user data/videos/lWQZKhnkTEY.mp4 --user-time 0 7.4 --pose fusion --out outputs/wrong_leg_fusion
```

The wrong leg technique stays visible after alignment, with both estimators: with MediaPipe the shank is the weakest limb in both wrong repetitions; with fusion (fewer missing landmarks, 18 % instead of 32 %) all four leg segments differ by 15-21 deg and the overall match drops from 81 % (correct user) to 55 %. With the correct user the legs agree and only the arm position differs (that is why the weakest limb there is an arm). The overall match alone (69-77 %) would hide this, which is why the weakest limb is reported next to it. Run on the whole video (5 squats, the last one done correctly), the weakest limb is the shank or thigh in the four wrong squats and the forearm in the correct one (section 5.4). The user video has 32 % missing landmarks (small person, hands leave the image), so these numbers are less precise than the demo.

Controlled test cases with known ground truth, made from the reference video (`make_test_cases.py`); *pose error* = angle difference between the matched reference frame and the true one:

| Required evidence | Test case | Result |
|---|---|---|
| Different movement speeds | `speed`: slow descent x1.8, 1 s pause near the bottom, slow bottom x2, faster ascent x0.8 | pose error equal index **42.5 deg**, linear 12.7, DTW **0.65** |
| Different position / scale | `scale_shift`: person x0.7 and shifted | estimated scale **0.70** (true 0.70); landmark error 19.3 % -> **0.3 %** |
| Speed + position + scale | `combined` | pose error 42.3 / 12.7 / **0.65** deg; landmark error 26.9 % -> **0.6 %** |
| **Set of repetitions** | `set10`: 10 repetitions that get slower (x0.9 -> x1.6), person smaller and shifted | **10 / 10 repetitions found**; measured durations 4.6 -> 7.7 s, correlation with the true slowdown **0.9999**; pose error equal 23.4 / linear 3.2 / DTW **0.7** deg; landmark error 12.8 % -> **1.3 %** |
| Set as reference | reference = `set10`, user = `speed` | 10 repetitions found, template = #5 (median); pose RMSE equal 37.2 / linear 10.8 / DTW **0.9** deg |
| Body proportions | synthetic user skeleton with trunk x0.88, thigh x1.18, shank x1.10, 1 px noise | estimated factors 0.85 / 1.13 / 1.05; landmark error plain similarity 3.7 % -> **0.6 %** with `adapt` |
| Visible difference | real pair (arms); deliberately wrong leg technique (knees far forward, heels up, `lWQZKhnkTEY.mp4`, see 5.4) | arms flagged red, legs and trunk green; in the wrong-leg video the **weakest limb is the shank / thigh** in every wrong repetition |
| Difficult sequence | `occlusion`: lower body hidden for 1.3 s; real pair: wrists leave the image | legs grey/uncertain, reference still drawn as guidance, pose error 1.8 deg. See `outputs/tests/occlusion/occluded_frame.png`, `outputs/demo/difficult_frame.png` |
| Camera tilt | `tilt` (8 deg) with `--rotation global` | landmark error 7.7 % -> **0.6 %**, estimated 8.0 deg |

Videos for each case: `outputs/tests/<case>/aligned_overlay.mp4` and `ablation_comparison.mp4`. In `set10` a rep-by-rep summary is in `outputs/tests/set10/reps.csv` / `reps.png`. (In the linear-scaling baseline each repetition is stretched to the template length; it is hard to beat when a repetition is only uniformly slower, DTW wins as soon as the speed changes inside a repetition, see `speed`.)

**Note on the test scripts:** `evaluate.py`, `compare_pose.py` and `procrustes_demo.py` were run with the library default `proportions='adapt'` (they call `analyze()` directly). The command line and the web page now default to `--proportions none` (one scale for the whole body). The numbers in the test tables below (incl. the landmark errors) therefore belong to the `adapt` setting; they differ from the `none` setting by a few tenths of a percent (real pair: 7.5 % vs 7.4 %). The angle-based numbers (DTW, pose error, which limbs are red) are the same in both settings.

### 5.1 Which pose estimator? (`compare_pose.py`)
Same test videos, same pipeline, only the estimator changes. Pose error = joint-angle difference between the matched and the true reference frame, always measured in one common space (MediaPipe 3D angles); "-" = no ground truth (two real people).

| Case | Estimator | Missing landmarks % | Pose error DTW (deg) | Landmark error % | Reps found |
|---|---|---|---|---|---|
| speed | mediapipe | 9.0 | 0.7 | 0.57 | 1 |
| speed | yolo | 0.0 | 60.7 | 17.93 | 1 |
| speed | fusion | 0.0 | 0.8 | 0.57 | 1 |
| scale_shift | mediapipe | 6.3 | 0.4 | 0.32 | 1 |
| scale_shift | yolo | 0.1 | 59.1 | 15.94 | 1 |
| scale_shift | fusion | 0.0 | 0.4 | 0.91 | 1 |
| combined | mediapipe | 8.1 | 0.7 | 0.59 | 1 |
| combined | yolo | 0.0 | 60.7 | 17.65 | 1 |
| combined | fusion | 0.0 | 0.8 | 1.05 | 1 |
| occlusion | mediapipe | 14.2 | 1.8 | 0.96 | 1 |
| occlusion | yolo | 6.1 | 60.7 | 18.13 | 1 |
| occlusion | fusion | 6.7 | 3.6 | 1.52 | 1 |
| tilt | mediapipe | 8.5 | 1.0 | 7.73 | 1 |
| tilt | yolo | 0.0 | 60.7 | 17.22 | 1 |
| tilt | fusion | 0.0 | 1.2 | 7.86 | 1 |
| set10 | mediapipe | 6.9 | 0.7 | 1.26 | 10 |
| set10 | yolo | 0.3 | 58.5 | 16.06 | 10 |
| set10 | fusion | 0.3 | 0.7 | 1.59 | 10 |
| real_pair | mediapipe | 0.2 | - | 7.52 | 1 |
| real_pair | yolo | 0.0 | - | 17.35 | 1 |
| real_pair | fusion | 0.0 | - | 7.29 | 1 |

* **Fusion finds more landmarks** (missing landmarks 14.2% -> 6.7% in the occlusion video), but after the feature fix below (5.4) MediaPipe alone is as good or better for the alignment (pose error 0.65 vs 0.78 deg on `speed`, 1.8 vs 3.6 deg on `occlusion`; real pair 15.5 vs 15.8 deg). Fusion costs about 3-4x the time and needs PyTorch, so MediaPipe stays the default.
* **YOLOv8n-pose alone is not good enough here:** in the reference video its standing knee angle jitters by 10-15 deg, so the repetition detector finds a second, spurious repetition and picks the wrong template (all YOLO rows ~60 deg; its landmark error 15-18% comes from the same wrong template). It finds more landmarks (0-6% missing) but is less stable frame to frame. This is reported as it is; with a bigger YOLO model or more smoothing it may improve (not tested).

### 5.2 Why DTW and why these features? (`temporal_experiment.py`)
Mean joint-angle error (deg) against ground truth, per test video (MediaPipe landmarks, same repetition windows):

| Method | speed | scale_shift | combined | occlusion | tilt | set10 | mean |
|---|---|---|---|---|---|---|---|
| equal frame index | 42.5 | 2.4 | 42.3 | 42.3 | 42.5 | 23.4 | **32.6** |
| linear (start/end) | 12.7 | 1.2 | 12.7 | 13.1 | 13.1 | 3.2 | **9.4** |
| key poses (onset-bottom-end) | 4.3 | 1.1 | 4.5 | 5.1 | 4.5 | 1.5 | **3.5** |
| DTW knee only | 0.9 | 1.0 | 1.1 | 1.7 | 1.0 | 1.0 | **1.1** |
| DTW knee+hip+trunk | 0.8 | 0.6 | 0.7 | 1.7 | 1.1 | 0.8 | **0.9** |
| DTW 5 angles, unweighted | 0.7 | 0.6 | 0.6 | 2.2 | 0.8 | 0.7 | **0.9** |
| DTW 5 angles, weighted (ours) | 0.7 | 0.4 | 0.7 | 1.8 | 1.0 | 0.7 | **0.9** |
| DTW raw landmark coordinates | 29.8 | 6.0 | 31.3 | 28.7 | 31.3 | 17.7 | **24.1** |

![temporal methods](outputs/tests/temporal_methods.png)

* DTW is **~10x better than linear scaling** (9.4 -> 0.9 deg) and ~4x better than aligning only onset/bottom/end (3.5 deg); equal frame index fails as soon as the speeds differ.
* Raw landmark coordinates are **not** a good DTW feature (24.1 deg): they mix the body's position and size with the movement; joint angles are invariant to both.
* Among angle features the differences are small (knee only 1.1, all five 0.9), and the feature **weights make no measurable difference** here. The test videos come from one person, so they cannot show how much the extra angles help with different bodies; the weights are kept as a design choice, not as a proven gain.

### 5.3 Why one consistent transform and not a per-frame Procrustes fit? (`procrustes_demo.py`)
`scipy.linalg.orthogonal_procrustes` is used (optionally, `--rotation global`) to estimate ONE rotation for the whole video. The classic alternative, a Procrustes fit in every frame, was tested on a user skeleton with a deliberate error: the upper body leans 25 deg further forward in all frames.

| | ours (one scale + shift) | per-frame Procrustes |
|---|---|---|
| trunk difference shown (true: 25 deg) | **25.1 deg** | 10.4 deg |
| leg difference shown (true: 0 deg) | **0.0 deg** | 14.9 deg |
| leg segments falsely flagged red | **0%** | 49% |
| mean joint distance after alignment | 9.7% of height | **5.0%** |
| real pair, mean joint distance | 7.36% | **6.27%** |

Per-frame Procrustes gets the joints closer, but only because it **rotates away** a real error and spreads it over the legs; for a feedback tool a smaller distance is the wrong goal. Side effect of our choice: the height-based scale (0.754 vs true 0.8 here) is biased when the posture differs a lot, which is a limitation.
![procrustes demo](outputs/tests/procrustes_demo.png)

### 5.4 Bug fix: missing arm landmarks erased the leg movement

With a deliberately wrong leg technique (`data/videos/lWQZKhnkTEY.mp4`: knees far forward, heels up, very deep; last repetition done correctly) the program first reported the arms as the weakest limbs and found only 3 of the 5 squats. The cause was in `features.feature_matrix`: when ONE joint angle was missing in a frame (here the elbow, because the hands leave the image at the bottom of the squat), the whole row was replaced by interpolation, so the knee and hip angles of exactly the deepest frames were overwritten by standing values (knee 156 deg instead of 58 deg at t = 2 s). Now every angle is interpolated on its own, and a joint angle uses the visible side when the other side is hidden.

| `lWQZKhnkTEY.mp4` vs reference | before the fix | after the fix |
|---|---|---|
| squats found (true: 5) | 3 | **5** |
| deepest knee angle, wrong repetitions | 72 / 120 / 84 deg | **54 / 45 / 72 / 52 deg** (true: very deep) |
| weakest limb, wrong repetitions | thigh, upper arm, forearm | **shank, shank, thigh, shank** |
| weakest limb, correct last repetition | forearm | forearm (legs 63-100 %) |

The same fix also improves the controlled tests (DTW pose error, mean over 6 videos: 1.7 -> 0.9 deg), so all numbers in section 5 were produced again after the fix.

#### Camera view check

The brief asks for similar camera viewpoints, because a 2D alignment cannot remove an arbitrary change of view. The program therefore
estimates the view of each video (angle between the shoulder/hip line and the image plane from the 3D landmarks: 0 deg = front, 90 deg = side)
and reports it in `metrics.json` (`view`). If the two views differ by 30 deg or more, the log, the video ("VIEW MISMATCH") and the web
result page show a warning that the differences shown may come from the camera angle and not from the movement. Film yourself from the
same side as the reference. A reference seen from the side compared with a frontal video is the "changed camera view" difficult case.

## Limitations
* **Robustness measures (added after testing with a YouTube Shorts video):** in a side view the far leg is often hidden, so the joint angles use whichever leg is visible when the strict (both legs) version leaves most frames undefined; if fewer than 60% of the frames have one reliable leg, the confidence threshold is relaxed (0.5 -> 0.3 -> 0.15) and landmarks slightly outside the picture are accepted; in fusion mode YOLO landmarks fill frames where MediaPipe has no complete leg; a video that still cannot be analysed gives an error with the share of hips/knees/ankles found. The facing direction is detected automatically (knees in front of hips in the deep part of the squat) and the reference is mirrored when it differs.
* **Camera:** one person, fixed camera, whole body in the image. 2D landmarks cannot remove a **viewpoint** difference (side vs three-quarter view); the overlay then shows differences that are not movement errors. Videos with cuts or zooms between repetitions are not supported.
* **Repetitions:** a movement counts when the knee angle drops by at least `--min-drop` degrees; very shallow squats need a lower value. Repetitions are matched to ONE template repetition of the reference, they are not matched repetition-to-repetition.
* **Proportions:** by default NOTHING is adapted per body part (one scale for the whole skeleton). The optional `--proportions adapt` adapts only trunk, thigh and shank lengths (measured in standing frames); arm length and widths use the height scale. Verified on a controlled skeleton, on the real pair the effect is small because the two people are built alike.
* Wrists/hands disappear when they leave the image; hidden limbs are only marked uncertain.
* DTW is ambiguous where the pose hardly changes (bottom of the squat): the matched *frame number* can be off by up to ~15 frames there while the matched *pose* is almost identical (hence the pose-error metric).
* YouTube download uses yt-dlp. It could not be run in the development sandbox (no access to YouTube) but was used on the students' Windows computers. Respect the creators' rights, use the videos as course material only.

## 6. What was implemented, existing code, AI use and team contributions

**Implemented in this project (`squat_align/`, `run.py`, `app.py`, `webui/`, `make_test_cases.py`, `evaluate.py`):** landmark cleaning, angle features, repetition segmentation and template choice, playback frame map, anchor/scale/rotation transform (and the optional proportion adaptation), difference logic, per-repetition statistics and quality checks, drawing, sidebar, metrics, link handling, web interface, test generator.

**Existing libraries (no borrowed repository code):** MediaPipe Pose and YOLOv8-pose / Ultralytics (models + inference), `tslearn.metrics.dtw_path`, `scipy.linalg.orthogonal_procrustes`, `scipy.signal` (`savgol_filter`, `find_peaks`), yt-dlp (download), OpenCV (video I/O, drawing, `addWeighted` for the halos), NumPy, matplotlib, Flask.

**Generative AI:** Claude (Anthropic) was used as a coding assistant. Following our requirements from the project brief, it wrote and revised the source code, the test-case generator, the web interface and the README text, and ran the evaluation scripts. We decided on the movement (squat), the approach and the requirements, chose the videos, ran and checked the program on our own computers, and reviewed the results. All numbers in this README and in the report come from running the included scripts (`evaluate.py`, `run.py`).

**Division of work (generative AI and the two students):**

| Claude (Anthropic, generative AI) | Birce Oğuz | Meryem Dinç |
|---|---|---|
| Wrote and revised the source code (`squat_align/`, `run.py`, `app.py`, `webui/`) from our requirements | Chose the movement (squat) and the approach; set the requirements from the project brief | Selected the reference, user and test videos and filled in the sources (section 7) |
| Wrote the test-case generator and the evaluation scripts (`make_test_cases.py`, `evaluate.py`, `compare_pose.py`, `temporal_experiment.py`, `procrustes_demo.py`) | Installed and ran the program and the web interface on Windows; checked the setup commands | Ran the correct / wrong-leg comparisons (MediaPipe and fusion) and collected the results |
| Ran the evaluation and produced the numbers in this README | Found that the leg error was not shown with the wrong-leg video and asked for the fix | Checked the results against the brief's four test cases (speed, position/scale, deliberate difference, difficult frame) |
| Drafted this README, the project report and the demo script | Reviewed the README and the report; demonstration, first half (pipeline, pose estimation, temporal alignment) | Filled in and checked the project report; demonstration, second half (spatial alignment, differences, evidence, limitation) |

## 7. Sources and credits

All videos were accessed on 19 December 2026. They belong to their creators and are used here only as course material. (Videos downloaded with `run.py` or the web interface are also logged in `data/videos/sources.csv`.)

1. Reference video (`data/videos/ceacf42d27dc.mp4`): Ayşegül Demirsoy, "Doğru Squat Nasıl Yapılır ? Haftanın Hareketi", https://www.youtube.com/watch?v=EI2kwv_jmMY.
2. User video used in the demo (`data/videos/6a098baef63d.mp4`): @çizmasyon, "Doğru Squat Nasıl Yapılır #youtubeshorts", https://www.youtube.com/shorts/3h0nWdpCduc.
3. Deliberately wrong leg technique (`data/videos/lWQZKhnkTEY.mp4`): @drshubhangiphysio, "Avoid SQUAT Mistakes #shorts", https://www.youtube.com/shorts/lWQZKhnkTEY.
4. MediaPipe Pose Landmarker, Google - https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker (accessed 19 Dec 2026).
5. Ultralytics YOLOv8 pose - https://docs.ultralytics.com/tasks/pose/ (accessed 19 Dec 2026).
6. tslearn, Dynamic Time Warping - https://tslearn.readthedocs.io/en/stable/user_guide/dtw.html (accessed 19 Dec 2026).
7. SciPy `orthogonal_procrustes` - https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.orthogonal_procrustes.html (accessed 19 Dec 2026).
8. OpenCV, Adding (blending) two images - https://docs.opencv.org/4.x/d5/dc4/tutorial_adding_images.html (accessed 19 Dec 2026).

## 8. Folder structure

```
run.py  app.py  webui/index.html  make_test_cases.py  evaluate.py  compare_pose.py  temporal_experiment.py  procrustes_demo.py  run_demo.bat/.sh  requirements.txt
squat_align/   pose.py features.py temporal.py spatial.py render.py pipeline.py source.py
data/videos/   input videos (+ sources.csv for downloads)    data/test_cases/   generated test videos + truth.json
outputs/demo/  main result          outputs/tests/   results of every test case (results.csv / results.json)
```
