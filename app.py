"""Web interface for the squat alignment project.
    python app.py            ->  open http://127.0.0.1:5000
Everything the command line does is available: files, YouTube links, recording with the camera, all options,
the results (videos, tables, figures) and the test evidence."""
import csv
import datetime
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
import uuid

import cv2
from flask import Flask, abort, jsonify, request, send_from_directory

from squat_align import pipeline as pl
from squat_align.features import PoseQualityError
from squat_align.ffmpeg_util import find_ffmpeg
from squat_align.source import resolve

ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(ROOT, "data", "uploads")
RUNS = os.path.join(ROOT, "outputs", "web")
TESTS = os.path.join(ROOT, "outputs", "tests")
os.makedirs(UPLOADS, exist_ok=True)
os.makedirs(RUNS, exist_ok=True)

app = Flask(__name__, static_folder="webui", static_url_path="")


# Browsers reject NaN / Infinity in JSON. Missing measurements (e.g. a hidden arm) are NaN in the
# metrics, so every response is cleaned: NaN / inf -> null.
import json as _json, math as _math
from flask.json.provider import DefaultJSONProvider


def _clean(o):
    if isinstance(o, float):
        return o if _math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    try:
        import numpy as _np
        if isinstance(o, _np.generic):
            return _clean(o.item())
        if isinstance(o, _np.ndarray):
            return _clean(o.tolist())
    except Exception:
        pass
    return o


class _SafeJSON(DefaultJSONProvider):
    def dumps(self, obj, **kw):
        kw["allow_nan"] = False
        return super().dumps(_clean(obj), **kw)


app.json = _SafeJSON(app)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024        # 1 GB
JOBS, LOCK = {}, threading.Lock()


# ----------------------------------------------------------------------------- videos
def probe(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return dict(fps=fps, frames=n, width=w, height=h, duration=n / fps if fps else 0)


def to_mp4(src, dst):
    """Browser recordings (webm) and phone videos (mov) -> H.264 mp4 without sound, 30 fps max. Needs ffmpeg."""
    ff = find_ffmpeg()
    if not ff:
        return False
    r = subprocess.run([ff, "-nostdin", "-y", "-loglevel", "error", "-i", src, "-an", "-vf", "fps=30", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=900)
    return r.returncode == 0 and os.path.exists(dst)


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def video_payload(path, title=None):
    info = probe(path)
    if info["frames"] <= 0 or info["width"] <= 0:                  # webm from MediaRecorder has no frame count
        n = 0
        cap = cv2.VideoCapture(path)
        while cap.grab():
            n += 1
        cap.release()
        info["frames"] = n
        info["duration"] = n / info["fps"]
    return dict(path=rel(path), url="/files/" + rel(path), title=title or os.path.basename(path), **info)


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f:
        return jsonify(error="no file"), 400
    ext = os.path.splitext(f.filename or "")[1].lower() or ".webm"
    raw = os.path.join(UPLOADS, uuid.uuid4().hex[:10] + ext)
    f.save(raw)
    path = raw
    if ext not in (".mp4",) or request.form.get("normalise") == "1":
        dst = os.path.splitext(raw)[0] + "_c.mp4"
        if to_mp4(raw, dst):
            path = dst
        elif ext in (".webm", ".mkv"):
            return jsonify(error="This format needs ffmpeg (pip install imageio-ffmpeg, then restart) - or upload an .mp4 file."), 400
    try:
        return jsonify(video_payload(path, f.filename))
    except Exception as e:
        return jsonify(error=str(e)), 400


@app.post("/api/youtube")
def youtube():
    url = (request.json or {}).get("url", "").strip()
    if not url.lower().startswith(("http://", "https://")):
        return jsonify(error="Paste a full link (https://...)"), 400
    try:
        path = resolve(url, os.path.join(ROOT, "data", "videos"), log=lambda *_: None)
        title = os.path.basename(path)
        try:
            with open(os.path.join(ROOT, "data", "videos", "sources.csv"), encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row["file"] == os.path.basename(path):
                        title = f"{row['title']} ({row['uploader']})"
        except OSError:
            pass
        return jsonify(video_payload(path, title))
    except SystemExit as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        import re
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e))
        return jsonify(error=f"Download failed: {msg[:400]}"), 400


@app.get("/api/library")
def library():
    """Videos already in data/videos (the reference + demo user video that ship with the project)."""
    out = []
    d = os.path.join(ROOT, "data", "videos")
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if n.lower().endswith(".mp4"):
            try:
                out.append(video_payload(os.path.join(d, n)))
            except Exception:
                pass
    return jsonify(out)


@app.get("/files/<path:p>")
def files(p):
    full = os.path.abspath(os.path.join(ROOT, p))
    if not full.startswith(ROOT) or not os.path.isfile(full):
        abort(404)
    return send_from_directory(os.path.dirname(full), os.path.basename(full), conditional=True)


# ----------------------------------------------------------------------------- jobs
def frames_window(spec, fps):
    a, b = spec.get("start"), spec.get("end")
    if a in (None, "") and b in (None, ""):
        return None
    a = float(a or 0)
    b = float(b) if b not in (None, "") else 1e9
    return int(a * fps), int(min(b * fps, 10 ** 9))


def work(job_id, body):
    job = JOBS[job_id]
    log = lambda *a: job["log"].append(" ".join(str(x) for x in a))
    try:
        with LOCK:
            o = body.get("options", {})
            ref, usr = body["ref"], body["usr"]
            rp, up = os.path.join(ROOT, ref["path"]), os.path.join(ROOT, usr["path"])
            kw = dict(
                ref_range=frames_window(ref, probe(rp)["fps"]), usr_range=frames_window(usr, probe(up)["fps"]),
                ref_rep=int(o["ref_rep"]) if o.get("ref_rep") else None, split=not o.get("no_split", False),
                drop_deg=float(o.get("min_drop", 12)), pose=o.get("pose", "mediapipe"), mirror=o.get("mirror", "auto"), proportions=o.get("proportions", "none"), arm_weight=float(o.get("arm_weight", 0.3)),
                anchor=o.get("anchor", "ankle"), rotation=o.get("rotation", "none"), band=float(o.get("band", 0.35)),
                cache_dir=os.path.join(ROOT, "cache"))
            out = os.path.join(RUNS, job_id)
            job["stage"] = 1
            a = pl.analyze(rp, up, log=log, **kw)
            job["stage"] = 4
            pl.save_reports(a, out)
            pl.render_videos(a, out, log=log)
            pl.key_frame_png(a, out)
            try:
                pl.difficult_frame_png(a, out)
            except Exception:
                pass
            with open(os.path.join(out, "run.json"), "w") as fh:
                json.dump(dict(id=job_id, when=datetime.datetime.now().isoformat(timespec="seconds"), ref=ref.get("title"), usr=usr.get("title"),
                               ref_path=ref.get("path"), usr_path=usr.get("path"),
                               options=o, ref_window=[ref.get("start"), ref.get("end")], usr_window=[usr.get("start"), usr.get("end")]), fh)
            job["result"] = result_payload(job_id)
            job["status"] = "done"
    except (SystemExit, PoseQualityError) as e:
        job["status"], job["error"] = "error", str(e)
    except Exception as e:
        job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
        log(traceback.format_exc())


def result_payload(run_id):
    d = os.path.join(RUNS, run_id)
    m = json.load(open(os.path.join(d, "metrics.json")))
    meta = json.load(open(os.path.join(d, "run.json"))) if os.path.exists(os.path.join(d, "run.json")) else {}
    u = lambda n: f"/files/outputs/web/{run_id}/{n}" if os.path.exists(os.path.join(d, n)) else None
    return dict(id=run_id, meta=meta, metrics=m,
                video=u("aligned_overlay.mp4"), ablation=u("ablation_comparison.mp4"),
                images={k: u(v) for k, v in dict(temporal="temporal_alignment.png", limbs="limb_differences.png", reps="reps.png",
                                                 key="ablation_keyframe.png", difficult="difficult_frame.png").items()},
                downloads={k: u(v) for k, v in dict(metrics="metrics.json", frames="frame_correspondence.csv", reps="reps.csv").items()})


@app.post("/api/run")
def start():
    body = request.json or {}
    if not body.get("ref") or not body.get("usr"):
        return jsonify(error="Choose a reference video and a user video first."), 400
    job_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]
    JOBS[job_id] = dict(status="running", stage=0, log=[], error=None, result=None, t0=time.time())
    threading.Thread(target=work, args=(job_id, body), daemon=True).start()
    return jsonify(id=job_id)


@app.get("/api/job/<job_id>")
def job(job_id):
    j = JOBS.get(job_id)
    if not j:
        abort(404)
    stage = j["stage"]
    for line in j["log"]:
        for s in "1234":
            if line.startswith(s + "/4"):
                stage = max(stage, int(s))
    return jsonify(status=j["status"], stage=stage, log=j["log"][-12:], error=j["error"], result=j["result"], seconds=round(time.time() - j["t0"]))


@app.get("/api/runs")
def runs():
    out = []
    for n in sorted(os.listdir(RUNS), reverse=True):
        if os.path.exists(os.path.join(RUNS, n, "metrics.json")):
            try:
                r = result_payload(n)
                out.append(dict(id=n, meta=r["meta"], reps=len(r["metrics"]["reps"]), match=[x["match_pct"] for x in r["metrics"]["reps"]]))
            except Exception:
                pass
    return jsonify(out[:30])


@app.get("/api/run/<run_id>")
def one_run(run_id):
    if not os.path.exists(os.path.join(RUNS, run_id, "metrics.json")):
        abort(404)
    return jsonify(result_payload(run_id))


# ----------------------------------------------------------------------------- deleting
import re as _re


def _upload_files(stem):
    """All files that belong to one upload / recording (raw webm + converted mp4)."""
    if not _re.fullmatch(r"[0-9a-f]{10}", stem):
        return []
    return [os.path.join(UPLOADS, n) for n in os.listdir(UPLOADS) if n == stem or n.startswith(stem + ".") or n.startswith(stem + "_c.")]


def _delete_upload(stem):
    n = 0
    for p in _upload_files(stem):
        try:
            os.remove(p)
            n += 1
        except OSError:
            pass
    cache = os.path.join(ROOT, "cache")
    if os.path.isdir(cache):
        for c in os.listdir(cache):
            if c.startswith(stem):
                try:
                    os.remove(os.path.join(cache, c))
                except OSError:
                    pass
    return n


def _stem_of(path):
    """'data/uploads/ab12cd34ef_c.mp4' -> 'ab12cd34ef' (None for videos outside data/uploads)."""
    if not path:
        return None
    p = path.replace("\\", "/")
    if not p.startswith("data/uploads/"):
        return None
    m = _re.match(r"([0-9a-f]{10})", os.path.basename(p))
    return m.group(1) if m else None


@app.delete("/api/run/<run_id>")
def delete_run(run_id):
    """Delete one comparison from the history (its output folder). With ?videos=1 the recorded / uploaded videos
    it used are deleted too - unless another comparison still uses them. Library and YouTube videos are never touched."""
    if not _re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9a-f]{4}", run_id):
        abort(404)
    d = os.path.join(RUNS, run_id)
    if not os.path.isdir(d):
        abort(404)
    stems = set()
    try:
        meta = json.load(open(os.path.join(d, "run.json")))
        stems = {s for s in (_stem_of(meta.get("ref_path")), _stem_of(meta.get("usr_path"))) if s}
    except Exception:
        pass
    shutil.rmtree(d, ignore_errors=True)
    removed = 0
    if request.args.get("videos") == "1":
        for other in os.listdir(RUNS):
            try:
                m = json.load(open(os.path.join(RUNS, other, "run.json")))
            except Exception:
                continue
            stems -= {s for s in (_stem_of(m.get("ref_path")), _stem_of(m.get("usr_path"))) if s}
        for s in stems:
            removed += _delete_upload(s)
    return jsonify(ok=True, videos_removed=removed)


@app.get("/api/uploads")
def list_uploads():
    """Webcam recordings and uploaded files kept in data/uploads (one entry per recording)."""
    seen, out = {}, []
    for n in os.listdir(UPLOADS):
        m = _re.match(r"([0-9a-f]{10})", n)
        if m:
            seen.setdefault(m.group(1), []).append(n)
    for stem, names in seen.items():
        pick = next((n for n in names if n.endswith("_c.mp4")), None) or next((n for n in names if n.endswith(".mp4")), None)
        if not pick:
            continue
        full = os.path.join(UPLOADS, pick)
        try:
            info = probe(full)
        except Exception:
            info = {}
        used = []
        for r in os.listdir(RUNS):
            try:
                mm = json.load(open(os.path.join(RUNS, r, "run.json")))
            except Exception:
                continue
            if stem in (_stem_of(mm.get("ref_path")), _stem_of(mm.get("usr_path"))):
                used.append(r)
        out.append(dict(id=stem, url="/files/" + rel(full), when=datetime.datetime.fromtimestamp(os.path.getmtime(full)).isoformat(timespec="seconds"),
                        size_mb=round(sum(os.path.getsize(os.path.join(UPLOADS, n)) for n in names) / 1e6, 1),
                        duration=info.get("duration"), width=info.get("width"), height=info.get("height"), used_in=len(used)))
    return jsonify(sorted(out, key=lambda x: x["when"], reverse=True))


@app.delete("/api/upload/<stem>")
def delete_upload(stem):
    if not _upload_files(stem):
        abort(404)
    return jsonify(ok=True, files_removed=_delete_upload(stem))


@app.get("/api/evidence")
def evidence():
    def rows(n):
        p = os.path.join(TESTS, n)
        return list(csv.DictReader(open(p))) if os.path.exists(p) else []
    pj = os.path.join(TESTS, "procrustes_demo.json")
    rj = os.path.join(TESTS, "results.json")
    u = lambda n: f"/files/outputs/tests/{n}" if os.path.exists(os.path.join(TESTS, n)) else None
    return jsonify(results=rows("results.csv"), backends=rows("pose_backends.csv"), temporal=rows("temporal_methods.csv"),
                   procrustes=json.load(open(pj)) if os.path.exists(pj) else None,
                   proportion=json.load(open(rj)).get("proportion_test") if os.path.exists(rj) else None,
                   images=dict(temporal=u("temporal_methods.png"), procrustes=u("procrustes_demo.png")))


@app.get("/")
def index():
    return send_from_directory(os.path.join(ROOT, "webui"), "index.html")


if __name__ == "__main__":
    import webbrowser
    port = int(os.environ.get("PORT", 5000))
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    app.run(host="127.0.0.1", port=port, threaded=True)
