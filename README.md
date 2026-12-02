# Face Attendance (entrance-cam prototype)

A working, self-hosted face-attendance system built for ~100 enrolled employees
with up to ~20 present at once. Designed for robustness to **running, bowed
heads and tilted chins** by tracking people and only recognizing *good* frames,
instead of trusting a single image.

```
        camera frame
             │
   ┌─────────▼──────────┐   SCRFD detector
   │  detect faces      │
   └─────────┬──────────┘
   ┌─────────▼──────────┐   ByteTrack: stable track ID through blur/occlusion
   │  track people      │
   └─────────┬──────────┘
   ┌─────────▼──────────┐   drop frames: small / blurry / bad pose
   │  quality gate      │
   └─────────┬──────────┘
   ┌─────────▼──────────┐   ArcFace R100 (buffalo_l)
   │  embed + match     │   median of N good frames -> 1 solid identity
   └─────────┬──────────┘
   ┌─────────▼──────────┐
   │  log presence      │   employee, camera, zone, enter/exit, duration, x/y
   └────────────────────┘
```

## Why it handles the hard cases

| Situation | What happens |
|---|---|
| Person **running** (motion blur) | Blur gate drops the bad frames; the tracker keeps the person's ID until a sharp frame arrives. |
| **Head bowed** / chin down | Pose gate (`max_pitch`) skips those frames; once the person looks up, they get recognized. |
| **Chin tilted** / turned away | `max_roll` / `max_yaw` skip them; multi-angle enrolment gives a better match on the usable frames. |
| Brief occlusion | ByteTrack `track_buffer` keeps the ID alive for a few seconds. |
| Re-entering frame | New track, new event; same employee, durations summed in the report. |

The recognition happens on the **median of several good embeddings** per track, so
one weird frame cannot flip an identity.

## Requirements

- Python 3.10–3.12, Windows/Linux
- Optional GPU: any CUDA-capable card. A 4 GB RTX 3050 runs one stream fine.
- A webcam or an RTSP/HTTP camera URL.

## Install

The verified installation is on `D:\face-attendance` and uses CUDA runtime
DLLs from pip; no system-wide CUDA toolkit is required:

```powershell
cd D:\face-attendance
D:\face-attendance\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Set pip's cache before installing large packages so downloads stay off C::

```powershell
D:\face-attendance\.venv\Scripts\python.exe -m pip config set global.cache-dir D:\pip-cache
```

Only `onnxruntime-gpu` should be installed. `insightface` may request the CPU
package as a dependency, so the pinned environment deliberately keeps the GPU
package last. The code registers the pip-installed NVIDIA DLL directories and
probes a real CUDA session; it prints `GPU (CUDA)` only when CUDA actually works.

First run downloads the `buffalo_l` models into `D:\insightface` (the legacy
`C:\Users\HP\.insightface` path is a junction to that D: directory).

> On Windows, if `pip install insightface` tries to compile, install
> **Visual Studio Build Tools → "Desktop development with C++"** first, or use
> Python 3.10/3.11 where prebuilt wheels are more common.

## Usage

### 1. Enrol employees (4–6 photos each, varied angle + lighting)

```powershell
python enroll.py --name "Ayesha Khan" --role "Engineer" --dept "R&D" --images a1.jpg a2.jpg a3.jpg a4.jpg
python enroll.py --name "Bilal Ahmed" --role "Manager"  --dept "Ops"  --camera --shots 5
python enroll.py --list
```

Enrolment is where accuracy is won: **front, slight left, slight right, with and
without glasses, two lighting conditions.**

### 2. Run the entrance camera

```powershell
python run.py                # preview window, press q to quit
python run.py --no-display   # headless on a fixed entrance box
```

Green box = recognized (name + role + score). Orange = track not yet confirmed.
Every confirmed person opens an event with `enter_ts`; when they leave the frame
for `lost_after_seconds`, the event closes with `exit_ts` and `duration_s`.

### 3. Daily report (who, when, how long, which zone)

```powershell
python report.py
python report.py --date 2026-12-02
```

## Configuration (`config.yaml`)

| Key | Meaning | Tune when… |
|---|---|---|
| `recognition.sim_threshold` | cosine cut-off (0.45 default) | wrong person accepted → raise; people rejected → lower |
| `recognition.margin` | best must beat 2nd best | strangers match someone → raise |
| `recognition.min_good_frames` | good frames before trusting a track | raise for fewer false IDs |
| `quality.max_yaw/pitch/roll` | allowed head angles | more coverage vs. more bad matches |
| `quality.min_blur_var` | sharpness floor | raise if running people false-match |
| `quality.min_face_px` | smallest usable face | raise for CPU savings |
| `tracking.lost_after_seconds` | when an event closes | raise if people stop/linger |

### Adding cameras later (multi-zone)

Everything is already keyed by `camera_id` + `zone`. To add a camera:

1. Copy `config.yaml` → `camera2.yaml`, set `camera.source` and `camera.camera_id: "lab"`.
2. Run `python run.py --config camera2.yaml` (separate process or second machine).
3. `report.py` merges both because events share the database.

For true floor-plan coordinates, add a homography step in `_zone_for`/event
position (the `x, y` columns are already there, normalised 0..1 today).

## Files

```
config.yaml        camera + model + quality + zone settings
enroll.py          enrol from images / webcam, or --list
run.py             live attendance loop
report.py          daily summary (first/last seen, total time, zones)
app/db.py          SQLite schema + gallery (averaged embeddings) + events
app/quality.py     pose/blur/size gate
app/recognize.py   InsightFace wrapper (SCRFD + ArcFace R100)
app/enrollment.py  image/webcam enrolment logic
app/pipeline.py    detect → track → gate → recognise → log
```

## Limits — read before deploying

- **Face never visible** (back turned the whole time) cannot be verified by any
  face system. Add a badge/PIN fallback for those people.
- **Spoofing** (holding up a phone photo) is not stopped here. For attendance,
  add a **liveness / anti-spoof** model (InsightFace 2.0 RGB-liveness addon, or
  Silent-FAS) before trusting a check-in.
- Pose gate uses 5-point heuristics; for production angles swap in a 6D pose
  model (6DRepNet / WHENet) in `app/quality.py`.
- `buffalo_l` weights are licensed **non-commercial research**. Internal,
  non-revenue use is the common grey area; if this institute is a commercial
  entity, swap in a commercially-licensed model (e.g. `AuraFace`, Apache-2.0) —
  keep the same `Recognizer` interface and 512-d embeddings.
- **Privacy/consent**: this stores biometric embeddings. Inform staff, get
  written consent, restrict database access, and set a retention period. Store
  embeddings, not photos.
