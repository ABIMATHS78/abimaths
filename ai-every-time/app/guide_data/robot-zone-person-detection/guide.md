## Introduction to Camera-Based Zone Monitoring

A robot cell on an assembly line has a fence, a door with an interlock, a light curtain at the loading station and a safety controller that stops the robot when any of them trips. That system is certified, tested and boring, which is exactly how safety should be. Yet line supervisors still ask a fair question: how often do people walk up to the edge of the cell, lean over the conveyor or step into the yellow-hatched area while the robot is in automatic mode? Nobody really knows, because the safety devices only react. They do not keep a record of near misses.

A camera and a person detector can answer that question. You draw the danger area on the floor image as a polygon, a YOLO model finds every person in each frame, a tracker gives each person an ID, and a few lines of Python decide when a person's feet have entered the area. The script writes a log entry, switches on an amber beacon and sends the line supervisor a message. Over weeks, the log shows where people cross, when, and why, so the team can improve the layout one small step at a time.

This guide builds that monitor carefully, in the kaizen spirit: start small, measure honestly, improve a little every day. It is a **supplementary** monitor. It never replaces certified safety devices, and it never stops the robot. The first section explains why, in plain words, before any code.

### Target Audience and Prerequisites

This guide is for automation engineers, maintenance technicians, safety coordinators and students who know basic Python and want to try computer vision on a real shop floor problem. You need:

* Python 3.10 or newer on a PC with a webcam, an IP camera or a few recorded video clips
* Basic comfort with the command line and a code editor
* Permission from your site's safety lead and your manager before you mount a camera near a robot cell
* An NVIDIA GPU helps but is not required: the nano model runs fast enough for this job on a modern laptop CPU

### What You Will Build

By the end you will have a folder with six small Python files:

* `draw_zone.py` to click the zone corners on a frame
* `zone.py` to test whether a foot point is inside the zone
* `tracker_state.py` to turn noisy frame-by-frame results into clean ENTER and EXIT events
* `alerts.py` to log, light a beacon and message the supervisor
* `monitor.py` to tie it all together
* `evaluate.py` to measure misses and false alarms on recorded footage

## Safety First: What This Monitor Must Never Be

### Functional Safety in Plain Words

**Functional safety** means a safety function, such as "stop the robot when the door opens", works correctly every single time it is needed, including when parts fail. Industrial safety devices reach this through design rules from standards such as ISO 13849-1 (performance levels) and IEC 62061 (safety integrity levels), redundant channels, self-monitoring, known reaction times and formal validation. Robot cells are designed to the ISO 10218 series, whose second part covers integrating robot applications and cells (current edition 2025), and safeguard positions are calculated with stopping times and approach speeds.

A Python script with an open-source detector has none of this. The model can miss a person who is crouching, half hidden or wearing an unusual colour. The PC can freeze, update itself or lose the camera. Nobody has measured a guaranteed reaction time. That is fine for counting and warning. It is not acceptable for protecting a life.

### The Three Rules

1. **Never** connect this script to the robot's safety circuit, emergency stop chain or safety controller, and never use it to stop, slow or restart the robot.
2. **Never** remove, bypass or relax a certified safety device because "the camera is watching".
3. **Always** describe it to the team as a near-miss counter and early warning, and keep that wording on the beacon label and in the procedure.

If your site wants a camera-based safety function, buy a certified safety-rated system and let a qualified integrator design and validate it. This guide stays on the supplementary side of that line.

## Step 1: Choose and Place the Camera

Good placement does more for accuracy than any model setting. The camera view of the cell should show the whole zone, its edges and the walkways that lead to it. A top-down or steep angled view makes feet easy to see and keeps people from hiding behind each other.

### Placement Checklist

* Mount high, looking down at 45 to 90 degrees, so the whole zone and two metres around it are in view
* Keep the robot arm from covering the zone boundary for long stretches of its cycle
* Avoid pointing at windows, welding flashes or shiny floor patches that cause glare
* Fix the mount rigidly: if the camera moves, the polygon no longer matches the floor
* Use at least 1280 x 720 at 15 frames per second, with a fixed focus and fixed exposure if possible
* Label the camera so workers know what it does and who to ask

### Fixing the Mount Is a Safety Task Too

Mounting anything near a robot cell needs the cell to be locked out by an authorised person, following your site's lockout and permit rules. Plan the work for a scheduled stop.

## Step 2: Set Up the Project

Create a folder and a virtual environment, then install Ultralytics. It pulls in PyTorch and OpenCV for you.

```bash
mkdir zone-monitor && cd zone-monitor
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install ultralytics
python -c "import ultralytics, cv2; print(ultralytics.__version__, cv2.__version__)"
```

At the time of writing (December 2026), PyPI lists ultralytics 8.4.262, and its default example model is `yolo26n.pt`, the nano size of YOLO26. Names change between releases, so check the Ultralytics documentation for the current model list before you start. The weights download automatically the first time you load them.

### A Word on the Licence

Ultralytics publishes the library and models under **AGPL-3.0** and also sells an enterprise licence. AGPL-3.0 has conditions about sharing source code when you distribute software or offer it over a network, and companies read those conditions differently. For a learning project on your own laptop this rarely matters. For anything running in a factory, ask your legal or IT team before deployment and read the terms at the official [Ultralytics licence page](https://www.ultralytics.com/license).

## Step 3: Record Test Footage First

Never tune a monitor on the live feed. Record clips you can replay, label and compare. With an IP camera, `ffmpeg` can save ten minutes of the stream without re-encoding:

```bash
ffmpeg -rtsp_transport tcp -i "rtsp://CAMERA_IP/stream1" -t 600 -c copy day1_am.mp4
```

Ask colleagues to help with a short, planned test while the cell is **stopped and locked out**: walk to the boundary, step over it, crouch near a fixture, push a trolley through, walk in pairs. Record morning and afternoon light. Keep the clips on a company drive with restricted access.

## Step 4: Run Person Detection on a Test Video

Before writing logic, see what the model sees. COCO class 0 is "person", so `classes=[0]` ignores everything else.

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
print(model.names[0])            # person

results = model.predict("day1_am.mp4", classes=[0], conf=0.35,
                        save=True, stream=True, verbose=False)
for i, r in enumerate(results):
    if i % 15 == 0:
        print(f"frame {i}: {len(r.boxes)} person(s)")
```

The annotated video lands in a `runs/` folder. Watch it at full screen and write down every moment a person is missed or a box appears on a jacket hanging on a hook. Those notes are your first kaizen log entries.

The same test works from the command line:

```bash
yolo predict model=yolo26n.pt source=day1_am.mp4 classes=0 conf=0.35
```

### Choosing a Confidence Threshold

A lower threshold catches more people but adds false boxes. For a warning system, missing a person is worse than an extra alert, so start around 0.3 to 0.35 and tune it later with the measurements in Step 9.

## Step 5: Draw the Zone Polygon

The zone is a list of corners in image pixels, drawn on the floor where the hatched area is. Save this as `draw_zone.py`:

```python
import json
import sys

import cv2
import numpy as np

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
cap = cv2.VideoCapture(VIDEO)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit(f"Could not read a frame from {VIDEO}")

points = []


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])            # left click adds a corner
    elif event == cv2.EVENT_RBUTTONDOWN and points:
        points.pop()                     # right click removes the last one


cv2.namedWindow("draw zone")
cv2.setMouseCallback("draw zone", on_click)
while True:
    view = frame.copy()
    for p in points:
        cv2.circle(view, tuple(p), 5, (0, 200, 255), -1)
    if len(points) > 1:
        cv2.polylines(view, [np.array(points, np.int32)], len(points) > 2, (0, 200, 255), 2)
    cv2.imshow("draw zone", view)
    key = cv2.waitKey(30) & 0xFF
    if key == ord("s") and len(points) >= 3:
        h, w = frame.shape[:2]
        with open("zone.json", "w") as f:
            json.dump({"image_size": [w, h], "points": points}, f, indent=2)
        cv2.imwrite("zone_check.png", view)
        print(f"Saved {len(points)} corners to zone.json")
        break
    if key == ord("q"):
        break
cv2.destroyAllWindows()
```

Run `python draw_zone.py day1_am.mp4`, click the corners in order around the zone, then press `s`. Check `zone_check.png` to confirm the outline follows the floor markings.

### Where to Draw the Line

Draw the polygon a little outside the hatched area, at the point where you would like a person to be warned. This is a warning line, not a safeguarding distance: real safeguard positions come from stopping-time calculations under ISO 13855 and belong to the certified system.

## Step 6: Test the Foot Point Against the Zone

A person's head can lean over the boundary while their feet stay outside, and the camera angle makes heads appear further from the floor than they are. The **foot point**, the bottom centre of the detection box, sits on the floor, so test that point against the floor polygon. Save this as `zone.py`:

```python
import json
import cv2
import numpy as np


def load_zone(path="zone.json"):
    with open(path) as f:
        data = json.load(f)
    return np.array(data["points"], dtype=np.int32)


def foot_point(box):
    x1, y1, x2, y2 = box
    return (float((x1 + x2) / 2), float(y2))


def zone_distance(zone, point):
    # positive inside, negative outside, in pixels
    return cv2.pointPolygonTest(zone, point, True)


def is_inside(zone, point, margin_px=0):
    return zone_distance(zone, point) >= -margin_px
```

`cv2.pointPolygonTest` with `True` returns a signed distance in pixels: positive inside, negative outside. The `margin_px` argument widens the zone slightly, which helps when feet are hidden by a trolley and the box bottom stops a little short.

A quick check:

```python
import numpy as np
from zone import foot_point, is_inside

zone = np.array([[400, 300], [900, 300], [950, 650], [350, 650]], dtype=np.int32)
print(is_inside(zone, foot_point((600, 200, 700, 500))))   # True
print(is_inside(zone, foot_point((100, 200, 200, 500))))   # False
```

## Step 7: Add Tracking So Each Person Counts Once

Detection alone answers "is someone inside in this frame?". You want "how many times did someone enter, and who is still inside?". A tracker links boxes across frames and gives each person a stable ID. Ultralytics ships several trackers, including ByteTrack and BoT-SORT. Name one explicitly in `model.track(...)` so an upgrade does not quietly change it, and pass `persist=True` so IDs carry over between calls.

```python
result = model.track(frame, persist=True, classes=[0], conf=0.35,
                     tracker="bytetrack.yaml", verbose=False)[0]
if result.boxes.id is not None:
    ids = result.boxes.id.int().cpu().tolist()
    boxes = result.boxes.xyxy.cpu().numpy()
```

`boxes.id` is `None` when nobody is tracked, so always check it before using it.

## Step 8: Debounce Entries and Exits

Raw results flicker. A box disappears for one frame when someone passes behind a pillar, or a foot point jumps across the line for a single frame. Without smoothing, one walk-in becomes five alerts. The fix is a small state machine per track ID: call it an entry only after several frames in a row inside, and an exit only after many frames in a row outside. Save this as `tracker_state.py`:

```python
import time

IN_FRAMES = 3        # frames in a row inside before we call it an entry
OUT_FRAMES = 15      # frames in a row outside before we call it an exit
LOST_SECONDS = 5.0   # forget a track that has been gone this long


class ZoneTracker:
    def __init__(self):
        self.people = {}   # track id -> state dict

    def update(self, seen, now=None):
        """seen: {track_id: True/False (foot point inside)}. Returns events."""
        now = time.time() if now is None else now
        events = []
        for tid, inside in seen.items():
            p = self.people.setdefault(
                tid, {"in_zone": False, "in_run": 0, "out_run": 0, "last_seen": now}
            )
            p["last_seen"] = now
            if inside:
                p["in_run"] += 1
                p["out_run"] = 0
            else:
                p["out_run"] += 1
                p["in_run"] = 0
            if not p["in_zone"] and p["in_run"] >= IN_FRAMES:
                p["in_zone"] = True
                events.append(("ENTER", tid))
            elif p["in_zone"] and p["out_run"] >= OUT_FRAMES:
                p["in_zone"] = False
                events.append(("EXIT", tid))
        for tid in list(self.people):
            p = self.people[tid]
            if tid in seen:
                continue
            if now - p["last_seen"] > LOST_SECONDS:
                if p["in_zone"]:
                    events.append(("LOST_IN_ZONE", tid))
                del self.people[tid]
        return events

    def occupied(self):
        return any(p["in_zone"] for p in self.people.values())
```

At 15 frames per second, three frames is 0.2 seconds, which removes single-frame jumps without delaying a real alert much. The exit needs a full second outside, so a person standing on the line does not trigger repeated entries.

### People Who Vanish Inside the Zone

A person who disappears while inside, perhaps behind the robot or a fixture, is the most important case. The tracker reports `LOST_IN_ZONE`, and the monitor keeps the beacon on until a supervisor has checked the cell and cleared it. Never let silence mean "all clear".

## Step 9: Send Alerts, Not Stops

Three outputs are enough: a log line for every event, an amber beacon while anyone is inside, and a short message to the line supervisor. Save as `alerts.py`:

```python
import csv
import json
import os
import time
import urllib.request
from datetime import datetime

LOG_PATH = "zone_events.csv"
WEBHOOK_URL = os.environ.get("ZONE_WEBHOOK_URL")   # your chat or paging tool
MIN_GAP_S = 30          # routine messages: at most one per 30 s
_last_sent = 0.0
_beacon_on = None


def log_event(event, track_id, clip="live", video_s=0.0):
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["wall_time", "clip", "time_s", "event", "track_id"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), clip,
                    f"{video_s:.2f}", event, track_id])


def set_beacon(on):
    global _beacon_on
    if on == _beacon_on:
        return                      # only act when the state changes
    _beacon_on = on
    # Replace with your site's approved way to switch an amber beacon,
    # for example an output on a small PLC or an IO module. Never wire
    # this into the robot's safety circuit.
    print("BEACON", "ON" if on else "OFF")


def notify_supervisor(text, urgent=False):
    global _last_sent
    if not WEBHOOK_URL:
        return
    if not urgent and time.time() - _last_sent < MIN_GAP_S:
        return                      # urgent messages are never held back
    body = json.dumps({"text": text}).encode()
    req = urllib.request.Request(WEBHOOK_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5)
        _last_sent = time.time()
    except OSError as err:
        print("notify failed:", err)    # the log and beacon still work
```

Set the webhook address as an environment variable rather than in the code:

```bash
export ZONE_WEBHOOK_URL="https://your-chat-tool/webhook/..."
```

The beacon is a separate amber light with its own label, for example "Zone monitor: person near robot". It must look different from the red and green lights of the safety system so nobody confuses the two.

## Step 10: Put It Together

Save this as `monitor.py`. It reads frames itself, so it can notice when the camera stops sending them.

```python
import sys
import time

import cv2
from ultralytics import YOLO

from alerts import log_event, notify_supervisor, set_beacon
from tracker_state import ZoneTracker
from zone import foot_point, is_inside, load_zone

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
IS_FILE = not SOURCE.startswith(("rtsp://", "http")) and not SOURCE.isdigit()
MARGIN_PX = 20          # a little extra width around the zone
SHOW = True             # False on a headless PC
NO_FRAME_S = 2.0        # raise a fault if frames stop for this long

model = YOLO("yolo26n.pt")
zone = load_zone("zone.json")
tracker = ZoneTracker()
cap = cv2.VideoCapture(int(SOURCE) if SOURCE.isdigit() else SOURCE)
fps = cap.get(cv2.CAP_PROP_FPS) or 15
frame_no = 0
last_frame_time = time.time()
lost_alarm = False       # stays on until a person clears it

while True:
    ok, frame = cap.read()
    if not ok:
        if IS_FILE:
            break                    # end of a recorded clip
        if time.time() - last_frame_time > NO_FRAME_S:
            log_event("CAMERA_FAULT", -1, SOURCE, frame_no / fps)
            notify_supervisor("Zone monitor: no camera frames. Monitor is blind.", urgent=True)
            set_beacon(True)
            break
        time.sleep(0.05)
        continue
    last_frame_time = time.time()
    frame_no += 1
    video_s = frame_no / fps

    result = model.track(frame, persist=True, classes=[0], conf=0.35,
                         tracker="bytetrack.yaml", verbose=False)[0]
    seen = {}
    boxes = result.boxes
    if boxes.id is not None:
        for box, tid in zip(boxes.xyxy.cpu().numpy(), boxes.id.int().cpu().tolist()):
            foot = foot_point(box)
            seen[tid] = is_inside(zone, foot, MARGIN_PX)
            colour = (0, 0, 255) if seen[tid] else (0, 200, 0)
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.circle(frame, (int(foot[0]), int(foot[1])), 6, colour, -1)
            cv2.putText(frame, f"id {tid}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

    now = video_s if IS_FILE else time.time()   # live: real seconds, not frame count
    for event, tid in tracker.update(seen, now=now):
        log_event(event, tid, SOURCE, video_s)
        if event == "ENTER":
            notify_supervisor(f"Person {tid} entered the robot zone at {video_s:.1f} s.")
        if event == "LOST_IN_ZONE":
            lost_alarm = True
            notify_supervisor(f"Person {tid} was lost from view inside the zone. Check the cell.",
                              urgent=True)

    set_beacon(tracker.occupied() or lost_alarm)

    if SHOW:
        cv2.polylines(frame, [zone], True, (0, 200, 255), 2)
        cv2.imshow("zone monitor", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):          # a supervisor has checked the cell
            lost_alarm = False
            log_event("LOST_CLEARED", -1, SOURCE, video_s)

cap.release()
if SHOW:
    cv2.destroyAllWindows()
```

Run it on a recorded clip first:

```bash
python monitor.py day1_am.mp4
```

For a live camera, pass the stream address or `0` for a webcam. Press `q` to quit and `c` after a supervisor has checked the cell following a lost-in-zone alert.

### Add a Heartbeat

A monitor that freezes silently is worse than none, because people start to trust it. Add one line inside the loop, `if frame_no % 15 == 0: open("heartbeat.txt", "w").write(str(time.time()))`, and run this check every minute from a scheduler:

```python
import time

age = time.time() - float(open("heartbeat.txt").read())
if age > 10:
    print(f"Zone monitor stalled {age:.0f} s ago")   # send this to the supervisor too
```

## Step 11: Measure Misses and False Alarms

You cannot improve what you do not measure. Watch your recorded clips and write down every true entry in `labels.csv`:

```text
clip,entry_s,note
day1_am.mp4,12.4,walked in from left
day1_am.mp4,95.0,crouched at fixture
day1_pm.mp4,40.2,hi-vis vest
```

Run the monitor on the same clips, then copy the ENTER rows from `zone_events.csv` into `alerts.csv` (columns `clip,time_s,event,track_id`):

```text
clip,time_s,event,track_id
day1_am.mp4,12.7,ENTER,3
day1_am.mp4,95.4,ENTER,7
day1_am.mp4,301.0,ENTER,12
```

Score them with `evaluate.py`:

```python
import csv
from collections import defaultdict

TOLERANCE_S = 1.0   # an alert within 1 s after the true entry counts as a hit


def read(path, time_col):
    rows = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r["clip"]].append(float(r[time_col]))
    return rows


truth = read("labels.csv", "entry_s")
alerts = read("alerts.csv", "time_s")
total_hours = 2.5   # length of all the footage you scored

hits, misses, false_alarms, delays = 0, 0, 0, []
for clip in set(truth) | set(alerts):
    unused = sorted(alerts.get(clip, []))
    for t in sorted(truth.get(clip, [])):
        match = next((a for a in unused if t - 0.2 <= a <= t + TOLERANCE_S), None)
        if match is None:
            misses += 1
        else:
            hits += 1
            delays.append(match - t)
            unused.remove(match)
    false_alarms += len(unused)

entries = hits + misses
print(f"true entries: {entries}")
print(f"caught: {hits}  missed: {misses}  miss rate: {misses / max(entries, 1):.1%}")
print(f"false alarms: {false_alarms}  per hour: {false_alarms / total_hours:.1f}")
if delays:
    print(f"average delay: {sum(delays) / len(delays):.2f} s, worst: {max(delays):.2f} s")
```

With the sample labels and alerts above, the output reads (the day1_pm entry was missed, and the alert at 301 s matches no real entry):

```text
true entries: 3
caught: 2  missed: 1  miss rate: 33.3%
false alarms: 1  per hour: 0.4
average delay: 0.35 s, worst: 0.40 s
```

### Where Detectors Struggle on the Shop Floor

| Condition | What goes wrong | First thing to try |
|---|---|---|
| Low or changing light | Missed people in dark corners | Add lighting, fix camera exposure |
| Occlusion by robot or racks | Track lost mid-zone | Higher camera, LOST_IN_ZONE alarm |
| Crouching or kneeling | Box shape unusual, low confidence | Lower `conf`, add clips to tests |
| PPE colours and hi-vis | Odd results on some colours | Test every PPE type you use |
| Reflective or wet floors | Mirror images detected as people | Mask reflections, change angle |
| Trolleys and boxes | Feet hidden, foot point too high | Use `margin_px` |

Keep a running table of these numbers per week. A good target for a supplementary monitor is no missed entries on your test set and a false alarm rate low enough that people do not start ignoring the beacon.

## Step 12: Privacy by Default

Workers have a right to know they are on camera and why. A near-miss counter needs positions and times, not faces.

* Do not save video by default: the monitor above only writes events to a CSV
* Tell everyone in the area what the camera does, put up a sign and agree the purpose with your works council or employee representatives where you have them
* Follow your local data protection law and site policy, and ask your data protection contact before go-live
* If you save snapshots for review, blur heads first and delete them after a fixed period, for example seven days
* Restrict access to the log and any clips to the people who run the improvement meetings

A simple blur for any snapshot you do keep:

```python
import cv2


def blur_people(frame, boxes):
    """Blur the top third of every person box (roughly head and shoulders)."""
    out = frame.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(int(x1), 0), max(int(y1), 0)
        x2, y2 = min(int(x2), w), min(int(y2), h)
        top = y1 + max((y2 - y1) // 3, 1)
        region = out[y1:top, x1:x2]
        if region.size:
            out[y1:top, x1:x2] = cv2.GaussianBlur(region, (51, 51), 0)
    return out
```

## Common Mistakes to Avoid

* **Testing the head instead of the feet.** Heads lean over lines; feet decide where a person is.
* **Tuning on one clip.** A threshold that works at 10 a.m. may fail at 4 p.m. Test across shifts and seasons.
* **Letting the camera move.** Re-check `zone_check.png` against the live view every week.
* **Wiring the beacon to the safety system.** Keep it on a separate, clearly labelled output.
* **Ignoring alert fatigue.** If false alarms are frequent, people stop looking. Fix the cause before adding more alerts.
* **Collecting faces "just in case".** Store only what the improvement work needs.

## A Daily Kaizen Improvement Log

Kaizen means small, steady improvement. Keep a short log next to the monitor and fill in one line after each shift or each review:

| Date | Observation | Change made | Result after one week |
|---|---|---|---|
| Day 1 | Missed a crouching person at fixture B | Added 4 clips, lowered conf to 0.3 | 0 misses on fixture clips |
| Day 3 | Beacon flickered at boundary | OUT_FRAMES from 8 to 15 | Repeat entries gone |
| Day 6 | Glare at 3 p.m. caused a false box | Adjusted blind, fixed exposure | 1 false alarm per hour to 0.2 |
| Day 9 | Most entries at the parts trolley gap | Raised with team, moved trolley route | Entries down by half |

The last row is the real goal. The camera is only a measuring tool; the improvement comes when the team uses the data to change the layout, the routes or the work method so people no longer need to step near the robot.

## Key Takeaways

* A camera and YOLO make a useful near-miss counter and early warning, never a safety device.
* Test the foot point, the bottom centre of the box, against a floor polygon with `cv2.pointPolygonTest`.
* Tracking plus debouncing turns flickering detections into one clean event per entry.
* Treat a person lost inside the zone and a frozen camera as alarms, not silence.
* Measure misses and false alarms on labelled footage before you trust any setting.
* Respect privacy: events not faces, short retention, clear signs.

## Next Steps

Mount a camera with your safety lead's approval, record two short clips across different shifts, and run Steps 4 to 6 this week. Label your first ten entries, score them, and write your first line in the kaizen log. Share the results with your line team, and let the data guide the next small improvement.
