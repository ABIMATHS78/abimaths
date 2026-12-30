## Introduction to Camera Calibration

One February morning on the test track, our lane-keeping car started drifting toward the left line on a long, straight stretch. Nothing in the software had changed. The model was the same, the maps were the same, the weather was cold but clear. It took us most of the day to find the cause: during a tyre change, someone had bumped the front camera bracket and then tightened it again. The camera had moved by a few millimetres and turned by a fraction of a degree. That was enough. Every distance the car measured from the image was now slightly wrong, and slightly wrong at highway speed is a long way off.

The fix was not a new neural network. It was a printed checkerboard, twenty photos and about fifteen minutes of OpenCV. We checked the lens model, recalibrated the camera's position on the car, and the drift disappeared.

Camera calibration is one of the least glamorous jobs in robotics and one of the most important. Every time a robot turns a pixel into a measurement, it relies on a model of how the lens bends light and on numbers for that model that match this exact camera. Get them wrong and every system downstream inherits the error without knowing it.

This guide walks you through the whole job with OpenCV in Python: print a checkerboard, capture good views, find the corners, run `cv2.calibrateCamera`, read the camera matrix and distortion coefficients, judge the quality honestly, undistort images, save the result and know when to do it all again.

## Who This Guide Is For and What You Will Achieve

This guide is for robotics engineers, computer vision developers, students and anyone who measures things with a camera. You should be comfortable with Python and NumPy arrays; I explain each number as we meet it. By the end you will have a calibration file for your own camera, a way to tell a good calibration from a bad one image by image, undistorted images and video, and a checklist for when the calibration is no longer valid.

### What You Need

- A camera with **fixed focus and fixed zoom**. Turn autofocus off if you can. A webcam, a USB machine-vision camera or a phone in manual mode all work.
- A printed checkerboard on something rigid and flat
- Python 3 with OpenCV and NumPy: `pip install opencv-python numpy`
- A ruler or, better, calipers

## What Calibration Actually Measures

OpenCV uses the pinhole camera model plus a lens distortion model. Calibration estimates two groups of numbers.

**The camera matrix** (also called the intrinsic matrix, usually written K) is a 3 x 3 matrix:

```
K = [[fx,  0, cx],
     [ 0, fy, cy],
     [ 0,  0,  1]]
```

**The distortion coefficients** describe how the real lens bends straight lines. OpenCV's default model has five numbers, in this order: k1, k2, p1, p2, k3.

| Number | What it means | Typical clue |
|---|---|---|
| fx, fy | Focal length measured in pixels (horizontal and vertical) | Nearly equal on most cameras (square pixels) |
| cx, cy | Principal point: where the optical axis hits the image | Near the image centre, rarely exactly on it |
| k1, k2, k3 | Radial distortion: straight lines bow outward or inward | Negative k1 means barrel distortion, common on wide lenses |
| p1, p2 | Tangential distortion: the lens is slightly tilted to the sensor | Small, close to zero on a decent camera |

These are intrinsics: they belong to the camera and lens, not to the scene. Calibration also gives you the pose of the board in each photo (a rotation and a translation vector per image), the extrinsics, which you mostly use to check quality.

One reassuring fact: **the intrinsics do not depend on the size of your squares.** They come out in pixels or without units; the square size only scales the translation vectors. You still want it right for later measurements.

## Step 1: Print and Measure Your Checkerboard

The checkerboard is your ruler, so treat it with respect.

→ Use a board with **10 x 7 squares**, which gives **9 x 6 inner corners**. OpenCV counts inner corners, the points where four squares meet, not squares.

→ Choose one even and one odd number of squares, as here. The board then looks different when turned upside down, so the corner order is unambiguous. That matters later for stereo pairs.

→ Print at 100 % scale ("actual size"), never "fit to page".

→ Glue the print to something truly flat: a sheet of glass, an aluminium panel or stiff foam board. Paper that bubbles or curls is the most common cause of a bad calibration (you will see exactly how bad in the test run below).

→ Measure a row of squares with calipers and divide. If ten squares measure 250.4 mm, your square is 25.04 mm. Do not trust the number in the PDF; printers stretch.

→ Use a matte print. Glossy paper throws glare spots that hide corners.

Size the squares so the board fills roughly a third to a half of the image at your working distance.

## Step 2: Capture 15 to 25 Good Views

The solver needs to see how the lens behaves everywhere in the image. Twenty photos of the board flat in the centre teach it almost nothing about the edges, which is exactly where distortion is strongest.

Capture checklist:

- Fix focus, zoom and resolution first, and capture at the resolution you will use in the robot
- Move the board into all four corners and along all four edges of the frame, not just the centre
- Tilt the board up to roughly 45 degrees left, right, up and down
- Vary the distance: some close shots where the board fills much of the frame, some further away
- Keep the whole board visible in every shot; `findChessboardCorners` needs every inner corner
- Hold still or use a stand; motion blur smears corners
- Light the board evenly, without glare stripes across the squares
- Take 25 to 30 photos, expecting to throw a few away, and finish with 15 to 25 good ones

On the track we calibrate the camera on its real mount on the car, behind its real windscreen, and walk the board around in front of it.

## Step 3: Find the Corners and Refine Them to Sub-Pixel

Put your photos in a folder called `calib_images`. This script finds the 9 x 6 inner corners in each image, refines them to sub-pixel accuracy and collects the matching 3D board points.

```python
import glob
import cv2
import numpy as np

PATTERN = (9, 6)       # inner corners per row, per column
SQUARE_MM = 25.0       # measured with calipers

# The board in its own coordinates: (0,0,0), (25,0,0), (50,0,0) ... with z = 0
objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_MM

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

obj_points, img_points, names = [], [], []
image_size = None

for path in sorted(glob.glob("calib_images/*.png")):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image_size is None:
        image_size = gray.shape[::-1]          # (width, height)
    found, corners = cv2.findChessboardCorners(gray, PATTERN, flags)
    if not found:
        print("no board found:", path)
        continue
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    obj_points.append(objp)
    img_points.append(corners)
    names.append(path)

print(f"board found in {len(img_points)} images, size {image_size}")
```

### What is happening

`findChessboardCorners` returns the corners to the nearest pixel or so. `cornerSubPix` then looks at the image gradients around each corner and moves it to the sub-pixel position where the black and white edges really cross. The `(11, 11)` is a half-window size, so it searches a 23 x 23 pixel area. Keep that window smaller than one square in your smallest view, or the search can jump to a neighbouring corner.

### What you will see

Always look at a few detections with your own eyes:

```python
img = cv2.imread(names[0])
cv2.drawChessboardCorners(img, PATTERN, img_points[0], True)
cv2.imwrite("check_corners.png", img)
```

The corners should sit exactly on the square intersections, in the same order in every image.

If detection fails on good-looking photos, try `cv2.findChessboardCornersSB(gray, PATTERN, cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY)`. This sector-based detector is more robust to blur and uneven light and already returns sub-pixel corners, so you skip `cornerSubPix`.

## Step 4: Run cv2.calibrateCamera and Read the Results

With corners collected, the calibration itself is one line:

```python
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, image_size, None, None)

np.set_printoptions(suppress=True, precision=4)
print("RMS reprojection error (px):", round(rms, 3))
print("camera matrix:\n", K)
print("distortion (k1 k2 p1 p2 k3):", dist.ravel())
```

On a 1280 x 720 test camera (more on it below), after removing one bad photo as described in Step 5, the output looked like this:

```
RMS reprojection error (px): 0.171
camera matrix:
 [[899.9851   0.     640.0904]
  [  0.     899.7705 360.7648]
  [  0.       0.       1.    ]]
distortion (k1 k2 p1 p2 k3): [-0.3006  0.1024  0.0006 -0.0002 -0.0234]
```

How to read it:

- **fx and fy are about 900 and nearly equal**: square pixels, as expected.
- **cx and cy are within a pixel of the image centre**: plausible.
- **k1 is -0.30**: clear barrel distortion, typical of a wide-angle lens; **p1 and p2 are tiny**.
- **The RMS error is 0.17 pixels**: the model puts corners, on average, within a fifth of a pixel of where they were detected.

Sanity-check fx against the field of view. The horizontal field of view is `2 * atan(width / (2 * fx))`. Here that is `2 * atan(640 / 900)`, about 71 degrees. If the lens is sold as roughly 70 degrees horizontal, the numbers agree. If your result says 30 degrees for a wide-angle lens, something is wrong before you even look at the error.

## Step 5: Judge the Quality with Reprojection Error

The RMS value is a single average, and averages hide problems. Compute the error for every image: project the board points through your calibrated camera and measure how far each lands from the detected corner.

```python
def per_view_errors(obj_points, img_points, K, dist, rvecs, tvecs):
    errors = []
    for objp, imgp, r, t in zip(obj_points, img_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, r, t, K, dist)
        d = np.linalg.norm(imgp.reshape(-1, 2) - projected.reshape(-1, 2), axis=1)
        errors.append((np.sqrt(np.mean(d ** 2)), d.max()))   # RMS and worst corner
    return errors

errors = per_view_errors(obj_points, img_points, K, dist, rvecs, tvecs)
for name, (rms_i, worst) in zip(names, errors):
    print(f"{name}  rms {rms_i:.3f}  max {worst:.3f}")
```

Here is part of the first run on my test set, before I had removed anything:

| Image | RMS error (px) | Worst corner (px) |
|---|---|---|
| view_03 | 0.218 | 0.469 |
| view_11 | 0.238 | 0.472 |
| view_17 | 0.164 | 0.344 |
| view_18 | 0.481 | 1.074 |
| view_21 | 3.194 | 4.598 |
| All 22 images | 0.743 | |

View 21 stands out by a factor of ten. When I opened it, the board was wavy, as if the paper had bubbled off its backing. Its corners do not lie on a flat grid, so the solver bends the whole calibration trying to fit them.

A simple, honest rule: **look hard at any image with an error above about twice the median.** Open it, find the reason (blur, glare, a wavy board, a wrong detection) and only then drop it and recalibrate. Steep, tilted views often have slightly higher errors, and they teach the solver the most about distortion, so do not delete them just to shrink the number. In the table, view 18 (0.481) also crosses that line, if only just. Open it too: if it is a steep, sharp, correctly detected view, keep it; only view 21 has a real fault.

How small should the RMS be? As a rule of thumb from the track: below about 0.5 pixels is good for a typical camera with a well-made board; between 0.5 and 1 pixel, look for a cause; above 1 pixel, something is wrong with the board, the photos or the model. But a low number alone does not prove a good calibration, as the next section shows.

### How Sure Are You?

`cv2.calibrateCameraExtended` adds a standard deviation for each intrinsic parameter:

```python
(rms, K, dist, rvecs, tvecs,
 std_intrinsics, std_extrinsics, per_view) = cv2.calibrateCameraExtended(
    obj_points, img_points, image_size, None, None)
print("std of fx, fy, cx, cy:", std_intrinsics.ravel()[:4])
```

On the clean test set this gave about 1 pixel for each. If one is tens of pixels, your views do not pin that parameter down: add tilted shots and shots near the edges.

## A Test-Track Rehearsal: Calibrating a Camera with Known Answers

Before I trust any pipeline on the car, I run it on data where I know the answer. I rendered 22 views of a 9 x 6 board with an exact, known camera: 1280 x 720 pixels, fx = fy = 900, cx = 640, cy = 360, k1 = -0.30, k2 = 0.10. I added a little blur and sensor noise, and made one view (view 21) wavy, like a bubbled print. Then I ran the code above under different conditions:

| Run | RMS (px) | fx | fy | cx | cy | k1 | k2 |
|---|---|---|---|---|---|---|---|
| True camera | | 900.0 | 900.0 | 640.0 | 360.0 | -0.300 | 0.100 |
| All 22 views, wavy one included | 0.743 | 893.7 | 898.9 | 655.1 | 415.3 | -0.279 | 0.079 |
| 21 views, wavy one removed | 0.171 | 900.0 | 899.8 | 640.1 | 360.8 | -0.301 | 0.102 |
| Same 21 views, no sub-pixel step | 0.275 | 899.1 | 899.0 | 638.5 | 360.9 | -0.293 | 0.078 |
| 12 good views | 0.195 | 900.6 | 900.6 | 641.6 | 361.1 | -0.300 | 0.099 |
| 8 good views | 0.202 | 902.3 | 902.7 | 642.7 | 360.2 | -0.300 | 0.093 |
| 4 good views | 0.212 | 902.1 | 902.5 | 647.3 | 359.5 | -0.283 | -0.024 |

Three lessons from that table:

1. **One bad image can wreck everything.** A single wavy board moved cy by 55 pixels. The per-image errors found it in seconds.
2. **Sub-pixel refinement is not optional.** Without it the error was higher and k2 was off by a fifth.
3. **A low error with too few views is a trap.** Four views gave an RMS of 0.21 pixels, which looks excellent, yet k2 came out with the wrong sign. With few views the model can fit the points it has and still be wrong everywhere else. The fix is more views, at more angles, in more parts of the frame.

## Step 6: Undistort Images

Undistorting a barrel-distorted image pulls the corners outward, leaving curved black areas or forcing a crop. `cv2.getOptimalNewCameraMatrix` lets you choose with one parameter, `alpha`:

- `alpha = 0`: crop so that every pixel in the output is valid (no black edges, some field of view lost)
- `alpha = 1`: keep every source pixel (full field of view, black curved borders)

```python
img = cv2.imread("calib_images/view_03.png")
h, w = img.shape[:2]

new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
undistorted = cv2.undistort(img, K, dist, None, new_K)

x, y, rw, rh = roi                       # the rectangle of all-valid pixels
cropped = undistorted[y:y + rh, x:x + rw]
cv2.imwrite("undistorted.png", undistorted)
```

On the test camera, `alpha = 1` left a valid-pixel rectangle of only 1166 x 569 inside the 1280 x 720 frame.

### For Live Video, Build the Map Once

`cv2.undistort` recomputes the pixel mapping on every call. For a video stream, compute it once and use `cv2.remap` on each frame:

```python
map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_16SC2)

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    fixed = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
    # ... run your detector on `fixed` ...
```

Often you do not need whole undistorted images: run the detector on the raw image and undistort only the points you care about with `cv2.undistortPoints(pts, K, dist, P=K)`. Without `P` it returns normalised coordinates (divided by the focal length), not pixels, which surprises almost everyone the first time.

### Check It with Your Eyes

Find a straight edge near the border of the image, like a door frame. In the raw image it bows; undistorted, it should be straight. This ten-second check catches mistakes no number will.

## Step 7: Save and Reload the Calibration

Save the calibration with the image size, the error and the date. OpenCV's `FileStorage` writes readable YAML:

```python
from datetime import date

fs = cv2.FileStorage("front_camera.yaml", cv2.FILE_STORAGE_WRITE)
fs.write("calibrated_on", str(date.today()))
fs.write("image_width", image_size[0])
fs.write("image_height", image_size[1])
fs.write("camera_matrix", K)
fs.write("dist_coeffs", dist)
fs.write("rms", rms)
fs.release()
```

And to load it in the robot code:

```python
fs = cv2.FileStorage("front_camera.yaml", cv2.FILE_STORAGE_READ)
K = fs.getNode("camera_matrix").mat()
dist = fs.getNode("dist_coeffs").mat()
width = int(fs.getNode("image_width").real())
height = int(fs.getNode("image_height").real())
fs.release()
```

Check on load that the camera's current resolution matches `width` and `height`. The numbers belong to one resolution. If you switch resolution, recalibrate at the new one; simply scaling fx, fy, cx and cy is only safe when the camera scales the whole sensor image and does not crop it, and many cameras crop.

Keep the YAML in version control with the camera's serial number, and keep the calibration photos so you can rerun them later.

## When to Recalibrate

A calibration describes one camera, one lens and one setting. Recalibrate when any of these change:

| Change | Why it matters |
|---|---|
| Focus ring moved or autofocus changed focus | Focal length and distortion shift with focus |
| Zoom changed | Every intrinsic changes with zoom |
| Resolution or sensor crop mode changed | The pixel grid is different |
| Camera dropped, lens unscrewed or reseated | The lens can sit differently on the sensor |
| Housing, cover glass or windscreen changed | Extra glass adds its own distortion |
| Big temperature swings | Lens and mount expand and contract; check cameras that live outdoors |
| Mount bumped or re-tightened | Intrinsics usually survive, but the camera-to-robot position (the extrinsics) does not |

That last row is my February story: the bump left the lens model alone but ruined the camera's position on the car. The two cases need two different quick checks, both with the board and the saved calibration:

- **Lens model still valid?** Detect the corners, fit the board's pose with `cv2.solvePnP(objp, corners, K, dist)`, project the points back with `cv2.projectPoints` and compute the error as in Step 5. If it has jumped well above your saved RMS, recalibrate the intrinsics.
- **Camera still where you think it is?** The error above cannot tell you, because `solvePnP` simply finds a new pose for the board. Instead, put the board at a fixed, marked spot relative to the robot (we use a frame bolted to the garage floor), save the `rvec` and `tvec` that `solvePnP` returns on the day you calibrate, and compare against them at each check. If the translation moves by more than a few millimetres or the rotation by more than about a tenth of a degree, redo the camera-to-robot calibration.

In winter testing we do a five-minute board check every morning before the car leaves the garage. Most mornings nothing has changed. The mornings when something has changed pay for all the others.

## Fisheye Lenses

The standard model above handles normal and moderately wide lenses. For fisheye lenses, with fields of view near or beyond 180 degrees, use OpenCV's separate `cv2.fisheye` module. It uses four distortion coefficients (k1 to k4) and is stricter about array shapes:

```python
objp_f = objp.reshape(1, -1, 3).astype(np.float64)
obj_f = [objp_f for _ in img_points]
img_f = [c.reshape(1, -1, 2).astype(np.float64) for c in img_points]

K_f = np.zeros((3, 3))
D_f = np.zeros((4, 1))
flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv2.fisheye.CALIB_FIX_SKEW
criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-6)

rms_f, K_f, D_f, rvecs_f, tvecs_f = cv2.fisheye.calibrate(
    obj_f, img_f, image_size, K_f, D_f, flags=flags, criteria=criteria)

new_K_f = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
    K_f, D_f, image_size, np.eye(3), balance=0.0)
map1, map2 = cv2.fisheye.initUndistortRectifyMap(
    K_f, D_f, np.eye(3), new_K_f, image_size, cv2.CV_16SC2)
```

`balance` plays the same role as `alpha` above: 0 crops to valid pixels, 1 keeps the full view. Fisheye tips:

- Get corners into the extreme edges of the image, where most of the distortion lives, and use larger squares there
- If detection fails at the edges, try `findChessboardCornersSB`, or a ChArUco board (`cv2.aruco.CharucoBoard`), which works even when part of the board is out of frame

## Common Mistakes and Troubleshooting

→ **Counting squares instead of inner corners.** A 10 x 7 board is `(9, 6)`. Swap or miscount and detection simply fails.

→ **Autofocus left on.** The camera refocuses between shots and you calibrate an average of several lenses. Lock focus first.

→ **A board that is not flat.** As the test run showed, one wavy view moved the principal point by 55 pixels. Glue the print to glass or aluminium.

→ **All views in the centre of the frame.** The edges, where distortion is strongest, are never measured. Cover all four corners.

→ **Trusting the RMS alone.** Low error with few views can still hide wrong coefficients.

→ **cornerSubPix window too large.** On small, distant boards an `(11, 11)` half-window can reach the next corner. Use `(5, 5)` when squares are under about 25 pixels wide.

→ **Using the default model for a fisheye lens.** Errors stay high near the edges no matter what you do. Switch to `cv2.fisheye`.

## Action Checklist

- [ ] Print a 10 x 7 square checkerboard at 100 % scale and mount it on a flat, rigid backing
- [ ] Measure the square size with calipers and put it in `SQUARE_MM`
- [ ] Lock focus, zoom and resolution; mount the camera where it will work
- [ ] Capture 25 to 30 views covering all corners, edges, tilts and distances
- [ ] Detect corners and refine them to sub-pixel; look at a few drawn detections
- [ ] Run `cv2.calibrateCamera` and sanity-check fx, fy, cx, cy and the field of view
- [ ] Compute per-image errors; open every outlier and remove it only for a visible reason
- [ ] Aim for an RMS error below about 0.5 pixels with 15 to 25 good views
- [ ] Undistort an image and check that straight edges near the border are straight
- [ ] Save the calibration with image size, error and date; keep the photos
- [ ] Write down when you will check it again, and re-check after any bump, lens change or big temperature swing

## Wrapping Up

Every perception system on a robot stands on its calibration. Detectors, trackers and depth estimates all assume the pixels mean what we think they mean, and fifteen careful minutes with a checkerboard keep that assumption true. A low RMS error is necessary, not sufficient: the numbers must also make physical sense and straight lines must come out straight.

Start today: print the board, glue it flat, take twenty-five photos and run the scripts above. Then put a note in your calendar for the next check. Respect the road, respect the data, and respect the humble checkerboard that keeps them honest.
