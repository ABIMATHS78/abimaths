## Introduction to Training Your Own Object Detector

Stand at the junction by Derby square in Recife at six in the evening and count. Delivery bikes with big insulated boxes, couples on one motorbike, a rider with a helmet hanging from his elbow instead of on his head. A ready-made detector trained on the COCO dataset already knows "motorcycle" and "person". It has never been taught "helmet", and it has no idea what "no helmet" looks like. If you want a model that sees the thing *you* care about, you have to show it, with your own photos and your own boxes.

The good news: you do not need a million images or a research lab. About 300 well-chosen photos, a free labelling tool and a small pretrained YOLO model are enough for a first detector you can measure honestly. This guide walks the whole road, from phone photos to a model running on a laptop or phone. Our example counts motorbikes and riders with and without helmets at a junction, but every step works the same for mangoes on a conveyor or boats in a harbour.

## Who This Guide Is for and Prerequisites

This guide is for beginners who can run a Python script and type commands into a terminal and now want a detector with their own classes. You need:

* Python 3.10 or newer and a terminal
* A phone camera, or a folder of photos you are allowed to use
* A free labelling tool: **Label Studio** (runs on your own computer) or **CVAT** (self-hosted or online)
* Ideally an NVIDIA GPU. Without one, training on a laptop CPU still works for a small model and small images, only slower; a free cloud notebook with a GPU is a good shortcut
* Two or three evenings for labelling, which is the real work

By the end you will have a YOLO-format dataset, a trained model, a metrics table you can explain, a list of the model's mistakes with fixes, and an exported model.

## Core Concepts in Five Minutes

**Object detection** means finding each object in an image and drawing a box around it, with a class name and a confidence score between 0 and 1. Image classification, by contrast, gives one label for the whole picture.

**Fine-tuning** (transfer learning) means starting from a model that has already learned general shapes, edges and textures on a big dataset, then training it a little more on your small dataset. The early layers keep what they know; the final layers learn your classes. This is why 300 images can be enough.

**YOLO** ("You Only Look Once") is a family of fast one-stage detectors. The **Ultralytics** Python package trains, validates and exports them with one command each. At the time of writing (December 2026) its current model family is **YOLO26**, available in sizes n, s, m, l and x (`yolo26n.pt` is the nano model, the smallest and fastest). Check the Ultralytics docs for the newest version before you start.

**IoU** (intersection over union) measures how well a predicted box overlaps the true box: the area they share divided by the area they cover together. IoU 1.0 is a perfect match; 0.5 means a fair overlap. Every detection metric depends on it.

## Step 1: Collect Photos the Model Will Actually Meet

The model learns from what you show it, and only from that. Photograph the scene the way the final camera will see it: same height, same angle, same kind of lens.

* **Vary the conditions on purpose.** Morning sun, harsh midday shadows, evening streetlights, rain on the lens. A model trained only on sunny mornings will fail at 18:30.
* **Vary the objects.** White, black and coloured helmets, open-face and full-face, riders seen from the front, the side and behind, a passenger with a helmet and a driver without.
* **Include hard negatives.** Photos with no motorbikes at all, a cyclist, a man carrying a helmet in his hand, a round orange bucket on a cart. These teach the model what *not* to call a helmet.
* **Avoid near-duplicates.** Twenty burst shots of the same rider teach almost nothing new.
* **Name files by place, date and time of day** so you can split them honestly later, for example `boavista_20261103_evening_0042.jpg` and `derby_20261110_morning_0007.jpg`.

Aim for about 300 images and at least 150 to 200 boxes for each class. If one class is rare (riders without helmets usually are), photograph more sessions rather than copying the same pictures.

### Privacy First for Street Photos

Street photos contain people who did not agree to be in your dataset. Before you start, check your local data-protection rules (in Brazil, the LGPD; in Europe, the GDPR), ask permission when you photograph on private property, and follow these habits:

* Shoot from a distance and angle where faces are small and number plates are not readable, when your task allows it.
* Never publish raw photos; keep the dataset on an encrypted drive and delete what you do not need.
* A helmet detector answers "how many", never "who". Do not use it to identify, follow or fine individuals.

## Step 2: Write a One-Page Labelling Guide

Before drawing a single box, write down the rules. Two people labelling the same photo should draw the same boxes. If they do not, the model learns noise and your metrics lie.

| Rule | Our decision |
|---|---|
| Classes | `motorbike`, `helmet` (a helmet on a head), `no_helmet` (the bare head of a rider) |
| Helmet in hand or on the seat | Not labelled. Only helmets worn on a head count |
| Box tightness | Touch the outer edge of the object, no gap, no cut-off |
| Partly hidden objects | Label if you can see about a third or more; draw the box around the visible part |
| Tiny and far away | Skip objects smaller than about 15 x 15 pixels in the original photo |
| Crowds | Label every rider you can separate; if you cannot tell, skip the whole group and note the image |
| Unsure | Tag the image "check" and decide with a second person later |

Keep this table next to you while labelling and update it when you meet a new case. Then relabel the earlier images that the new rule affects.

## Step 3: Label the Boxes in Label Studio or CVAT

### Option A: Label Studio on Your Own Computer

Install and start it in a fresh virtual environment:

```bash
python -m venv ls-env
source ls-env/bin/activate        # on Windows: ls-env\Scripts\activate
pip install label-studio
label-studio start
```

It opens in your browser. Create a project, import your photos, and under labelling setup choose object detection with bounding boxes, or paste this configuration:

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="motorbike"/>
    <Label value="helmet"/>
    <Label value="no_helmet"/>
  </RectangleLabels>
</View>
```

Draw boxes with the mouse, use the number keys to switch class, and submit each image. When you are done, click **Export** and choose **YOLO with Images**. You get a zip with an `images` folder, a `labels` folder and a `classes.txt` file. Open `classes.txt` and write down the order of the classes: class 0, 1 and 2 must match your dataset YAML later.

### Option B: CVAT

CVAT works the same way: create a task with three rectangle labels, annotate, then export the dataset in the **Ultralytics YOLO Detection 1.0** format. It also has good tools for labelling video.

### What a YOLO Label File Looks Like

Each image gets a text file with the same name and one line per box:

```
0 0.512 0.640 0.210 0.300
1 0.498 0.402 0.052 0.061
2 0.731 0.388 0.047 0.058
```

The numbers are `class x_center y_center width height`, all divided by the image width or height, so they run from 0 to 1. Class numbers start at 0. An image with nothing in it can have an empty file or no file at all; both mean "no objects here", which is exactly what you want for your hard negatives.

### Label Faster with a Head Start

Once 100 images are labelled, train a first model and let it pre-draw boxes on the rest (Label Studio's machine-learning backend and CVAT's automatic annotation both do this). Correcting is quicker than drawing, but check every pre-drawn box.

## Step 4: Split by Place and Time, Not at Random

This is the mistake that makes models look brilliant and then fail on the street. Photos taken one second apart are almost identical; if one lands in training and its twin in validation, the model is graded on pictures it has already seen.

Split by **session** instead: all photos from one place on one day and time of day go into the same set. Save this as `split.py` next to the unzipped export folder:

```python
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

SRC = Path("export")              # the unzipped export: export/images and export/labels
OUT = Path("datasets/helmets")
random.seed(42)

# A session is one place at one time: the first three parts of the file name.
# Label Studio adds an 8-character prefix such as "3f2a91bc-" to uploads, so drop it first.
sessions = defaultdict(list)
for img in sorted((SRC / "images").glob("*.jpg")):
    stem = re.sub(r"^[0-9a-f]{8}-", "", img.stem)
    sessions["_".join(stem.split("_")[:3])].append(img)

names = sorted(sessions)
random.shuffle(names)
n_test = max(1, round(len(names) * 0.1))
n_val = max(1, round(len(names) * 0.2))
plan = {"test": names[:n_test],
        "val": names[n_test:n_test + n_val],
        "train": names[n_test + n_val:]}

for split, chosen in plan.items():
    for folder in ("images", "labels"):
        (OUT / folder / split).mkdir(parents=True, exist_ok=True)
    count = 0
    for s in chosen:
        for img in sessions[s]:
            shutil.copy(img, OUT / "images" / split / img.name)
            label = SRC / "labels" / f"{img.stem}.txt"
            if label.exists():
                shutil.copy(label, OUT / "labels" / split / label.name)
            count += 1
    print(f"{split}: {len(chosen)} sessions, {count} images")
```

Run `python split.py`. (If your photos end in `.jpeg` or `.png`, change `*.jpg` in this script and the next one.) You get roughly 70 % of sessions for training, 20 % for validation and 10 % for a test set that you will not look at until the very end. Ultralytics finds each label by swapping `images` for `labels` in the path, so keep this exact folder shape.

### Check the Labels Before You Train

This script counts boxes per class and flags broken lines:

```python
from collections import Counter
from pathlib import Path

ROOT = Path("datasets/helmets")
NAMES = ["motorbike", "helmet", "no_helmet"]

for split in ("train", "val", "test"):
    boxes, empty = Counter(), 0
    for img in sorted((ROOT / "images" / split).glob("*.jpg")):
        label = ROOT / "labels" / split / f"{img.stem}.txt"
        lines = label.read_text().splitlines() if label.exists() else []
        empty += not any(l.strip() for l in lines)
        for i, line in enumerate(l for l in lines if l.strip()):
            cls, *xywh = line.split()
            if len(xywh) != 4 or int(cls) >= len(NAMES) or not all(0 <= float(v) <= 1 for v in xywh):
                print(f"   check {label.name} line {i + 1}: {line}")
                continue
            boxes[NAMES[int(cls)]] += 1
    print(split, dict(boxes), "empty images:", empty)
```

Every class should appear in all three splits, and the validation set should have at least 30 to 50 boxes of each class, or its scores will jump around from run to run.

## Step 5: Write the Dataset YAML

Create `helmets.yaml` in the folder where you will run training:

```yaml
path: datasets/helmets   # dataset root
train: images/train
val: images/val
test: images/test
names:
  0: motorbike
  1: helmet
  2: no_helmet
```

The `names` order must match `classes.txt` from your export. If the export said `helmet` first, your model will happily call every helmet a motorbike and you will not notice until the metrics look strange.

## Step 6: Fine-Tune a Small YOLO Model

Install Ultralytics in a fresh environment (it pulls in PyTorch):

```bash
python -m venv yolo-env
source yolo-env/bin/activate
pip install -U ultralytics
yolo checks                       # shows versions and whether a GPU was found
```

Then train, starting from the pretrained nano model:

```bash
yolo detect train model=yolo26n.pt data=helmets.yaml epochs=100 imgsz=640 batch=16 patience=30 seed=0
```

Or the same thing in Python:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")        # downloads the pretrained weights the first time
model.train(data="helmets.yaml", epochs=100, imgsz=640, batch=16, patience=30, seed=0)
```

What the settings mean:

| Setting | What it does | Beginner advice |
|---|---|---|
| `model=yolo26n.pt` | Starts from COCO-pretrained nano weights | Begin with n; try s only if n is clearly too weak |
| `epochs=100` | Passes over the training set | 100 is a fair start for 300 images |
| `imgsz=640` | Images are resized to this size | Raise to 960 or 1280 if helmets are tiny, at a cost in speed and memory |
| `batch=16` | Images per training step | Lower it if you run out of GPU memory; `batch=-1` picks a size for you |
| `patience=30` | Stops early if validation does not improve for 30 epochs | Saves time on small datasets |
| `seed=0` | Fixes randomness | Makes runs easier to compare |

Ultralytics applies data augmentation (flips, colour shifts, mosaics of four images) by default, which matters a lot with small datasets. If left and right mattered for your classes, you would turn off horizontal flips with `fliplr=0`.

Results land in `runs/detect/train/` (then `train2`, `train3` for later runs). The two files you care about are `weights/best.pt`, the epoch with the best validation score, and `results.csv`, one row per epoch.

## Step 7: Read the Training Curves

Open the results plot in the run folder first (`results.png`, or `results.svg` in recent Ultralytics versions). You want to see three things:

1. **Losses fall** for both training and validation, fast at first, then slowly.
2. **mAP rises** and then flattens.
3. **Validation loss does not turn upwards** while training loss keeps falling. If it does, the model is starting to memorise the training photos (overfitting): you need more varied images, not more epochs.

The same numbers are in `results.csv`, in columns such as `metrics/mAP50(B)` and `metrics/mAP50-95(B)`, if you prefer to plot them yourself.

## Step 8: Understand Precision, Recall, mAP50 and mAP50-95

Run validation on the best model to get the full report, with one row per class:

```bash
yolo detect val model=runs/detect/train/weights/best.pt data=helmets.yaml
```

The table shows four numbers per class. Here is what each one really asks:

| Metric | The question it answers | When it is low |
|---|---|---|
| **Precision (P)** | Of the boxes the model drew, how many were right? | Too many false alarms: buckets called helmets |
| **Recall (R)** | Of the real objects, how many did the model find? | Too many misses: the riders in shadow |
| **mAP50** | Average precision over all confidence levels, counting a box as right at IoU 0.5 or more, averaged across classes | The model struggles to find and separate the classes at all |
| **mAP50-95** | The same, averaged over IoU thresholds from 0.50 to 0.95 in steps of 0.05 | Boxes are found but drawn loosely, or your labels are loose |

A worked example of how to read a report. Suppose your validation table looks like this (illustrative numbers, not a benchmark; "Instances" is the number of labelled boxes):

| Class | Images | Instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| all | 62 | 410 | 0.84 | 0.76 | 0.82 | 0.51 |
| motorbike | 58 | 180 | 0.92 | 0.90 | 0.94 | 0.68 |
| helmet | 55 | 170 | 0.85 | 0.79 | 0.84 | 0.47 |
| no_helmet | 30 | 60 | 0.74 | 0.58 | 0.67 | 0.38 |

The story: motorbikes are easy (big objects, already familiar to the pretrained model). Helmets are fine but their boxes are less tight, which pulls mAP50-95 down. `no_helmet` is the weak class: only 60 boxes, and recall of 0.58 means it misses about four in ten bare heads. The fix is not a bigger model. It is more `no_helmet` examples from more sessions, plus a check that the existing ones are labelled consistently.

Also look at the **confusion matrix** in the run folder (which classes get mixed up; the "background" row shows real objects the model missed entirely, and the "background" column shows false alarms where nothing was there) and the **F1 curve** (how precision and recall trade off as the confidence threshold changes, which you need in Step 10).

## Step 9: Look at the Mistakes and Fix the Data

Numbers tell you *how much* is wrong; pictures tell you *why*. Run the model on the validation images and save its boxes as text:

```bash
yolo detect predict model=runs/detect/train/weights/best.pt source=datasets/helmets/images/val save=True save_txt=True save_conf=True
```

The images with boxes drawn go to `runs/detect/predict/`, the boxes as text to its `labels` folder. This script lists the validation images where the model's counts differ most from yours, so you can open the worst first:

```python
from collections import Counter
from pathlib import Path

TRUTH = Path("datasets/helmets/labels/val")
PRED = Path("runs/detect/predict/labels")
NAMES = ["motorbike", "helmet", "no_helmet"]
CONF = 0.4

def count(path, conf=None):
    c = Counter()
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if parts and (conf is None or float(parts[5]) >= conf):
                c[NAMES[int(parts[0])]] += 1
    return c

rows = []
for img in Path("datasets/helmets/images/val").glob("*.jpg"):
    truth, pred = count(TRUTH / f"{img.stem}.txt"), count(PRED / f"{img.stem}.txt", CONF)
    gap = sum(abs(truth[n] - pred[n]) for n in NAMES)
    if gap:
        rows.append((gap, img.name, dict(truth), dict(pred)))

for gap, name, truth, pred in sorted(rows, reverse=True)[:30]:
    print(f"{gap:2d}  {name}  labelled={truth}  predicted={pred}")
```

Open each image, write down the reason in a spreadsheet, and sort the reasons. A typical list and the fix for each:

| What you see | Type | Fix |
|---|---|---|
| A round bucket or a dark backpack called `helmet` | False positive | Add 20 to 30 photos with those objects and no boxes on them |
| Riders at night missed | False negative | Collect evening sessions; check `imgsz` is large enough |
| Model is "wrong" but your label was wrong | Label error | Fix the label. Expect a few percent of labels to be wrong at first |
| A helmet in a hand called `helmet` | Rule gap | Make sure the labelling guide covers it and all old labels follow it |
| Far-away riders missed | Small objects | Train at `imgsz=960`, or decide in the guide not to label them |
| Two riders merged into one box | Crowding | Label riders separately and consistently |

Fix the data, retrain, compare the new validation table with the old one. Two or three rounds of this loop usually help more than any setting you can change.

### Use the Test Set Once

When you are happy, evaluate on the test sessions you have not touched:

```bash
yolo detect val model=runs/detect/train/weights/best.pt data=helmets.yaml split=test
```

This is the number you report. If it is much lower than validation, you tuned too hard to the validation photos, or the test sessions differ (a new junction, rain). Either way, it is the honest estimate of how the model will do on new days.

## Step 10: Choose a Confidence Threshold

Validation scores are computed across all confidence levels, but in real use you must pick one cut-off. A box scored 0.31 is either shown or not.

* For a **count** that a person checks later, a lower threshold (about 0.25) catches more and lets the person remove false alarms.
* For an **automatic alert**, a higher threshold (0.5 to 0.6) means fewer false alarms but more misses.
* Look at the F1 curve: its peak is a reasonable starting point. Then test on a short video from a session the model has never seen and adjust.

```bash
yolo detect predict model=runs/detect/train/weights/best.pt source=junction_clip.mp4 conf=0.45 save=True
```

## Step 11: Export for a Laptop or Phone

The `.pt` file needs PyTorch. For other devices, export it:

```bash
# Any laptop or server, with ONNX Runtime
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640

# Android (TensorFlow Lite, now called LiteRT)
yolo export model=runs/detect/train/weights/best.pt format=litert

# iPhone and Mac
yolo export model=runs/detect/train/weights/best.pt format=coreml
```

After exporting, check that the exported model gives the same answers: run `yolo detect val` with the exported file as `model=` and compare mAP with the `.pt` version. Exports can also shrink models with lower precision (for example INT8); always re-check accuracy afterwards, because small models sometimes lose more than you expect. For a full worked example of shrinking and testing a model for a cheap phone, see [Make a Model Small Enough for a Cheap Phone](/guides/make-a-model-small-enough-for-a-cheap-phone-export-to-onnx-quantise-to-int8-and).

## The Licence Note You Should Not Skip

Ultralytics YOLO is released under the **AGPL-3.0** licence. For learning, research and open-source projects that is fine. But if you build it into a product, an app, an internal system or a service and do not want to publish your complete source code (Ultralytics says this can include your trained weights), you need an **Ultralytics Enterprise Licence**. Decide this before you build a business on the model, not after. If you need a permissively licensed alternative, look at detectors released under Apache-2.0 or MIT and check each one's licence page yourself.

## Common Mistakes and Troubleshooting

* **Random split of burst photos.** Validation scores look amazing, real use disappoints. Split by session.
* **Class order mismatch.** The YAML `names` order differs from the export's `classes.txt`. Every metric becomes nonsense.
* **Inconsistent boxes.** One person draws loose boxes, another tight ones; mAP50-95 stays low whatever you do. Write the labelling guide first and spot-check each other's work.
* **No hard negatives.** The model calls every round object a helmet. Add photos with lookalikes and no boxes.
* **Too few examples of the rare class.** Collect more sessions; copying images does not add information.
* **Chasing a bigger model first.** A bigger model rarely fixes a data problem.
* **Training for more epochs when validation loss rises.** That is overfitting; more epochs make it worse.
* **"No labels found" warning.** The folders are not named `images` and `labels` side by side, or the label file names do not match the image names.
* **Out of memory on the GPU.** Lower `batch`, or use `batch=-1`, or a smaller `imgsz`.

## Action Checklist

* [ ] Check privacy rules and permissions for your photo locations
* [ ] Collect about 300 varied photos named by session, hard negatives included
* [ ] Write a one-page labelling guide and test it on 20 images with a second person
* [ ] Label in Label Studio or CVAT and export in YOLO format
* [ ] Split by session into train, val and test, and run the label check
* [ ] Write `helmets.yaml` with the class order from `classes.txt`
* [ ] Fine-tune `yolo26n.pt` and read `results.png`
* [ ] Read P, R, mAP50 and mAP50-95 per class and name the weakest class
* [ ] Review the worst 30 images, fix the data, retrain and compare
* [ ] Evaluate once on the test set and record the numbers
* [ ] Pick a confidence threshold for your use
* [ ] Export, re-validate the exported file and test on a new video
* [ ] Confirm your licence situation before any product use

## Key Takeaways

* Your own detector is mostly a data project: photos that match real use, consistent labels and an honest split matter more than any training setting.
* Precision counts false alarms, recall counts misses, mAP50 asks "found it?", and mAP50-95 also asks "drew the box tightly?". Read them per class.
* The fastest improvement loop is: look at the mistakes, fix the data, retrain, compare.
* Check the export, the licence and the privacy of your photos before the model leaves your laptop.

## Next Steps

This week, take 50 photos of one scene you care about, write your labelling guide, and label them. Train a first model on those 50 just to see the whole road working end to end; then grow to 300 images and do it properly. Once your detector works on photos, the next step is video: see [Watch a Robot Work Zone with a Camera](/guides/watch-a-robot-work-zone-with-a-camera-detect-people-entering-a-danger-area-with) for tracking objects across frames and turning detections into counts and alerts.

The first time your own boxes pop up on your own street, you will smile. Tamo junto! We're in this together.
