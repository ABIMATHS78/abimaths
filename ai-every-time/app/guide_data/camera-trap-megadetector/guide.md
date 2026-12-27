## Introduction to Sorting Camera-Trap Photos

You came back from the field with six memory cards, forty thousand photos and a deadline. Most of those photos show grass moving in the wind, a branch, or the same empty waterhole at dawn. Somewhere in the pile are the frames you actually care about: the leopard at 02:14, the herd of impala that walked past camera seven, the poacher's motorbike. **MegaDetector** is a free, open-source AI model that finds animals, people and vehicles in camera-trap images, so you can throw away the empty frames in hours instead of weeks and spend your attention on the pictures that matter.

This guide is for rangers, field researchers, students and landowners who have thousands of camera-trap or trail-camera photos and want to sort them on their own laptop, with no cloud bill and no images leaving the machine. You do not need to be a programmer: there is a point-and-click route the whole way. If you can type a few commands into a terminal, there is a second route that gives you more control and a tidy spreadsheet at the end. By the time you finish, you will be able to go from memory card to a CSV of detections per site and day, with species labels you have checked yourself and simple charts of when each animal is active.

## Why Most Camera-Trap Photos Are Empty

A camera trap fires when its passive infrared sensor sees a change in heat and movement. Warm grass in the afternoon sun, a swaying branch, a passing cloud shadow or a bird that leaves the frame before the shutter opens can all trigger it. Many cameras also take a burst of three to five photos for every trigger. The result is predictable: in a typical deployment a large share of your frames contain nothing of interest, and the share is often highest at open, sunny or windy sites.

Looking at every one of those empty frames by hand is the slowest, most boring part of camera-trap work, and boredom causes mistakes. Tired eyes miss the small duiker at the edge of the frame. The goal of this workflow is not to replace your judgement but to move it to where it counts: let the model sort out the obvious empties, then check its decisions with a sample, and spend your time on the animals.

## Detector or Classifier: Know What Each Model Does

Two different kinds of model are involved, and mixing them up causes most of the confusion people have with these tools.

A **detector** answers the question "is there something here, and where?" MegaDetector looks at each photo and draws boxes around anything it thinks is an animal, a person or a vehicle, with a confidence score between 0 and 1 for each box. It does not know whether the animal is a lion or a warthog. That narrow job is exactly why it works so well across countries and habitats: an animal-shaped thing looks like an animal-shaped thing in Tanzania, Canada or Borneo.

A **species classifier** answers "which animal is this?" It is trained on a list of species and works best on images from places and species it has seen in training. **SpeciesNet**, released by Google, is a classifier designed to work together with MegaDetector: it covers more than 2,000 labels, including species, broader groups such as "felidae", and non-animal labels such as "blank" and "vehicle". There are also regional classifiers trained for particular parts of the world.

The order matters. You run the detector first to separate empty frames, people and vehicles, then run the classifier only on what is left. Treat the detector's output as reliable after you have checked it, and treat species labels as suggestions that a person confirms.

## Set Up Your Folders Before You Touch Any AI

The most useful thing you will do all week takes ten minutes and involves no AI at all. Every tool in this workflow, and every chart at the end, depends on knowing where and when each photo was taken. Build that into your folder names before you copy a single file.

Use one folder per site, one per camera inside it, and one per card collection inside that:

```
CameraTraps_2026/
  SITE03/
    CAM07/
      2026-11-14/
        IMG_0001.JPG
        IMG_0002.JPG
```

### Rules for Folder and File Names

- Use short codes with no spaces: `SITE03`, `CAM07`, not "Near the big fig tree".
- Name the card-collection folder with the date you pulled the card in year-month-day order, so folders sort correctly.
- Never rename the image files themselves. Camera file names repeat across cards, which is fine because the folder path makes each one unique.
- Keep a separate deployment sheet with one row per camera: site code, camera code, GPS position, date set, date collected and anything unusual (camera knocked over, elephant interest, flooded).
- Copy cards to your laptop and to a second drive before you process anything. Work on the copy, never the only original.

### Check the Camera Clock

On the day you set or collect a camera, photograph your phone screen showing the current time. Later you can compare the photo's timestamp with the time on the screen and see whether the camera clock drifted or was set wrongly. A camera set to the wrong year, or still on factory time after a battery change, will quietly ruin your activity charts.

## Step One: Install the Tools

There are two routes. Pick the one that fits you; the steps after this one work the same way in both.

### Route A: The AddaxAI Desktop App (No Code)

**AddaxAI** (previously called EcoAssist) is a free, open-source desktop application that runs MegaDetector and species classifiers on your own computer through a point-and-click interface. It runs on Windows, macOS and Linux. Download the installer from the official AddaxAI page at addaxdatascience.com, install it, and open it. The first time you choose a model, the app downloads the model file, so do that step while you still have internet; after that it works offline in the field.

In the app you choose an image folder, pick a detection model, optionally pick a species classifier for your region (SpeciesNet is one of the options), and start the run. Its post-processing options can copy files into separate folders by result, draw boxes on copies of the images and export your results. If you use Timelapse for review, start AddaxAI from inside Timelapse, which is what the Timelapse documentation recommends.

### Route B: The megadetector Python Package (For Coders)

If you are comfortable with a terminal, the `megadetector` Python package gives you the same models plus scripts for every step in this guide. The project's user guide sets up a fresh environment with Python 3.11. Using conda or mamba:

```bash
mamba create -n megadetector python=3.11 pip -y
mamba activate megadetector
pip install --upgrade megadetector
pip install speciesnet
```

The model weights download automatically the first time you name a model in a command. Two model families are worth knowing. The MegaDetector user guide recommends **MDv5a** (the most widely used and studied version) or **MDv1000-redwood** (its most accurate model), and advises against the smaller, faster MDv1000 variants unless you have a specific need. Microsoft's separate PyTorch-Wildlife framework distributes a **MegaDetector v6** family of smaller, faster models. Whichever you pick, write the model name and version in your notes, because confidence scores from different versions are not comparable.

## Step Two: Run Detection on a Test Folder

Never start with all forty thousand photos. Pick one camera folder with a few hundred images, ideally one you know well, and run the detector on that first. You are checking that the install works, getting a feel for speed, and creating the material for Step Three.

In AddaxAI, choose the folder, choose the detection model and press start. With the Python package, the batch command looks like this:

```bash
python -m megadetector.detection.run_detector_batch MDV5A "CameraTraps_2026/SITE03/CAM07" "results/cam07_md.json" --output_relative_filenames --recursive --checkpoint_frequency 10000 --quiet
```

`--recursive` goes into subfolders, `--output_relative_filenames` keeps paths short and portable, and `--checkpoint_frequency` saves progress so a crash does not cost you a night's work. If the run stops, the user guide's advice is to run the same command again with `--resume_from_checkpoint auto` added.

The output is a single JSON file in the MegaDetector output format: one entry per image, each with a list of detections. Every detection has a category (animal, person or vehicle), a confidence score and a box given as fractions of the image width and height. Images where nothing was found have an empty list. This file is what Timelapse, AddaxAI and the scripts below all read, so keep it next to your images and never edit it by hand.

## Step Three: Choose a Confidence Threshold by Checking 200 Photos

Every detection comes with a confidence score. The **threshold** is the score above which you accept a detection. Set it too high and you lose real animals; set it too low and you keep thousands of empty frames that the model was unsure about. The MegaDetector code uses 0.2 as the typical threshold for MDv5 and 0.3 for MDv1000-redwood, but those are starting points, not answers. The right number depends on your cameras, your habitat and your species, and the only way to find it is to look.

Two plain-language ideas help here:

- **Recall** asks: of all the photos that really contain an animal, how many did the model keep? Low recall means animals are being thrown away.
- **Precision** asks: of all the photos the model kept as "animal", how many really contain one? Low precision means you still look at a lot of empty frames.

For most ecological work, losing a rare animal is worse than looking at some extra grass, so you usually favour recall.

### How to Run the 200-Photo Check

1. From your test folder, pick 200 photos at random, including some the model marked as empty and some it marked as animal.
2. Look at each photo yourself and write down the truth in a small spreadsheet with two columns: `filename` and `truth` (animal, person, vehicle or empty).
3. For each candidate threshold (for example 0.1, 0.2, 0.3 and 0.5), count how many true animal photos fall below it (missed animals) and how many empty photos stay above it (false alarms).
4. Pick the highest threshold that misses nothing you would regret losing, and write it down.

A short script does the counting once you have your hand labels:

```python
import json
import pandas as pd

md = json.load(open("results/cam07_md.json"))
best = {im["file"]: max([d["conf"] for d in im.get("detections") or []], default=0.0)
        for im in md["images"]}

truth = pd.read_csv("hand_check_200.csv")  # columns: filename (as in the JSON), truth
truth["score"] = truth["filename"].map(best)

for t in [0.1, 0.2, 0.3, 0.5]:
    kept = truth["score"] >= t
    missed = ((truth["truth"] != "empty") & ~kept).sum()
    false_alarms = ((truth["truth"] == "empty") & kept).sum()
    print(f"threshold {t}: missed {missed}, false alarms {false_alarms}")
```

Look closely at the misses. A tiny bird at the edge of the frame may not matter for a mammal survey. A leopard's tail in the corner does. Pole pole ndio mwendo, slowly is the way: an hour spent here saves you from trusting a number that throws away the animals you came for.

## Step Four: Separate Empty Frames, People and Vehicles

Once you trust your threshold, run the detector over all your folders (overnight is fine), then sort the results. With the Python package, run the same batch command as in Step Two on the top folder, `CameraTraps_2026`, writing `results/all_md.json`, and keep `--output_relative_filenames`: the sorting and species scripts below need paths relative to that top folder. The goal is three piles you treat differently: empty frames you can set aside, animals that go on to species labelling, and people and vehicles that need care.

In AddaxAI, use the post-processing option that separates files into folders by detection. With the Python package, the `separate_detections_into_folders` script copies, rather than moves, each image into folders named `animals`, `people`, `vehicles` and `empty` based on your thresholds (images with more than one kind go into combined folders such as `animal_person`), keeping the original folder paths inside each:

```bash
python -m megadetector.postprocessing.separate_detections_into_folders "results/all_md.json" "CameraTraps_2026" "Sorted_2026" --animal_threshold 0.2 --human_threshold 0.2 --vehicle_threshold 0.2
```

Do not delete the "empty" pile straight away. Keep it on a backup drive until your project is written up, and skim a random handful of empties from every camera; a camera aimed slightly too high or a lens fogged by morning dew can produce a run of missed animals at one site only.

### Photos of People: Privacy First

Camera traps photograph rangers, researchers, herders, tourists and sometimes people who did not know a camera was there. Decide your rule before you open the person folder, and write it down: in many projects, photos of people are deleted unless they are needed for law enforcement or safety, and the ones that are kept are blurred before anyone outside the core team sees them. AddaxAI includes an option to blur people in images. Never post camera-trap photos of identifiable people online, and follow your organisation's and your country's rules on personal data.

## Step Five: Add Species Labels and Review Them in Timelapse

Now you put names on the animals. In AddaxAI, choose a species classifier when you set up the run; pick one trained for your region, or SpeciesNet for broad coverage. With the Python package, the `run_md_and_speciesnet` script runs MegaDetector and SpeciesNet together and writes the result in the MegaDetector format that Timelapse reads:

```bash
python -m megadetector.detection.run_md_and_speciesnet "CameraTraps_2026" "results/all_species.json" --country TZA --detections_file "results/all_md.json"
```

`--detections_file` reuses the detections you already ran in Step Four, so MegaDetector does not run a second time; leave it out and the script runs both models from scratch.

The `--country` option takes a three-letter ISO country code and turns on **geofencing**, which stops the model predicting animals that do not live in your country. Without it, SpeciesNet's own documentation warns it may predict a kangaroo for a photo from England. When the classifier is not confident about a species, it falls back to a broader group, such as a family, or to "unknown". That is a feature, not a failure: a correct "antelope family" is more useful than a confident wrong species.

### Reviewing Labels in Timelapse

**Timelapse** is a free, open-source Windows application for reviewing and tagging camera-trap images. It loads your image folder and the recognition file, shows the boxes on each photo, and lets you select images by what was recognised, such as all images with a person or all images labelled as a particular species. Use it to:

- Go through every label for rare or important species one by one.
- Spot-check a random sample of common species from each site.
- Correct wrong labels and fill in counts and notes in your own data fields.
- Pay extra attention to night images, close-ups, partial animals and look-alike species such as different small antelopes.

The species label in your final data should always be the one a person confirmed, with the model's suggestion kept alongside for reference.

## Step Six: Export a CSV of Detections per Site and Day

Now turn the JSON file into a spreadsheet. AddaxAI can export its results to a spreadsheet file. With the Python package, `generate_csv_report` writes one row per image and category, with columns for the file name, date and time, detection category, confidence, species label and count:

```bash
python -m megadetector.postprocessing.generate_csv_report "results/all_species.json" --output_file "results/detections.csv" --datetime_source "CameraTraps_2026" --folder_level_columns 0,1,2
```

`--datetime_source` reads the date and time from each photo's EXIF data, and `--folder_level_columns 0,1,2` turns the first three folder levels into columns named `folder_level_00`, `folder_level_01` and `folder_level_02`, which with the layout from earlier are your site, camera and card-collection date. Images with no detection above the threshold get a single row marked "empty", which you need for camera effort later. Open the file once and look at the species labels and the date format before you write any analysis code.

## Step Seven: Simple Counts and Activity Charts with pandas

With a clean CSV you can answer the questions that matter: which species, at which sites, how often and at what time of day. The snippet below groups repeated photos of the same species at the same camera into independent events, counts events per site and day, and draws an activity chart by hour:

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/detections.csv")
df = df.rename(columns={"folder_level_00": "site", "folder_level_01": "camera"})
df["time"] = pd.to_datetime(df["datetime"], format="%Y:%m:%d %H:%M:%S", errors="coerce")
animals = df[(df["detection_category"] == "animal") & df["time"].notna()].copy()
animals["species"] = animals["classification_category"].fillna("unknown")

# A new event starts when the same species is seen at the same camera after a 30-minute gap
animals = animals.sort_values(["site", "camera", "species", "time"])
gap = animals.groupby(["site", "camera", "species"])["time"].diff()
animals["event"] = (gap.isna() | (gap > pd.Timedelta(minutes=30))).cumsum()
events = animals.groupby("event").agg(site=("site", "first"), species=("species", "first"),
                                      time=("time", "first"), max_count=("count", "max"))

per_day = events.groupby(["site", events["time"].dt.date.rename("date"), "species"]).size().rename("events")
per_day.to_csv("results/events_per_site_day.csv")

events[events["species"] == "impala"]["time"].dt.hour.value_counts().sort_index().plot(kind="bar")
plt.xlabel("Hour of day"); plt.ylabel("Independent events"); plt.title("Impala activity")
plt.savefig("results/impala_activity.png", dpi=150)
```

EXIF times are stored as `2026:11:14 02:14:07`, with colons in the date, which is why the format string is spelled out. The 30-minute gap is a common convention, not a law; choose a value that suits your species and report it. Replace "impala" with a label exactly as it appears in your CSV. For a fair comparison between sites, divide event counts by **camera-trap nights**, the number of nights each camera was actually working, taken from your deployment sheet.

## Cost and Speed: CPU, GPU and Overnight Batches

Everything in this guide is free to run, and the only real cost is time on your computer. The MegaDetector user guide gives rough figures: a decent laptop CPU processes something like 30,000 to 50,000 images a day, while a dedicated deep learning GPU handles roughly 300,000 to 1,000,000 a day. Very large images run more slowly, and a slow external drive can become the bottleneck.

In practice, that means:

- **On a laptop without a GPU**, run detection overnight, one site per night, with checkpoints turned on. Plug in the charger and turn off sleep mode.
- **On a computer with an NVIDIA GPU or a recent Mac**, check that the tool is actually using it. The `megadetector` and `speciesnet` documentation both include a GPU test and instructions for reinstalling PyTorch if the GPU is not detected.
- **Run the detector once and keep the JSON.** Changing your threshold, re-sorting folders or re-exporting the CSV reads the saved results and takes seconds; only a new model needs a new run.
- **Run the species classifier only on the images that need it.** The combined script and AddaxAI already skip empty frames, which saves a large share of the work.

If you have more photos than your machine can handle in a reasonable time, contact the MegaDetector project through the email address in its documentation before you pay for cloud computing; its maintainers have offered to help conservation users process large collections.

## Common Mistakes

**Counting one burst as many animals.** A single impala walking past a camera can produce fifteen photos in two minutes. If you count photos instead of independent events, busy cameras and slow-moving animals will look far more common than they are. Always group photos into events, as in Step Seven, and record the maximum number of animals seen in one frame rather than adding them up.

**Ignoring timestamp drift.** A camera whose clock was reset to the factory date after a battery change will put all its photos in the wrong year, and a camera that runs a few minutes fast every week will slowly shift your activity patterns. Compare the phone-screen photo with the EXIF time for every card, and correct the times before you export.

**Setting the threshold too low "to be safe".** A very low threshold keeps every blowing leaf and sunlit rock, so you end up looking at almost everything again and the whole workflow loses its point. Use the 200-photo check to find the number that keeps your animals without flooding you with false alarms.

**Trusting species labels without review.** Species classifiers make confident mistakes, especially at night, at close range, on partial animals and on species that are rare in their training data. Review every label for the species your report depends on.

**Mixing model versions.** Confidence scores from MDv5, MDv1000 and MDv6 sit on different scales. If you change model halfway through a project, redo the 200-photo check and note which images were processed with which version.

**Repeated false detections at one camera.** A rock or stump that looks like an animal will be detected in hundreds of frames at the same camera. The MegaDetector repository includes repeat detection elimination tools for finding and removing these; at minimum, spot-check any camera that seems to have an animal in every frame.

## Action Checklist

- [ ] Copy every memory card to the laptop and to a second drive.
- [ ] Organise folders as site, camera and card-collection date.
- [ ] Fill in the deployment sheet, including GPS and working dates for each camera.
- [ ] Photograph a phone clock when setting and collecting each camera.
- [ ] Install AddaxAI or the megadetector package and download the model while online.
- [ ] Run detection on one test folder and keep the JSON file.
- [ ] Label 200 random photos by hand and choose a confidence threshold.
- [ ] Run detection on everything, overnight if needed, with checkpoints on.
- [ ] Separate empty, animal, person and vehicle images, keeping the empties on backup.
- [ ] Delete or blur photos of people according to your written rule.
- [ ] Add species labels with geofencing turned on.
- [ ] Review labels in Timelapse, every one for key species and a sample of the rest.
- [ ] Export the CSV and check species labels and date formats.
- [ ] Group photos into independent events and count them per site and day.
- [ ] Divide by camera-trap nights before comparing sites.

## Key Takeaways

- MegaDetector finds animals, people and vehicles; species classifiers such as SpeciesNet name the animals. Run the detector first.
- Good folder names and a checked camera clock make every later step easier and your charts trustworthy.
- AddaxAI gives you the whole workflow without code; the megadetector Python package gives you scripts for every step.
- Choose your confidence threshold by checking about 200 of your own photos, favouring recall when rare species matter.
- Handle photos of people with care: delete or blur them according to a rule you write down first.
- Treat species labels as suggestions until a person has reviewed them in a tool like Timelapse.
- Count independent events, not photos, and compare sites using camera-trap nights.
- Everything runs on your own computer for free; a laptop CPU managing tens of thousands of images a day is enough for many projects if you run it overnight.

## Wrapping Up

Sorting camera-trap photos used to mean weeks of clicking through empty frames. With MegaDetector doing the first pass on your own laptop, you can move from memory card to a species spreadsheet in a few days, and spend your time on the part that needs a human: checking the model's choices, confirming species and thinking about what the animals are telling you. Start small this week. Take one camera folder, set up your folders, run the detector and do the 200-photo check. Once that works, the rest of your season's photos are just a few overnight runs away.
