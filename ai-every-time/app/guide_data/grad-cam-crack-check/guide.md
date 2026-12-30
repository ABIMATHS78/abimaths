## Introduction to Asking a Model Where It Looked

Here is a drone photo of a sandstone wall at a survey site. Our crack classifier says "crack, 97 percent". The photo really does show a crack, so the model is right. But when we put a Grad-CAM heatmap over the photo, the bright red patch is not on the crack at all. It sits on the dark triangle in the bottom-left corner: the shadow of the drone itself, because most of the crack photos in the training set had been flown in the late afternoon. The model had learned "dark corner means crack". It was right for the wrong reason, and on the next site, flown at noon, it would have missed half the damage.

That is the whole point of this guide. Accuracy tells you how often a model is right. A heatmap is one way to ask **why**, and a few cheap tests tell you whether to believe the answer. You will train a small crack or no-crack classifier, produce Grad-CAM heatmaps with the open-source `pytorch-grad-cam` library, read them on correct, wrong and borderline images, run two sanity checks that prove the maps are not decoration, hunt for shortcut learning, fix it with better data, and finish with what you may and may not claim in a report.

### Who This Guide Is For

This guide is for machine learning engineers, inspection teams and students who already train image classifiers in PyTorch and now need to trust them, or explain them to an engineer who signs off on a wall, a bridge or a dam.

### Prerequisites

* Python 3.10 or newer, PyTorch and torchvision, plus `grad-cam` (version 1.5.7 when this was written) and `scipy`
* Comfort with a basic training loop, `DataLoader` and transfer learning
* A crack dataset: your own drone tiles, or the public [Concrete Crack Images for Classification](https://data.mendeley.com/datasets/5y9wdsg2zt/2) set, which has 40,000 RGB images of 227 x 227 pixels, half with cracks and half without, cut from photos of university buildings
* A CPU is enough for everything here if you train on a few thousand images; a GPU makes it quicker

### The Outcome You Will Achieve

You will have four small scripts (`train.py`, `cam.py`, `sanity.py`, `shortcut.py`), heatmaps sorted into right, wrong and borderline cases, and two sanity-check results you can paste into a report.

## Why Accuracy Is Not Enough

A crack classifier learns whatever separates the two folders of training images most easily. Usually that is the crack. Sometimes it is something that happens to travel with cracks in your data:

* **Shadows.** Inspections of damaged walls flown at a different time of day, or at closer range, so the drone or the scaffold casts a shadow in the frame.
* **Watermarks and overlays.** One camera or one contractor stamps a date or logo in the corner, and that contractor happened to photograph the damaged sections.
* **Image borders.** Crack tiles cropped from the edge of a photo carry a black padding strip; clean tiles come from the middle.
* **Surface texture.** All the cracked examples come from old, weathered render, so "rough texture" becomes "crack".

Researchers call this **shortcut learning**: a model uses a rule that works on the test set but not on the problem you care about. The test set usually shares the shortcut, so accuracy looks excellent until a new site, season or camera removes it.

Grad-CAM gives you an early look. It is not proof on its own, which is why the sanity checks in Step 4 matter as much as the heatmaps.

## How Grad-CAM Works in Plain Words

A convolutional network such as ResNet-18 turns a 224 x 224 photo into a stack of small feature maps in its last convolutional block: 512 maps of 7 x 7 cells. Each map lights up for some pattern it has learned, perhaps thin dark lines, perhaps edges between light and shadow.

Grad-CAM, introduced by Selvaraju and colleagues in 2017, asks one question of each map: if this map were a little stronger, how much would the "crack" score rise? That is the gradient of the crack score with respect to the map. Grad-CAM averages each map's gradient into one weight, adds the maps up using those weights, keeps only the positive part, and stretches the 7 x 7 result back to the photo's size. Red means "these regions pushed the score towards crack".

Three things follow, and you will meet each one later:

1. The map is **coarse**. Seven by seven cells over a 224-pixel tile means each cell covers about 32 pixels. A hairline crack will light up as a wide blob around it, not a thin line.
2. The map is **class-specific**. You choose which class to explain. Asking "why crack?" and "why no crack?" gives different maps.
3. The map shows **what raised the score**, not what the model "understands". A bright patch is a correlation inside the network, nothing more.

## Step 1: Train a Small Crack Classifier

Organise your tiles in two folders per split. Torchvision's `ImageFolder` sorts class names alphabetically, so `crack` becomes class 0 and `no_crack` class 1.

```text
data/
  train/crack/  train/no_crack/
  val/crack/    val/no_crack/
```

If your tiles come from your own drone photos, split by **flight or wall**, never by tile. Neighbouring tiles from one photo share light, texture and camera, so a random tile split leaks the answer into validation. The public dataset was cut from 458 photos, so the same caution applies there.

```python
# train.py
import torch
from torch import nn
from torchvision import datasets, models, transforms

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

tfm_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(), norm,
])
tfm_eval = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])

train_ds = datasets.ImageFolder("data/train", transform=tfm_train)
val_ds = datasets.ImageFolder("data/val", transform=tfm_eval)
print(train_ds.class_to_idx)  # {'crack': 0, 'no_crack': 1}

train_dl = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True)
val_dl = torch.utils.data.DataLoader(val_ds, batch_size=64)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(5):
    model.train()
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
            total += len(y)
    print(f"epoch {epoch}: val accuracy {correct / total:.3f}")

torch.save(model.state_dict(), "crack_resnet18.pt")
```

On the public dataset this kind of model reaches very high validation accuracy within a few epochs. Be suspicious: a near-perfect score on an easy, uniform test set says little about a weathered wall seen from a drone.

## Step 2: Produce Your First Heatmaps

Install the library with `pip install grad-cam`; you import it as `pytorch_grad_cam`. For a ResNet, the usual target layer is the last block, `model.layer4[-1]`.

```python
# cam.py
import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

CRACK = 0  # from train_ds.class_to_idx

def load_model(path="crack_resnet18.pt"):
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()

tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def explain(model, path, target_class=CRACK):
    img = Image.open(path).convert("RGB").resize((224, 224))
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    x = tfm(img).unsqueeze(0)
    with torch.no_grad():
        p_crack = torch.softmax(model(x), dim=1)[0, CRACK].item()
    with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(target_class)])[0]
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    return p_crack, heat, overlay

if __name__ == "__main__":
    import sys
    model = load_model()
    for path in sys.argv[1:]:
        p, heat, overlay = explain(model, path)
        out = path.replace(".jpg", "_cam.png").split("/")[-1]
        Image.fromarray(overlay).save(out)
        print(f"{path}: P(crack)={p:.2f} saved {out}")
```

Run it on a handful of validation tiles:

```bash
python cam.py data/val/crack/00001.jpg data/val/crack/00002.jpg data/val/no_crack/00003.jpg
```

Two details people miss. First, always pass `targets` explicitly. If you leave it out, the library explains whichever class scored highest, so a "no crack" tile gets a "why no crack" map and your comparison is mixed up. Second, `heat` is already scaled to the range 0 to 1 for each image, so every map has a red patch somewhere, even when the model's crack probability is tiny. Always print the probability next to the map.

## Step 3: Read Maps on Right, Wrong and Borderline Images

Do not look at ten random heatmaps and nod. Sort your validation results into groups first, then pick five to ten examples from each:

| Group | How to pick | What a healthy map looks like | Warning sign |
|---|---|---|---|
| Confident and right | P(crack) above 0.9 on true cracks | Heat follows the crack line | Heat in a corner, on a shadow or a stamp |
| Confident and wrong | False alarms above 0.9 and misses below 0.1 | Heat on something crack-like: a joint, a cable, a stain | Heat on the same spot in every false alarm |
| Borderline | P(crack) between 0.4 and 0.6 | Weak, split heat on faint features | Heat on borders or texture only |
| Clean walls, "why crack?" | True no-crack tiles, target CRACK | Faint, scattered heat | A strong blob, which shows what would tip it |

Give each reviewed map one of three labels:

* **Right for the right reason.** The prediction is correct and the heat sits on the crack. This is what you hope most maps look like.
* **Right for the wrong reason.** Correct prediction, but the heat sits on a shadow, a watermark, a border or a patch of texture. This is the dangerous group, because accuracy hides it.
* **Wrong.** The prediction is wrong. Here the map often explains the mistake: a mortar joint, a black cable, a bird dropping streak, a hairline crack too fine for the 7 x 7 map.

On sandstone walls, many false alarms land on the straight, dark joints between blocks. A pattern like that tells you what to collect next: no-crack tiles full of joints.

### Tips for Honest Reading

* Review maps **blind** where you can: hide the label, write down what the map seems to look at, then reveal the label.
* Write the reason in a spreadsheet column, not just in your head. Counting "shadow" twenty times is how a hunch becomes a finding.
* If cracks are thin, try `target_layers=[model.layer3[-1]]` too. Its 14 x 14 grid gives sharper but noisier maps. Report which layer you used.

## Step 4: Two Sanity Checks Before You Believe Any Map

In 2018, Adebayo and colleagues published "Sanity Checks for Saliency Maps". They showed that some popular saliency methods produce convincing pictures that barely change when the model's weights are scrambled. Those pictures were mostly showing edges in the input image, not the model's reasoning. Grad-CAM passed their tests, but your model, layer and settings are not theirs, so run the two checks yourself. They take minutes.

### Check A: Weight Randomisation

Re-initialise the network from the top down, block by block, and recompute the maps. If the maps really depend on what the model learned, they should change a lot as soon as the learned weights are gone.

```python
# sanity.py
import copy
import glob
import numpy as np
from scipy.stats import spearmanr
from cam import load_model, explain

def randomise_from_top(model, n_blocks):
    """Re-initialise the last n_blocks of the network, top first."""
    m = copy.deepcopy(model)
    blocks = [m.fc, m.layer4, m.layer3, m.layer2, m.layer1]
    for block in blocks[:n_blocks]:
        for layer in block.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
    return m.eval()

def similarity(a, b):
    if a.std() == 0 or b.std() == 0:
        return 0.0  # a flat map shares nothing with a real one
    return spearmanr(a.ravel(), b.ravel())[0]

model = load_model()
paths = sorted(glob.glob("data/val/crack/*.jpg"))[:20]
base = [explain(model, p)[1] for p in paths]

for n in range(1, 6):
    rnd = randomise_from_top(model, n)
    sims = [similarity(b, explain(rnd, p)[1]) for b, p in zip(base, paths)]
    print(f"randomised top {n} block(s): mean Spearman {np.mean(sims):.2f}")
```

Spearman correlation compares the ranking of pixels in two maps: 1 means the same ordering, 0 means unrelated. What you want to see is the similarity falling towards zero (or even below it) once the top blocks are randomised: the map breaks up, then collapses to noise. A randomised network can also give a completely flat map; the code counts that as no similarity, which is fair. What should worry you is a similarity that stays high, say above 0.5, after most of the network is random. Then your maps are mostly reflecting the input image, and you should not use them as evidence.

### Check B: Label Shuffle

Copy `train.py`, shuffle the training labels so they have no relation to the images, and train until the model fits the training set as well as it can. It has learned nothing real about cracks. Then compute maps from this model on the same validation tiles and compare them with your real model's maps using the same `similarity` function.

```python
# in a copy of train.py, right after creating train_ds
import random
random.seed(0)
labels = [y for _, y in train_ds.samples]
random.shuffle(labels)
train_ds.samples = [(path, y) for (path, _), y in zip(train_ds.samples, labels)]
train_ds.targets = labels
```

Use a few thousand training images and more epochs for this one, and save the weights under a different name. If the shuffled-label maps look just as "crack-shaped" as the real ones, the maps are not telling you about learning.

| Check | What you change | Pass | Fail |
|---|---|---|---|
| A. Weight randomisation | Re-initialise blocks, top down | Similarity drops towards 0 | Similarity stays high |
| B. Label shuffle | Train on shuffled labels | Maps differ from the real model's | Maps look the same |

Write both results in your report, with the number of images used.

## Step 5: Hunt for Shortcuts

Looking at maps finds suspects. Two simple measurements turn suspects into evidence.

### Measure Where the Heat Sits

If you suspect borders or a corner, compute how much of each map's weight sits there, and compare it with how much of the image that region covers.

```python
# shortcut.py
import glob
import numpy as np
import torch
from PIL import Image, ImageDraw
from cam import load_model, explain, tfm, CRACK

def border_share(heat, width=20):
    """Share of the heatmap's total weight in a strip around the edge."""
    inner = heat[width:-width, width:-width].sum()
    return 1 - inner / (heat.sum() + 1e-8)

def add_shadow(img):
    """Paint a dark triangle in the bottom-left corner, like a drone shadow."""
    img = img.copy()
    ImageDraw.Draw(img).polygon([(0, 224), (0, 120), (110, 224)], fill=(70, 70, 75))
    return img

def p_crack(model, img):
    with torch.no_grad():
        return torch.softmax(model(tfm(img).unsqueeze(0)), 1)[0, CRACK].item()

model = load_model()

shares = []
for path in sorted(glob.glob("data/val/crack/*.jpg"))[:40]:
    p, heat, _ = explain(model, path)
    if p > 0.5:
        shares.append(border_share(heat))
print(f"mean border share on crack predictions: {np.mean(shares):.2f}")
```

A 20-pixel strip around a 224-pixel tile covers about a third of the area (1 - (184/224)², roughly 0.33). If the strip holds much more than a third of the heat, the model is leaning on the edges. Swap in a mask of the watermark region or the shadow region to test those.

### Intervene: Add the Suspect and Watch the Score

The strongest test is to change the image yourself. Add the suspected shortcut to clean walls, and remove it from cracked ones, then watch the prediction.

```python
before, after = [], []
for path in sorted(glob.glob("data/val/no_crack/*.jpg"))[:40]:
    img = Image.open(path).convert("RGB").resize((224, 224))
    before.append(p_crack(model, img))
    after.append(p_crack(model, add_shadow(img)))
print(f"no-crack walls, mean P(crack): {np.mean(before):.2f} -> {np.mean(after):.2f} with a shadow")
```

If a painted shadow on a clean wall pushes the crack probability up sharply, you have found a shortcut, and you can show it with numbers instead of pictures. Do the same with a pasted watermark, a black border strip, or a crop that removes one. A model that uses the crack should barely react.

### A Second Opinion from the Data

Add metadata columns to your tile list (flight time, camera, contractor, has_shadow, has_border) and compute accuracy for each group. A model that scores far better on tiles with shadows than without tells the same story as the heatmaps.

## Step 6: Fix It with Data, Then Check Again

You cannot fix a shortcut by explaining it. You fix it by making the shortcut useless for predicting the label.

| Shortcut | Data fix | Training-time help |
|---|---|---|
| Drone or scaffold shadow | Collect crack tiles without shadow and clean tiles with shadow; fly at varied times | Random shadow augmentation on both classes |
| Watermark or date stamp | Crop or mask stamps before tiling; ask contractors for unstamped originals | None needed once removed at source |
| Black border padding | Pad or crop both classes the same way; drop edge tiles | Random crops so borders appear in both classes |
| One weathered surface type | Add clean tiles from old, rough walls and cracked tiles from smooth ones | Colour and contrast jitter |
| Mortar joints read as cracks | Add many no-crack tiles full of joints | Hard-negative mining from the false alarm list |

The rule behind every row: the suspect feature must appear in **both** classes, at similar rates. Augmentation helps, but real examples beat synthetic ones, so plan the next flight to collect what is missing.

After retraining, repeat the whole loop:

1. Validation accuracy on a split by flight or wall, not by tile.
2. Accuracy per metadata group, including the group that used to fail.
3. The intervention test: the painted shadow should no longer move the score much.
4. A fresh sample of maps in each of the three labels, reviewed blind.
5. Both sanity checks on the new model.

If accuracy drops a little after the fix, do not panic: the old number included free points from the shortcut.

## Step 7: What You May and May Not Claim

Heatmaps are persuasive pictures, which makes them easy to over-sell.

| You may say | You should not say |
|---|---|
| "For these 40 reviewed tiles, the Grad-CAM heat mostly fell on the visible crack." | "The model understands cracks." |
| "Adding a painted shadow raised P(crack) on clean walls, so the model used shadows as a cue." | "The heatmap proves the model is correct." |
| "Maps changed strongly when weights were randomised and after training on shuffled labels." | "The red area is the exact location and width of the crack." |
| "The map is coarse (7 x 7 cells), so hairline cracks appear as broad regions." | "No heat on a region means the model ignored it." |

Also state the method, library version, target layer, class explained and number of images reviewed. Keep the limits of saliency maps in view:

* They show correlation inside the network, not cause in the world. Use interventions for causal statements.
* They are coarse and can miss fine features entirely.
* Different methods, layers and settings give different maps for the same image.
* A clean-looking map on a few images does not certify the whole model. It is one piece of evidence next to per-group metrics and field tests.
* A heatmap is not a crack measurement. If you need location and width, train a segmentation model and measure with it.

## Common Mistakes to Avoid

* **Explaining the wrong class.** Leaving `targets` out explains the top class, not "crack". Always set it.
* **Reading the colour scale as confidence.** Every map is scaled to 0 to 1. Print the probability next to it.
* **Picking pretty examples.** Sample from right, wrong and borderline groups, and review blind.
* **Skipping the sanity checks.** Without them, a heatmap might be showing image edges, not your model.
* **Splitting tiles at random.** Tiles from one photo in both splits hide shortcuts and inflate accuracy.
* **Fixing with augmentation alone.** Synthetic shadows help, but plan real data collection too.
* **Claiming too much.** "Looks at the crack on reviewed images" is honest; "understands cracks" is not.

## Action Checklist

- [ ] Split tiles by flight or wall, not by tile
- [ ] Train the classifier and record validation accuracy
- [ ] Generate maps with `targets` set and the probability printed
- [ ] Review 5 to 10 maps each from right, wrong and borderline groups, blind
- [ ] Label each map: right for the right reason, right for the wrong reason, or wrong
- [ ] Run weight randomisation and label shuffle checks; save both results
- [ ] Measure border share and run intervention tests for each suspect
- [ ] Compute accuracy per metadata group
- [ ] Fix shortcuts with data so suspects appear in both classes
- [ ] Repeat every check on the retrained model
- [ ] Write the report with method, layer, sample size and limits

## Key Takeaways

* High accuracy can hide a model that is right for the wrong reason.
* Grad-CAM shows which regions pushed the crack score up, on a coarse grid, for the class you choose.
* Weight randomisation and label shuffle checks prove your maps depend on what the model learned.
* Heatmaps raise suspects; border-share measurements, interventions and per-group accuracy confirm them.
* Shortcuts are fixed with data that puts the suspect feature in both classes.
* Report what you tested, on how many images, and what the maps cannot show.

## Wrapping Up

A model will happily take the easiest pixels that separate your two folders. Grad-CAM lets you ask where it looked, the sanity checks tell you whether the answer means anything, and interventions turn a suspicion into evidence. Take your current classifier this week, run `cam.py` on twenty right, twenty wrong and twenty borderline tiles, and run both sanity checks before anyone reads a heatmap in a meeting. For the full list of methods and options, see the [pytorch-grad-cam repository](https://github.com/jacobgil/pytorch-grad-cam). Shway shway: slowly, slowly, and it flies.
