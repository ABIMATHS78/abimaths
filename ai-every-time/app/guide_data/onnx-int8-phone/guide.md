## Introduction: A Good Model That Will Not Fit

A model that needs a data centre is no use to a farmer near Ségou. Picture the usual story: you fine-tune an image classifier that spots disease on maize leaves, it scores well in your notebook, and then you try to put it on the phone the extension officer actually carries. It is a cheap Android handset with 2 GB of memory, a cracked screen, a solar charger in the bag and no signal for most of the day. The model file is too big for a quick download over a weak connection, every prediction takes a moment, and the battery drains faster than the sun can refill it.

The fix is not a new model. It is the same model, packed better. In this guide we take a trained PyTorch image classifier, export it to **ONNX**, run it with **ONNX Runtime**, and shrink it with **INT8 quantisation**: weights and activations stored as 8-bit integers instead of 32-bit floats. Then we prove, with numbers, that accuracy held.

That last step is the one people skip. Quantisation is a lossy squeeze, and sometimes it breaks a model completely while the file still loads and still returns answers. Every number in this guide came from running the code below, including two runs that failed badly. Those failures are the most useful part.

Make it small, make it work, make it last.

## Who This Guide Is For and What You Need

This guide is for machine learning engineers and developers who already have a trained image model (or can fine-tune one, as in transfer learning) and need it to run offline on modest hardware: phones, tablets, single-board computers.

You need:

- **Python 3.10 or newer** and a laptop. No GPU needed.
- **PyTorch** and **torchvision** for the model you trained.
- **ONNX** and **ONNX Runtime** for export, quantisation and inference.
- A **held-out test set** with labels, ideally photos taken in the field, not only from your training source.
- Around 200 extra unlabelled images from the same kind of source for **calibration**.

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision onnx onnxruntime pillow numpy sympy ml_dtypes
```

Note `sympy` and `ml_dtypes`: recent ONNX Runtime releases list them as optional extras, but the quantisation tools import them (`sympy` for shape inference in the pre-processing step) and stop with an import error if they are missing.

## The Plan in Five Steps

| Step | What you do | What you check |
|---|---|---|
| 1. Export | PyTorch model to `model.onnx` | ONNX output matches PyTorch |
| 2. Baseline | Run FP32 with ONNX Runtime | Size, latency, accuracy |
| 3. Quantise | Dynamic and static INT8 | The same three numbers |
| 4. Compare | Before/after table, per class | No class falls apart |
| 5. Ship | ORT format, phone app | Speed, memory and battery on the real device |

Keep one rule throughout: **the test set never changes**. Same images, same preprocessing, same metric for every version of the model, or the comparison means nothing.

## Step 1: Export the Model to ONNX

Start from your trained model. Here it is a torchvision **MobileNetV2** with a new final layer for your classes; swap in your own.

```python
import torch
import torchvision

NUM_CLASSES = 5  # for example: healthy, rust, blight, streak, other

model = torchvision.models.mobilenet_v2()
model.classifier[1] = torch.nn.Linear(model.last_channel, NUM_CLASSES)
model.load_state_dict(torch.load("maize_mobilenetv2.pt", map_location="cpu"))
model.eval()  # essential: fixes batch norm and switches dropout off

example = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    (example,),
    "model.onnx",
    input_names=["pixel_values"],
    output_names=["logits"],
    opset_version=18,
    dynamo=True,
    external_data=False,  # keep the weights inside one file
)
```

Three choices matter here:

- **`model.eval()`**. Export in training mode and you ship dropout and batch statistics into the phone.
- **A fixed input shape of 1 x 3 x 224 x 224.** A phone classifies one photo at a time, and a fixed shape keeps the graph simple for mobile runtimes. Since PyTorch 2.9 the `dynamo=True` exporter is the default; use its `dynamic_shapes` argument only if you really need variable batch sizes.
- **A recent opset.** Per-channel INT8 quantisation, which we use in Step 3, writes `DequantizeLinear` nodes with an `axis` attribute, and that needs opset 13 or later. We learned this the hard way: an older opset-12 model quantised without complaint and then refused to load with `Unrecognized attribute: axis for operator DequantizeLinear`. If you are given an old ONNX file, upgrade it first:

```python
import onnx
from onnx import version_converter

old = onnx.load("old_model.onnx")
new = version_converter.convert_version(old, 17)
onnx.checker.check_model(new)
onnx.save(new, "model.onnx")
```

Now prove the export is faithful. Run the same input through both and compare:

```python
import numpy as np
import onnxruntime as ort

x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    expected = model(x).numpy()

session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
got = session.run(None, {"pixel_values": x.numpy()})[0]

np.testing.assert_allclose(expected, got, rtol=1e-3, atol=1e-4)
print("Export matches PyTorch")
```

If this fails, stop and fix the export. Quantising a broken graph only hides the problem.

## Step 2: Measure the FP32 Baseline

Write the preprocessing once and reuse it for everything: evaluation, calibration and, later, the phone. It must match what you used in training. For our MobileNetV2 that is: resize the short side to 256, centre-crop 224, scale to 0-1, then normalise.

```python
import glob
import os
import time
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # use your training values
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def prep(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    im = im.crop((left, top, left + 224, top + 224))
    x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]  # HWC to NCHW, add batch

def load_test(folder, class_names):
    items = []
    for label, name in enumerate(class_names):
        for f in sorted(glob.glob(f"{folder}/{name}/*")):
            items.append((prep(f), label))
    return items
```

Then one function that measures all three numbers for any model file:

```python
def evaluate(model_path, test_items, threads=1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # phones: think 1-2 cores
    s = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name

    correct, per_class = 0, {}
    for x, y in test_items:
        pred = int(np.argmax(s.run(None, {name: x})[0]))
        correct += pred == y
        hit, total = per_class.get(y, (0, 0))
        per_class[y] = (hit + (pred == y), total + 1)

    x0 = test_items[0][0]
    for _ in range(20):  # warm-up
        s.run(None, {name: x0})
    times = []
    for _ in range(300):
        t = time.perf_counter()
        s.run(None, {name: x0})
        times.append((time.perf_counter() - t) * 1000)

    return {
        "size_mb": os.path.getsize(model_path) / 1e6,
        "latency_ms": float(np.median(times)),
        "accuracy": 100 * correct / len(test_items),
        "per_class": {k: 100 * h / t for k, (h, t) in per_class.items()},
    }
```

We use one thread and the **median** latency on purpose. A cheap phone will not give your app every core, and the median ignores the odd slow run when the laptop does something else.

## Step 3: Quantise to INT8, Two Ways

ONNX Runtime offers two kinds of post-training quantisation:

- **Dynamic**: weights become INT8 ahead of time; activation ranges are worked out on the fly for every input. No calibration data needed.
- **Static**: weights and activations both become INT8, with activation ranges measured in advance on a **calibration set**. The ONNX Runtime documentation recommends dynamic quantisation for RNNs and transformers and static quantisation for CNNs.

First run the pre-processing step the documentation recommends. It infers shapes and folds layers before quantising:

```python
from onnxruntime.quantization import (
    CalibrationDataReader, QuantFormat, QuantType,
    quantize_dynamic, quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

quant_pre_process("model.onnx", "model_prep.onnx")
```

Dynamic quantisation is one line:

```python
quantize_dynamic("model_prep.onnx", "model_dynamic.onnx",
                 weight_type=QuantType.QInt8)
```

Static quantisation needs a reader that hands over calibration images, one at a time, preprocessed exactly like the test set:

```python
class CalibrationReader(CalibrationDataReader):
    def __init__(self, files):
        self.files = iter(files)

    def get_next(self):
        f = next(self.files, None)
        return None if f is None else {"pixel_values": prep(f)}

calib_files = sorted(glob.glob("calibration/*.jpg"))[:200]

quantize_static(
    "model_prep.onnx",
    "model_static.onnx",
    CalibrationReader(calib_files),
    quant_format=QuantFormat.QDQ,     # QuantizeLinear/DequantizeLinear pairs
    per_channel=True,                 # one scale per output channel
    activation_type=QuantType.QInt8,  # signed 8-bit activations
    weight_type=QuantType.QInt8,      # signed 8-bit weights
)
```

The calibration images must **never** be test images. Take them from the same kind of source as real use, and cover every class and condition: bright noon light, shade, dusty lenses, different phones.

## Step 4: Compare, and Look at Every Class

Run `evaluate` on all three files and print a table:

```python
CLASS_NAMES = ["healthy", "rust", "blight", "streak", "other"]  # training order
test_items = load_test("test", CLASS_NAMES)  # test/<class name>/*.jpg

for path in ["model.onnx", "model_dynamic.onnx", "model_static.onnx"]:
    r = evaluate(path, test_items)
    print(f"{path:22} {r['size_mb']:6.2f} MB {r['latency_ms']:7.2f} ms "
          f"{r['accuracy']:6.2f} %")
```

Here is what we got on our test run. The model was a pretrained MobileNetV2 as an ONNX file (the 1,000 ImageNet classes plus a background output), tested on 3,725 photos from the 10 classes of the public Imagenette set, with 200 other Imagenette photos for calibration and that model's own preprocessing. Latency is on one thread of a cloud virtual machine's Intel Xeon CPU at 2.3 GHz. Accuracy is top-1 over all 1,000 classes, which is why it looks modest.

| Version | File size | Median latency | Top-1 accuracy |
|---|---|---|---|
| FP32 (original) | 14.00 MB | 8.95 ms | 66.66 % |
| INT8 dynamic | 3.69 MB | 77.69 ms | 1.15 % |
| INT8 static (QDQ, per-channel) | 3.90 MB | 5.89 ms | 66.01 % |

Read it slowly:

- **Static INT8 is the win.** About 3.6 times smaller, about 1.5 times faster, and 0.65 points of accuracy lost.
- **Dynamic INT8 was a disaster on this CNN**: about 9 times slower and almost no correct answers. The file still loaded and every prediction still looked like a normal answer. Without the accuracy check, you could have shipped it.
- **The size drop is less than 4 times** because some tensors stay in float and the QDQ format stores scales and zero points.

Now the per-class numbers for FP32 versus static INT8:

| Class | FP32 | INT8 static | Change |
|---|---|---|---|
| tench | 95.1 % | 92.4 % | -2.7 |
| English springer | 46.9 % | 53.1 % | +6.2 |
| cassette player | 74.5 % | 73.9 % | -0.6 |
| chain saw | 77.9 % | 76.5 % | -1.4 |
| church | 18.0 % | 17.2 % | -0.8 |
| French horn | 71.4 % | 70.9 % | -0.5 |
| garbage truck | 60.7 % | 59.9 % | -0.8 |
| gas pump | 58.1 % | 54.9 % | -3.2 |
| golf ball | 88.9 % | 87.9 % | -1.0 |
| parachute | 78.9 % | 77.6 % | -1.3 |

The overall drop of 0.65 points hides a 3.2-point drop on one class and a 6.2-point rise on another. On a crop model, if the class that drops is the dangerous disease, the average does not matter. Set your acceptance rule **before** you look, for example: "overall drop under 1 point and no class drops more than 3 points". By that rule this run fails narrowly on gas pump and needs another look.

## When Quantisation Breaks the Model

Our first attempt used **MobileNetV3-Small** instead. Static INT8 took its accuracy from 64.89 % to 0.03 %, whatever settings we tried: signed or unsigned activations, per-channel or per-tensor. An INT8 file of the same model published by others scored 0.00 % on a quarter of our test set too. MobileNetV3's hard-swish activations and squeeze-and-excite blocks are hard on plain post-training quantisation; torchvision's own quantised MobileNetV3 weights, for example, were produced with quantisation-aware training.

To find where a model breaks, ONNX Runtime ships a debugging module that compares every intermediate tensor in the float and quantised models:

```python
from onnxruntime.quantization.qdq_loss_debug import (
    collect_activations, compute_activation_error,
    create_activation_matching, modify_model_output_intermediate_tensors,
)

modify_model_output_intermediate_tensors("model_prep.onnx", "fp32_debug.onnx")
modify_model_output_intermediate_tensors("model_static.onnx", "int8_debug.onnx")

fp32 = collect_activations("fp32_debug.onnx", CalibrationReader(calib_files[:5]))
int8 = collect_activations("int8_debug.onnx", CalibrationReader(calib_files[:5]))
errors = compute_activation_error(create_activation_matching(int8, fp32))

for tensor, e in errors.items():
    print(f"{e['xmodel_err']:6.1f} dB  {tensor}")
```

The numbers are signal-to-noise ratios in decibels: higher is better. Look for the first layer where `xmodel_err` falls sharply; that is where the damage starts. On MobileNetV3 it fell from 26 dB after the first convolution to single figures within the first two blocks.

Your options, cheapest first:

1. **Change the calibration**: more varied images, or `calibrate_method=CalibrationMethod.Percentile` or `Entropy` instead of the default MinMax.
2. **Leave the worst layers in float**: pass their names in `nodes_to_exclude=[...]` to `quantize_static`. You lose a little speed, not much.
3. **Try unsigned activations** (`QuantType.QUInt8` for both) if the signed default drops accuracy; the documentation suggests this as the next thing to try.
4. **Pick a quantisation-friendly backbone**: MobileNetV2 held up well for us.
5. **Quantisation-aware training**: fine-tune with simulated INT8 so the model learns to live with it. More work, best results.

## Step 5: Get It onto the Phone

Desktop numbers are a rehearsal. The phone decides.

Convert to the ORT format, which loads faster on mobile and lets you build a smaller runtime:

```bash
python -m onnxruntime.tools.convert_onnx_models_to_ort model_static.onnx
```

This writes `model_static.ort` (plus a `.with_runtime_opt.ort` variant) and a `model_static.required_operators.config` file listing the operators the model uses. That file is the input for a reduced custom build of ONNX Runtime, which can shrink the app a lot.

Add the runtime to an Android app (`build.gradle`):

```groovy
dependencies {
    implementation 'com.microsoft.onnxruntime:onnxruntime-android:latest.release'
}
```

Pin a real version number before release instead of `latest.release`. For iOS, the packages are `onnxruntime-c` and `onnxruntime-objc`.

A minimal Kotlin call, with the session created once and reused:

```kotlin
val env = OrtEnvironment.getEnvironment()
val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
val session = env.createSession(assets.open("model_static.ort").readBytes(), opts)

fun classify(pixels: FloatBuffer): Int {  // 1 x 3 x 224 x 224, same prep as Python
    OnnxTensor.createTensor(env, pixels, longArrayOf(1, 3, 224, 224)).use { input ->
        session.run(mapOf("pixel_values" to input)).use { out ->
            val logits = (out[0].value as Array<FloatArray>)[0]
            return logits.indices.maxByOrNull { logits[it] } ?: -1
        }
    }
}
```

The ONNX Runtime mobile guidance says to start a quantised model on the default CPU execution provider, and to try NNAPI on Android or Core ML on iOS only if that is not fast enough. Measure; do not assume.

### Phone Checklist

- [ ] Preprocessing on the phone matches Python exactly: resize, crop, channel order, mean and standard deviation. Test it by running one image through both and comparing logits.
- [ ] The model ships inside the app or downloads once; it never needs the network to predict.
- [ ] The session is created once at start-up, not per photo.
- [ ] Latency is measured on the cheapest target phone, cold and warm, not on your own handset.
- [ ] Peak memory is checked with the camera open on a 2 GB device.
- [ ] The app uses 1-2 threads and runs inference only when the user takes a photo, not on every camera frame.
- [ ] Battery use is checked over a realistic day of photos, phone screen at field brightness.
- [ ] A 50-photo field set, labelled by an expert, is re-run on the phone and matches the laptop result.
- [ ] The app shows "not sure" when the top score is low, instead of a confident wrong answer.

## Common Mistakes

- **Trusting the file size.** A smaller file that loads proves nothing. Always re-run the full test set.
- **Calibrating on clean lab photos** when the field photos are blurry, dusty and backlit. The ranges will be wrong where it matters.
- **Calibrating on test images.** Your accuracy number becomes optimistic.
- **Reading only the average.** One class can fall while the total barely moves.
- **Using dynamic quantisation on a CNN** because it is one line. On ours it was slower and broken.
- **An old opset** that cannot hold per-channel scales.
- **Unsupported operators** in the exported graph. Run `check_model`, the PyTorch comparison and the ORT conversion early, before you design the app around the model.
- **Different preprocessing on the phone.** The most common reason a model that tested well fails in the field.

## Key Takeaways

- Export with `model.eval()`, a fixed input shape and opset 13 or later, then prove ONNX matches PyTorch.
- For CNNs, use static INT8 with a calibration set that looks like the field.
- Measure size, latency and accuracy for every version, with the same test set and one thread.
- Check per-class accuracy against a rule you set in advance.
- If quantisation collapses a model, debug layer by layer, exclude layers or change backbone.
- The phone has the final word: test speed, memory and battery on the cheapest device you support.

## Next Steps

Run the five steps on your own model this week and fill in the two tables with your numbers. If static INT8 holds, convert to ORT format and time it on the cheapest phone you can borrow. If it does not, open the debugging module and find the first layer that breaks. A model that runs offline on a solar-charged phone helps far more people than a bigger one that needs a signal.
