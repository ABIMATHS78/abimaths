## Introduction: Who Is to Blame?

Here's a puzzle to start. A tiny neural network looks at one example and answers 0.5577. The right answer was 1. The network has nine numbers inside it, nine knobs. Which knob is most to blame for the mistake, and which way should each one turn?

Give me your guess before you read on. Most people say "the knobs near the input, because everything starts there". We will see that the answer is the opposite, and the reason explains one of the most famous problems in deep learning.

The method that answers the question is called **backpropagation**. Every modern network, from a spam filter to a large language model, learns with it. Libraries such as PyTorch run it for you in one line, `loss.backward()`, so most people never see the sums inside. That is a pity, because the sums are not hard. They are one rule from school calculus, the **chain rule**, applied patiently from the output back to the input.

So in this guide we take the smallest network that still has a hidden layer: two inputs, two hidden neurons, one output. We push one example through it, write the chain rule node by node, and work out all nine gradients by hand to 4 decimals. We take one step of gradient descent and watch the loss fall. Then we check every number three ways: plain Python, PyTorch autograd, and a finite-difference test. Sabr tagi sariq oltin: patience ends in gold.

## Who This Guide Is for and Prerequisites

This guide is for students, analysts and developers who can train a model in a library but feel uneasy when someone asks "so what does `backward()` actually compute?". If you have read about gradient descent on a straight line and wondered how it works when there are layers, you are exactly the reader I had in mind.

You need:

- School algebra and a calculator (or a Python prompt) that does `exp`.
- The idea of a derivative as a slope. We will use only three facts, listed below.
- Gradient descent on one parameter: new value = old value − learning rate × gradient. Our guide [Gradient Descent by Hand](/guides/gradient-descent-by-hand-fit-a-line-with-pencil-and-paper-numbers-then-watch) works this through on a line fit if you want a warm-up.
- Python 3 for Step Six, and PyTorch for Step Seven (`pip install torch`; the CPU version is enough).

Keep a sheet of paper next to you. Every number in this guide is one you can check.

## The Network and Its Nine Numbers

Our network has two inputs, x₁ and x₂, two hidden neurons, h₁ and h₂, and one output, ŷ (read "y-hat", the prediction). Every hidden neuron and the output use the **sigmoid** function, which squashes any number into the range 0 to 1:

σ(z) = 1 ÷ (1 + e^(−z))

Each neuron first makes a weighted sum, which we call z, then applies σ. Here are the starting values. In a real network they would be small random numbers; I picked tidy ones so you can follow.

| Connection | Symbol | Starting value |
| --- | --- | --- |
| x₁ → h₁ | w₁ | 0.2 |
| x₂ → h₁ | w₂ | −0.4 |
| bias of h₁ | b₁ | 0.1 |
| x₁ → h₂ | w₃ | 0.5 |
| x₂ → h₂ | w₄ | 0.3 |
| bias of h₂ | b₂ | −0.2 |
| h₁ → ŷ | w₅ | 0.6 |
| h₂ → ŷ | w₆ | −0.3 |
| bias of ŷ | b₃ | 0.1 |

Our single training example is x₁ = 1.0, x₂ = 0.5, with target **y = 1**.

To measure how wrong the network is we use **squared error** with a half in front:

L = ½ (ŷ − y)²

The half is only there to cancel the 2 that appears when we differentiate. It does not change which weights are best.

### Three Facts You Need

1. The derivative of ½(ŷ − y)² with respect to ŷ is **ŷ − y**.
2. The derivative of the sigmoid has a lovely shortcut: **σ′(z) = σ(z) × (1 − σ(z))**. Once you know a neuron's output, you know its slope without any more exponentials.
3. The **chain rule**: if L depends on a, and a depends on b, then ∂L/∂b = ∂L/∂a × ∂a/∂b. Slopes along a chain multiply.

That is all the calculus in this guide.

## Step One: The Forward Pass

The forward pass runs the example from left to right and keeps every intermediate value. We will need them all on the way back, so write them down.

| Node | Weighted sum z | Output |
| --- | --- | --- |
| h₁ | z₁ = 0.2 × 1.0 + (−0.4) × 0.5 + 0.1 = 0.1000 | h₁ = σ(0.1000) = 0.5250 |
| h₂ | z₂ = 0.5 × 1.0 + 0.3 × 0.5 + (−0.2) = 0.4500 | h₂ = σ(0.4500) = 0.6106 |
| ŷ | z₃ = 0.6 × 0.5250 + (−0.3) × 0.6106 + 0.1 = 0.2318 | ŷ = σ(0.2318) = 0.5577 |

The loss is L = ½ × (0.5577 − 1)² = ½ × 0.1956 = **0.0978**.

The network says 0.5577 when the answer is 1. It is too low, so we expect training to push ŷ up.

## Step Two: Write the Chain Rule Node by Node

Before computing anything backwards, write down the path from the loss to each weight. This is the step people skip, and it is where most mistakes come from.

For an output weight such as w₅, the path is short: w₅ changes z₃, z₃ changes ŷ, ŷ changes L.

∂L/∂w₅ = ∂L/∂ŷ × ∂ŷ/∂z₃ × ∂z₃/∂w₅

For a hidden weight such as w₁, the path is longer: w₁ changes z₁, z₁ changes h₁, h₁ changes z₃, z₃ changes ŷ, ŷ changes L.

∂L/∂w₁ = ∂L/∂ŷ × ∂ŷ/∂z₃ × ∂z₃/∂h₁ × ∂h₁/∂z₁ × ∂z₁/∂w₁

Look at those two lines. The first two factors are the same. Backpropagation is simply the trick of computing that shared part once and reusing it. We give it a name, the **delta** (δ) of a node: the gradient of the loss with respect to that node's weighted sum z.

Each local piece is easy:

- ∂z₃/∂w₅ = h₁, because z₃ = w₅h₁ + w₆h₂ + b₃. The slope of a weighted sum with respect to a weight is whatever that weight multiplies.
- ∂z₃/∂h₁ = w₅. The slope with respect to an input is its weight.
- ∂h₁/∂z₁ = σ′(z₁) = h₁(1 − h₁).
- ∂z/∂b = 1 for every bias.

(Puzzle 1: before reading Step Three, which of the nine gradients do you expect to be largest in size? Write down your answer.)

## Step Three: The Output Layer Gradients

Start at the loss and move one node left.

| Quantity | Formula | Value |
| --- | --- | --- |
| ∂L/∂ŷ | ŷ − y = 0.5577 − 1 | −0.4423 |
| ∂ŷ/∂z₃ | ŷ(1 − ŷ) = 0.5577 × 0.4423 | 0.2467 |
| δ₃ = ∂L/∂z₃ | −0.4423 × 0.2467 | −0.1091 |

Now the three output parameters, each δ₃ times what it multiplies:

| Parameter | Formula | Gradient |
| --- | --- | --- |
| w₅ | δ₃ × h₁ = −0.1091 × 0.5250 | −0.0573 |
| w₆ | δ₃ × h₂ = −0.1091 × 0.6106 | −0.0666 |
| b₃ | δ₃ × 1 | −0.1091 |

All three are negative. A negative gradient means "increasing this number lowers the loss", which fits: the output is too low, and raising w₅, w₆ or b₃ raises it.

## Step Four: Back Through the Hidden Layer

Now we send the blame one layer further left. First, how much does the loss change with each hidden output? Each hidden neuron reaches the loss only through its weight to ŷ:

| Quantity | Formula | Value |
| --- | --- | --- |
| ∂L/∂h₁ | δ₃ × w₅ = −0.1091 × 0.6 | −0.0655 |
| ∂L/∂h₂ | δ₃ × w₆ = −0.1091 × (−0.3) | +0.0327 |

Then through each sigmoid, using the shortcut:

| Quantity | Formula | Value |
| --- | --- | --- |
| σ′(z₁) | h₁(1 − h₁) = 0.5250 × 0.4750 | 0.2494 |
| σ′(z₂) | h₂(1 − h₂) = 0.6106 × 0.3894 | 0.2378 |
| δ₁ | −0.0655 × 0.2494 | −0.0163 |
| δ₂ | 0.0327 × 0.2378 | +0.0078 |

Finally, each hidden parameter gets its node's delta times what it multiplies:

| Parameter | Formula | Gradient |
| --- | --- | --- |
| w₁ | δ₁ × x₁ = −0.0163 × 1.0 | −0.0163 |
| w₂ | δ₁ × x₂ = −0.0163 × 0.5 | −0.0082 |
| b₁ | δ₁ × 1 | −0.0163 |
| w₃ | δ₂ × x₁ = 0.0078 × 1.0 | +0.0078 |
| w₄ | δ₂ × x₂ = 0.0078 × 0.5 | +0.0039 |
| b₂ | δ₂ × 1 | +0.0078 |

Notice the signs. Neuron h₂ feeds the output through a negative weight, so more h₂ means a lower ŷ. Its gradients are positive: the network wants h₂ a little smaller.

A note on rounding: I rounded each line to 4 decimals and carried the rounded value forward. Exact arithmetic gives −0.01632 for w₁ and −0.00816 for w₂, so your last digit may differ by 1 if you keep more decimals. That is fine.

(Puzzle 2: why is the gradient for b₁ exactly the same as the gradient for w₁?)

## Step Five: One Update, and the Loss Falls

Gradient descent moves every number against its gradient. With learning rate **0.5**:

new value = old value − 0.5 × gradient

| Parameter | Old | Gradient | New |
| --- | --- | --- | --- |
| w₁ | 0.2000 | −0.0163 | 0.2082 |
| w₂ | −0.4000 | −0.0082 | −0.3959 |
| b₁ | 0.1000 | −0.0163 | 0.1082 |
| w₃ | 0.5000 | +0.0078 | 0.4961 |
| w₄ | 0.3000 | +0.0039 | 0.2981 |
| b₂ | −0.2000 | +0.0078 | −0.2039 |
| w₅ | 0.6000 | −0.0573 | 0.6286 |
| w₆ | −0.3000 | −0.0666 | −0.2667 |
| b₃ | 0.1000 | −0.1091 | 0.1546 |

Run the forward pass again with the new numbers and the prediction rises from 0.5577 to **0.5806**, and the loss falls from 0.0978 to **0.0880**. That is a 10% drop from a single step. Keep going with the same example and the loss is 0.0392 after 10 steps and 0.0213 after 20, while ŷ climbs to 0.7936.

### Answer to the Opening Puzzle

Look back at the gradient tables. The output-layer gradients are between 0.057 and 0.109 in size. The hidden-layer gradients are between 0.004 and 0.016. The knobs near the input get the smallest share of blame, not the largest. Puzzle 1's answer is b₃, the bias right next to the loss, with nothing between it and the error except one sigmoid.

Why do hidden gradients shrink? Every backward step through a sigmoid multiplies by σ′(z), and here σ′ was about 0.25 each time. Hold that thought for Step Eight.

## Step Six: Reproduce It in Plain Python

Now let a computer repeat the pencil work. This script uses only the standard library, so you can see every multiplication.

```python
# backprop_hand.py: the same sums as the tables, in plain Python
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

x1, x2, y = 1.0, 0.5, 1.0
p = {"w1": 0.2, "w2": -0.4, "b1": 0.1,
     "w3": 0.5, "w4": 0.3, "b2": -0.2,
     "w5": 0.6, "w6": -0.3, "b3": 0.1}

def forward(p):
    h1 = sigmoid(p["w1"] * x1 + p["w2"] * x2 + p["b1"])
    h2 = sigmoid(p["w3"] * x1 + p["w4"] * x2 + p["b2"])
    y_hat = sigmoid(p["w5"] * h1 + p["w6"] * h2 + p["b3"])
    return h1, h2, y_hat, 0.5 * (y_hat - y) ** 2

def backward(p):
    h1, h2, y_hat, _ = forward(p)
    d3 = (y_hat - y) * y_hat * (1 - y_hat)        # delta of the output
    d1 = d3 * p["w5"] * h1 * (1 - h1)             # delta of h1
    d2 = d3 * p["w6"] * h2 * (1 - h2)             # delta of h2
    return {"w1": d1 * x1, "w2": d1 * x2, "b1": d1,
            "w3": d2 * x1, "w4": d2 * x2, "b2": d2,
            "w5": d3 * h1, "w6": d3 * h2, "b3": d3}

grads = backward(p)
for name, g in grads.items():
    print(f"{name}: {g:+.4f}")

print("loss before:", round(forward(p)[3], 4))
p = {k: v - 0.5 * grads[k] for k, v in p.items()}
print("loss after: ", round(forward(p)[3], 4))
```

Run `python backprop_hand.py`. You should see the nine gradients from Steps Three and Four, then `loss before: 0.0978` and `loss after: 0.088`. (Python drops the trailing zero of 0.0880.)

Notice line by line how `backward` mirrors the tables: one delta per node, then each gradient is a delta times an input.

## Step Seven: Check It with PyTorch Autograd

PyTorch builds the same chain of operations as you compute the forward pass, then walks it backwards when you call `backward()`. We write the network with matrices, which is how real code looks: row 1 of `W1` holds w₁ and w₂, row 2 holds w₃ and w₄. `b1` holds the two hidden biases, b₁ and b₂, `W2` holds w₅ and w₆, and `b2` is the output bias, our b₃ (that is why the script prints it as `b3 grad`).

```python
# check_torch.py
import torch

x = torch.tensor([1.0, 0.5], dtype=torch.float64)
y = torch.tensor(1.0, dtype=torch.float64)

W1 = torch.tensor([[0.2, -0.4],
                   [0.5,  0.3]], dtype=torch.float64, requires_grad=True)
b1 = torch.tensor([0.1, -0.2], dtype=torch.float64, requires_grad=True)
W2 = torch.tensor([0.6, -0.3], dtype=torch.float64, requires_grad=True)
b2 = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

def forward():
    h = torch.sigmoid(W1 @ x + b1)
    y_hat = torch.sigmoid(W2 @ h + b2)
    return 0.5 * (y_hat - y) ** 2

loss = forward()
loss.backward()
print("loss", round(loss.item(), 4))
print("W1.grad", W1.grad)
print("b1.grad", b1.grad)
print("W2.grad", W2.grad)
print("b3 grad", b2.grad)

with torch.no_grad():
    for p in (W1, b1, W2, b2):
        p -= 0.5 * p.grad
        p.grad = None
print("new loss", round(forward().item(), 4))
```

The output, trimmed:

```text
loss 0.0978
W1.grad tensor([[-0.0163, -0.0082],
        [ 0.0078,  0.0039]], dtype=torch.float64)
b1.grad tensor([-0.0163,  0.0078], dtype=torch.float64)
W2.grad tensor([-0.0573, -0.0666], dtype=torch.float64)
b3 grad tensor(-0.1091, dtype=torch.float64)
new loss 0.088
```

Every number matches the pencil tables. Two details matter here. We use `float64` so the comparison is not blurred by 32-bit rounding. And we set `p.grad = None` after the update, because PyTorch adds new gradients to old ones; forgetting to clear them is a classic bug.

I computed the loss by hand, `0.5 * (y_hat - y) ** 2`, rather than with `torch.nn.MSELoss`, because `MSELoss` has no half in front. With it, every gradient would be exactly twice ours.

## Step Eight: The Finite-Difference Gradient Check

PyTorch agreeing with us is reassuring, but both could share a mistake in the formula. A **finite-difference check** uses no calculus at all: nudge one weight up a tiny amount, nudge it down, and measure how the loss changes.

gradient ≈ (L(w + ε) − L(w − ε)) ÷ (2ε)

Add this to the end of `backprop_hand.py`. The first line puts `p` back to the starting values, because the script has just updated it; `grads` still holds the gradients at those starting values.

```python
p = {"w1": 0.2, "w2": -0.4, "b1": 0.1,
     "w3": 0.5, "w4": 0.3, "b2": -0.2,
     "w5": 0.6, "w6": -0.3, "b3": 0.1}
eps = 1e-5
for name in p:
    up = dict(p, **{name: p[name] + eps})
    down = dict(p, **{name: p[name] - eps})
    numeric = (forward(up)[3] - forward(down)[3]) / (2 * eps)
    print(f"{name}: numeric {numeric:+.6f}  chain rule {grads[name]:+.6f}")
```

On our network the two printed columns are identical for every weight (w₁ shows −0.016325 in both), and the true difference is less than one part in a billion. If one row disagrees in the second or third digit, that weight's formula is wrong.

PyTorch has the same test built in. `torch.autograd.gradcheck` compares autograd with finite differences for every input number; it returns `True` when they agree and raises an error naming the mismatch when they don't. Add this to the end of `check_torch.py`:

```python
def loss_fn(W1, b1, W2, b2):
    h = torch.sigmoid(W1 @ x + b1)
    return 0.5 * (torch.sigmoid(W2 @ h + b2) - y) ** 2

print(torch.autograd.gradcheck(loss_fn, (W1, b1, W2, b2)))   # True; needs float64 tensors
```

The tensors must have `requires_grad=True`, which ours do. Use this check whenever you write a custom layer or a custom backward function. Use it on small inputs only: it runs the forward pass twice per number, so it is far too slow for a real model.

## Step Nine: Why Gradients Vanish, and What ReLU Changes

Now the thought we held. The sigmoid's slope σ′(z) = σ(z)(1 − σ(z)) is largest at z = 0, where it equals 0.5 × 0.5 = **0.25**. It can never be bigger. Far from zero, where the sigmoid flattens out near 0 or 1, it is close to 0.

Every layer the gradient passes through adds one σ′ factor (and one weight). Look at what the σ′ factors alone can do at best:

| Sigmoid layers passed | Largest possible product of σ′ |
| --- | --- |
| 1 | 0.25 |
| 2 | 0.0625 |
| 5 | about 0.00098 |
| 10 | about 0.00000095 |

Large weights can offset this a little, but in a deep sigmoid network the early layers receive gradients thousands or millions of times smaller than the late ones, so they barely learn. This is the **vanishing gradient problem**. We saw a small version already: one sigmoid layer cut our hidden gradients to a quarter of the size they would otherwise have.

The **ReLU** activation, ReLU(z) = max(0, z), has slope exactly 1 for any positive z and 0 for negative z. A gradient passing back through an active ReLU is not shrunk at all. Swap our hidden sigmoids for ReLUs (keeping the sigmoid at the output) and both z₁ = 0.1 and z₂ = 0.45 are positive, so h₁ = 0.1 and h₂ = 0.45. Rerun `check_torch.py` with `torch.relu` in the hidden layer and the gradient for w₁ becomes −0.0741 instead of −0.0163, about 4.5 times larger.

ReLU has its own trap. A neuron whose z stays negative for every example has slope 0, passes back no gradient, and stops learning: a **dead ReLU**. Variants such as Leaky ReLU keep a small slope for negative z for exactly this reason. Deep networks also rely on careful starting weights and on skip connections, which give the gradient a short path around layers.

## Puzzles for You

You have met Puzzles 1 and 2. Here are four more. Work them on paper before you look.

3. After our update, w₆ moved from −0.3 to −0.2667. Does h₂ now push the output down more or less than before? Why does that make sense?
4. Suppose the target had been y = 0 instead of 1. What would δ₃ be, and what happens to the signs of all nine gradients?
5. Suppose all nine numbers started at 0. What are h₁ and h₂? Will the two hidden neurons ever become different from each other during training?
6. A network has 5 sigmoid layers between the loss and its first layer. What is the largest factor the σ′ terms alone can multiply the gradient by on the way back?

## Answers to the Puzzles

1. b₃, at −0.1091. It sits right next to the loss, so only one σ′ factor shrinks its gradient.
2. Because x₁ = 1.0. A bias behaves like a weight on an input that is always 1, so δ₁ × 1.0 and δ₁ × 1 are the same number. Change x₁ and they would differ.
3. Less. h₂ pushes the output down through a negative weight, and the output was too low, so the update shrank that push. The weight moved towards zero.
4. ŷ − y = 0.5577, so δ₃ = 0.5577 × 0.2467 = +0.1376, and the loss is ½ × 0.5577² = 0.1555. Every gradient flips sign and grows by the factor 0.5577 ÷ 0.4423, about 1.26, because every gradient contains δ₃ as a factor.
5. Both are σ(0) = 0.5. Because w₅ = w₆ = 0, both hidden deltas are 0, and w₅ and w₆ receive identical gradients, so they stay equal. The two hidden neurons get identical updates forever and behave as one neuron. This is why weights start as small random numbers: randomness breaks the symmetry.
6. 0.25⁵ ≈ 0.00098, so less than a thousandth.

## Common Mistakes and Troubleshooting

- **Updating a weight before the backward pass is finished.** The hidden deltas use the old w₅ and w₆. Compute all nine gradients first, then update all nine.
- **Using z instead of the output in the sigmoid shortcut.** σ′(z) = h(1 − h) uses h, the sigmoid's output, not z. Writing z(1 − z) gives wrong numbers that look plausible.
- **Dropping a sign.** w₆ is negative, so ∂L/∂h₂ is positive. Sign slips are the most common hand error; check that each gradient's sign makes sense in words.
- **Mixing up loss conventions.** ½(ŷ − y)² and `MSELoss` differ by a factor of 2 in every gradient. Neither is wrong; just compare like with like.
- **Forgetting to clear gradients in PyTorch.** Gradients accumulate. Call `optimizer.zero_grad()` or set `.grad = None` before each new `backward()`.
- **Gradient checks in float32.** With 32-bit numbers and ε = 1e-5 the subtraction loses most of its digits. Use float64 for any check.
- **Blaming the learning rate for a dead network.** If early layers do not move at all, look at the activations first: saturated sigmoids or dead ReLUs give near-zero gradients whatever the learning rate.

## Action Checklist

- [ ] Do the forward pass by hand and get L = 0.0978.
- [ ] Write the chain-rule path for w₄ in full, factor by factor, before computing it.
- [ ] Compute δ₃, δ₁ and δ₂, then all nine gradients, and compare with the tables.
- [ ] Apply one update with learning rate 0.5 and confirm the loss drops to 0.0880.
- [ ] Run `backprop_hand.py` and the finite-difference loop; check the two columns agree.
- [ ] Run `check_torch.py` and match every printed gradient to your paper.
- [ ] Swap the hidden sigmoids for ReLUs and explain why the w₁ gradient grows.
- [ ] Add a third hidden neuron with weights of your choice and repeat the whole calculation.

## Key Takeaways

- Backpropagation is the chain rule applied from the loss back to every weight, reusing shared pieces instead of recomputing them.
- A node's delta is the gradient of the loss with respect to its weighted sum. Each weight's gradient is its node's delta times the input that weight multiplies.
- For a sigmoid, σ′(z) = σ(z)(1 − σ(z)), so the forward-pass values are all you need on the way back.
- On our network, one step with learning rate 0.5 lowered the loss from 0.0978 to 0.0880; plain Python, PyTorch and finite differences all agree with the pencil.
- σ′ is never more than 0.25, so gradients shrink layer by layer in sigmoid networks. ReLU passes gradients through unchanged when active, at the risk of dead neurons.
- Always verify a hand-written gradient with a finite-difference check in float64.

## Wrapping Up and Next Steps

You have now done by hand what `loss.backward()` does billions of times a day: carry the blame for one mistake back through a network, one multiplication at a time. Large models have more layers and more neurons, but each step is the step you took here: a delta at each node, a delta times an input for each weight.

Your next step is to repeat the calculation for a batch of two examples. Work out the gradients for each example separately, then average them, and check your answer against PyTorch with both examples stacked into one tensor. When you can predict the sign and rough size of a gradient before computing it, the black box has become a glass box.

Sabr tagi sariq oltin: patience ends in gold. And keep asking the opening question whenever a network surprises you: who is to blame, and which way should they turn?
