## Introduction: Which Line Is Best?

Let me start with a question, the way every good maths lesson starts. Five classmates tell you how many hours they studied for a quiz and what they scored out of 10. You plot the five points. Now, with a ruler, draw the line that fits them best.

Easy, yes? Now the harder question: how do you know your line is the best one? Your neighbour draws a slightly different line. Who wins, and why?

That small question sits underneath almost all of modern machine learning. A neural network learns the way we are about to learn our line: it measures how wrong it is, works out which direction makes it less wrong, takes a small step that way, and repeats. That procedure is called **gradient descent**, and the best way to understand it is to work through it once with a pencil.

So: five points, two guesses, one error measure, two small derivatives and one full update by hand. Then about 15 lines of NumPy will reproduce our pencil numbers exactly, and we will check the result against the exact answer that school statistics gives. Doucement, mais sûrement: slowly, but surely.

## Who This Guide Is for and Prerequisites

This guide is for students, analysts and developers who have heard "the model learns by gradient descent" and want to see what that means. If you have watched a loss number go down in a library without knowing why, you are exactly the reader I had in mind.

You need very little:

- School algebra: brackets, squaring, averages. A calculator is welcome.
- The idea of a slope: how much one thing changes when another changes.
- Python 3 with NumPy for Steps Six to Eight (`pip install numpy`).

You do not need to remember calculus. We will use exactly one rule, and I will show you why it works.

## The Five Data Points

Here are our five classmates. Hours studied is x, the quiz score is y.

| Student | Hours studied (x) | Score out of 10 (y) |
| --- | --- | --- |
| A | 1 | 2 |
| B | 2 | 4 |
| C | 3 | 5 |
| D | 4 | 4 |
| E | 5 | 5 |

More study tends to mean a higher score, but not perfectly: student D studied more than C and scored lower. That is why no straight line passes through all five points.

A straight line has the form **ŷ = w × x + b**. The hat on ŷ means "predicted score". The number **w** is the slope (the weight): how many extra points one more hour of study buys. The number **b** is the intercept (the bias): the predicted score at zero hours. Learning, for us, means finding good values for w and b.

### Your First Guess

Before you read on, write down your own guess for w and b. Roughly how much does the score rise per hour? Where would the line cross zero hours? (Question 1: which of your two numbers were you less sure about, and why?)

## Step One: Measure How Wrong a Line Is

To say one line is better than another, we need a single number that measures how wrong a line is. Machine learning calls this number the **loss**.

For each student, the **error** is the real score minus the predicted score: e = y − ŷ. A positive error means the line predicted too low; a negative error means too high.

### Mean Squared Error, Defined

We cannot just add the errors, because a +2 and a −2 would cancel out and a terrible line could score zero. So we square each error first, then take the average. This is the **mean squared error** (MSE):

MSE = (e₁² + e₂² + e₃² + e₄² + e₅²) ÷ 5

Lower is better. A line through every point would score exactly 0.

### Worked Example: Two Guesses by Hand

Let us test two guesses. Guess P is a flat line at the average score: w = 0, b = 4, so it predicts 4 for everyone. Guess Q is w = 1, b = 1, so it predicts one more point than the hours studied.

| x | y | Guess P: ŷ | P: error | P: error² | Guess Q: ŷ | Q: error | Q: error² |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 4 | −2 | 4 | 2 | 0 | 0 |
| 2 | 4 | 4 | 0 | 0 | 3 | 1 | 1 |
| 3 | 5 | 4 | 1 | 1 | 4 | 1 | 1 |
| 4 | 4 | 4 | 0 | 0 | 5 | −1 | 1 |
| 5 | 5 | 4 | 1 | 1 | 6 | −1 | 1 |
| Sum | | | | 6 | | | 4 |

Guess P has MSE = 6 ÷ 5 = **1.2**. Guess Q has MSE = 4 ÷ 5 = **0.8**. So Q is better. Now score your own guess the same way. Did you beat 0.8?

### Why Square the Errors?

Squaring makes every error positive and punishes big errors more than small ones: an error of 2 costs 4, but an error of 4 costs 16. It also gives a smooth bowl-shaped loss, which matters for the next step.

(Question 2: if we used the average of the absolute errors instead, which guess would win? Work it out before you look at the answers.)

## Step Two: What the Slope of the Error Tells You

Guessing works for two numbers, but a real model has millions. We need a rule that tells us which way to move. That rule is the slope of the loss.

### One Point, One Number: A Derivative You Can Feel

Simplify first. Keep only student B (x = 2, y = 4) and a line through zero, ŷ = w × x. The loss is then L(w) = (4 − 2w)².

Try a few values: w = 0 gives 16, w = 1 gives 4, w = 2 gives 0, w = 3 gives 4. The loss makes a U-shaped bowl with its bottom at w = 2.

The **derivative** tells you how steep the bowl is where you stand. For a square of a bracket, the rule is: two times the bracket, times the derivative of what is inside. Inside the bracket, 4 − 2w changes by −2 for each step in w. So:

dL/dw = 2 × (4 − 2w) × (−2) = −4 × (4 − 2w)

At w = 0 this is −16. A negative slope means the loss goes down if w goes up. At w = 3 it is +8: the loss goes down if w goes down. At w = 2 it is 0: the bottom.

That is gradient descent in one sentence: **move against the slope**. And a steeper slope means we are far from the bottom, so a bigger step is reasonable.

### Two Knobs: Partial Derivatives for w and b

Our real line has two knobs, w and b. The loss now depends on both, so the bowl becomes a valley in three dimensions. A **partial derivative** is simply the slope in one direction while you hold the other knob still. ∂L/∂w asks: "if I nudge only w, how fast does the loss change?" ∂L/∂b asks the same for b. Together, the two partial derivatives are called the **gradient**.

### Deriving the Two Formulas Step by Step

Write the loss for all five points, with n = 5:

L = (1/n) × Σ (yᵢ − w xᵢ − b)²

The Σ just means "add up over all students". Use the same rule as before, one student at a time.

1. For w: the inside of the bracket, yᵢ − w xᵢ − b, changes by −xᵢ when w increases by 1. So each student contributes 2 × eᵢ × (−xᵢ).
2. For b: the inside changes by −1 when b increases by 1. So each student contributes 2 × eᵢ × (−1).
3. Average over the students.

That gives the two formulas we will use for the rest of the guide:

- ∂L/∂w = −(2/n) × Σ xᵢ eᵢ
- ∂L/∂b = −(2/n) × Σ eᵢ

The b gradient is just the average error, doubled: if the line is too low on average, push it up. The w gradient weights each error by its x, so students who studied a lot pull hardest on the slope.

(Question 3: before we calculate, at w = 0 and b = 0 every prediction is 0. Will both gradients be positive or negative?)

## Step Three: One Full Update by Hand

Now the real work. We start from a flat line, w = 0 and b = 0, and take one step with a **learning rate** of 0.01: the size of the step, how far we move for each unit of slope.

### Predictions and Errors at the Start

With w = 0 and b = 0, the line predicts 0 for everyone, so each error equals the score.

| x | y | ŷ | e = y − ŷ | e² | x × e |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | 0 | 2 | 4 | 2 |
| 2 | 4 | 0 | 4 | 16 | 8 |
| 3 | 5 | 0 | 5 | 25 | 15 |
| 4 | 4 | 0 | 4 | 16 | 16 |
| 5 | 5 | 0 | 5 | 25 | 25 |
| Sum | | | 20 | 86 | 66 |

The starting loss is 86 ÷ 5 = **17.2**.

### The Two Gradients

Put the sums into the formulas:

- ∂L/∂w = −(2/5) × 66 = **−26.4**
- ∂L/∂b = −(2/5) × 20 = **−8**

Both negative, as you may have predicted: the line is far too low, so raising either knob reduces the loss. Notice the w gradient is more than three times bigger. Keep that in mind.

### The Update Rule with Learning Rate 0.01

The update rule is: new value = old value − learning rate × gradient.

- w = 0 − 0.01 × (−26.4) = **0.264**
- b = 0 − 0.01 × (−8) = **0.08**

Two minus signs make a plus, so both knobs go up.

### Checking the New Loss

Did it work? Compute the new predictions with ŷ = 0.264x + 0.08.

| x | y | ŷ | e | e² |
| --- | --- | --- | --- | --- |
| 1 | 2 | 0.344 | 1.656 | 2.742 |
| 2 | 4 | 0.608 | 3.392 | 11.506 |
| 3 | 5 | 0.872 | 4.128 | 17.040 |
| 4 | 4 | 1.136 | 2.864 | 8.202 |
| 5 | 5 | 1.400 | 3.600 | 12.960 |
| Sum | | | 15.640 | 52.451 |

The new loss is 52.451 ÷ 5 = **10.490**. One step, and the loss fell from 17.2 to 10.49. The line has tilted up from flat.

(Question 4: use the table above to compute the next gradient for b yourself. You have everything you need.)

## Step Four: Three More Steps

Repeat the same recipe. Each row uses the errors from the line in the row before. I computed these the same way, keeping four decimals.

| Step | w | b | Loss | ∂L/∂w | ∂L/∂b |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.0000 | 0.0000 | 17.2000 | −26.400 | −8.000 |
| 1 | 0.2640 | 0.0800 | 10.4902 | −20.112 | −6.256 |
| 2 | 0.4651 | 0.1426 | 6.5782 | −15.312 | −4.924 |
| 3 | 0.6182 | 0.1918 | 4.2967 | −11.648 | −3.907 |
| 4 | 0.7347 | 0.2309 | 2.9654 | −8.851 | −3.130 |

Look at three things. The loss falls every step. The gradients shrink as the valley flattens, so the steps get smaller on their own. And w moves much faster than b.

### Why w Races Ahead and b Crawls

The w gradient multiplies every error by x, up to 5, while b's multiplies by 1, so w gets pushed harder. Keep going and w overshoots: after 10 steps w = 1.03 and b = 0.35. Then, as b slowly climbs, w has to come back down.

| After this many steps | w | b | Loss |
| --- | --- | --- | --- |
| 10 | 1.0303 | 0.3531 | 1.1595 |
| 100 | 0.9729 | 0.8538 | 0.8099 |
| 1,000 | 0.6177 | 2.1361 | 0.4807 |
| 2,000 | 0.6006 | 2.1978 | 0.4800 |

The loss drops fast, then crawls along a long, narrow valley. It takes about 2,000 steps to settle at w = 0.6 and b = 2.2, with a loss of **0.48**. That beats both our guesses (1.2 and 0.8). We will fix the crawl in Step Eight.

## Step Five: When the Learning Rate Is Wrong

The learning rate is the one number you choose by hand, and it decides whether gradient descent works at all. Before you read on: what happens if we make the step ten times bigger?

### Too Big: Overshoot

Here is the same start with a learning rate of 0.1:

| Step | w | b | Loss |
| --- | --- | --- | --- |
| 0 | 0.000 | 0.000 | 17.20 |
| 1 | 2.640 | 0.800 | 31.08 |
| 2 | −1.008 | −0.144 | 57.03 |
| 3 | 3.936 | 1.290 | 105.50 |

The first step jumps across the valley to a point higher up the other side, where the slope is steeper, so the next jump is bigger still. The loss roughly doubles each step. This is called **divergence**. When your training loss shoots up or turns into `nan`, a learning rate that is too big is the first suspect.

For this data, I tested the edge: a learning rate of 0.084 still settles at 0.48, while 0.086 blows up. The edge depends on the data, which is one reason there is no universal good value.

### Too Small: Crawling

With a learning rate of 0.001, the first five losses are 16.45, 15.73, 15.05, 14.40 and 13.78. After 1,000 steps it has only reached where the 0.01 run was after 100. Too small breaks nothing; it just wastes time and computing money.

### Finding a Good Value

A practical recipe:

1. Try a few values spaced by a factor of 10: 0.001, 0.01, 0.1.
2. Run each for a handful of steps and print the loss.
3. Throw away any that make the loss go up. Keep the largest one that falls smoothly.
4. If it falls quickly and then flattens out early, try a value in between.

On our data, 0.05 drops the loss from 17.2 to 1.65 in a single step, much faster than 0.01 at the start.

## Step Six: The Same Sums in NumPy

Now let us make the computer do what we did by hand, and check it gets the same numbers. Save this as `gd.py`.

### The Data and the Two Functions

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)   # hours studied
y = np.array([2, 4, 5, 4, 5], dtype=float)   # quiz score out of 10

def loss(w, b):
    errors = y - (w * x + b)
    return np.mean(errors ** 2)

def gradients(w, b):
    errors = y - (w * x + b)
    grad_w = -2 * np.mean(x * errors)
    grad_b = -2 * np.mean(errors)
    return grad_w, grad_b
```

`np.mean` does the "add up and divide by n" part, and `x * errors` multiplies the two lists position by position, like the x × e column in our table.

### The Loop

Add this at the bottom of the same file:

```python
w, b, lr = 0.0, 0.0, 0.01
for step in range(5):
    gw, gb = gradients(w, b)
    print(f"step {step}: w={w:.4f} b={b:.4f} loss={loss(w, b):.4f} grad_w={gw:.3f} grad_b={gb:.3f}")
    w, b = w - lr * gw, b - lr * gb
```

The last line is the update rule, for both knobs at once. Run it with `python gd.py`.

### Reading the Output

```text
step 0: w=0.0000 b=0.0000 loss=17.2000 grad_w=-26.400 grad_b=-8.000
step 1: w=0.2640 b=0.0800 loss=10.4902 grad_w=-20.112 grad_b=-6.256
step 2: w=0.4651 b=0.1426 loss=6.5782 grad_w=-15.312 grad_b=-4.924
step 3: w=0.6182 b=0.1918 loss=4.2967 grad_w=-11.648 grad_b=-3.907
step 4: w=0.7347 b=0.2309 loss=2.9654 grad_w=-8.851 grad_b=-3.130
```

The same numbers as our pencil tables. There is no magic in the library, only our arithmetic done faster.

## Step Seven: Compare with the Exact Answer

For a straight line and squared error, school statistics gives the best line directly, with no steps: the **least-squares** line.

### The Closed-Form Least-Squares Line

First find the averages: x̄ = 15 ÷ 5 = 3 and ȳ = 20 ÷ 5 = 4. Then:

w = Σ (xᵢ − x̄)(yᵢ − ȳ) ÷ Σ (xᵢ − x̄)²

The x deviations are −2, −1, 0, 1, 2 and the y deviations are −2, 0, 1, 0, 1. The products are 4, 0, 0, 0, 2, which add to 6. The squared x deviations add to 4 + 1 + 0 + 1 + 4 = 10. So w = 6 ÷ 10 = **0.6**.

Then b = ȳ − w × x̄ = 4 − 0.6 × 3 = **2.2**.

The best line is ŷ = 0.6x + 2.2: each extra hour of study is worth about 0.6 of a point. Its errors are −0.8, 0.6, 1.0, −0.6 and −0.2, and its MSE is 2.4 ÷ 5 = 0.48. Exactly where gradient descent ended up.

### Checking with NumPy

Save this as `compare.py`. It runs gradient descent for 5,000 steps, then asks NumPy's least-squares solver for the exact answer.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 5, 4, 5], dtype=float)

def loss(w, b):
    errors = y - (w * x + b)
    return np.mean(errors ** 2)

def gradients(w, b):
    errors = y - (w * x + b)
    return -2 * np.mean(x * errors), -2 * np.mean(errors)

w, b, lr = 0.0, 0.0, 0.01
for step in range(1, 5001):
    gw, gb = gradients(w, b)
    w, b = w - lr * gw, b - lr * gb
    if step in (10, 100, 1000, 2000, 5000):
        print(f"after {step:>4} steps: w={w:.4f} b={b:.4f} loss={loss(w, b):.4f}")

A = np.column_stack([x, np.ones_like(x)])
(w_best, b_best), *_ = np.linalg.lstsq(A, y, rcond=None)
print(f"least squares:     w={w_best:.4f} b={b_best:.4f} loss={loss(w_best, b_best):.4f}")
```

The column of ones in `A` is how the solver learns b: it is the "times 1" that b is multiplied by. The output:

```text
after   10 steps: w=1.0303 b=0.3531 loss=1.1595
after  100 steps: w=0.9729 b=0.8538 loss=0.8099
after 1000 steps: w=0.6177 b=2.1361 loss=0.4807
after 2000 steps: w=0.6006 b=2.1978 loss=0.4800
after 5000 steps: w=0.6000 b=2.2000 loss=0.4800
least squares:     w=0.6000 b=2.2000 loss=0.4800
```

To try the learning rates from Step Five, change `lr = 0.01` to 0.1 and watch the loss climb instead of fall.

(Question 5: if a formula gives the exact answer in one go, why does anyone bother with gradient descent?)

## Step Eight: Variations You Will Meet

Our version uses all five points for every gradient: **batch gradient descent**. Real training sets have millions of examples, so two variations are more common.

### Stochastic Gradient Descent

**Stochastic gradient descent** (SGD) computes the gradient from one example at a time, in shuffled order, and updates after each one. Each step is cheap but noisy, because one student is a poor summary of the class. With a small learning rate the jitter averages out: in my test below (using the centred hours explained under scaling), 200 passes landed at about w = 0.60 and b = 2.18, near but not exactly on 0.6 and 2.2. That wobble is why training often lowers the learning rate over time. Add this to the end of `compare.py`:

```python
xc = x - x.mean()                 # centred hours: [-2, -1, 0, 1, 2]
rng = np.random.default_rng(0)
w, b, lr = 0.0, 0.0, 0.01
for epoch in range(200):
    for i in rng.permutation(len(x)):
        error = y[i] - (w * xc[i] + b)
        w += lr * 2 * xc[i] * error
        b += lr * 2 * error
print(f"stochastic: w={w:.3f} b={b - w * x.mean():.3f}")
```

### Mini-Batch Gradient Descent

**Mini-batch gradient descent** sits in between: compute the gradient on a small batch, for example 32 or 256 examples, then update. It is less noisy than one example, cheaper than the whole dataset, and suits graphics cards, which do many multiplications at once. When a deep learning library says "batch size", this is what it means.

### Why Scaling Features Helps

Remember how w raced ahead and b crawled for 2,000 steps? x and the "1" that multiplies b live on different scales, so the valley is long and narrow. Centring x (subtracting its mean, so the hours become −2, −1, 0, 1, 2) makes the valley round, and you can use a bigger learning rate. Add this too:

```python
xc = x - x.mean()
w, b = 0.0, 0.0
for step in range(30):
    errors = y - (w * xc + b)
    w += 0.1 * 2 * np.mean(xc * errors)
    b += 0.1 * 2 * np.mean(errors)
print(f"centred, 30 steps: w={w:.4f} b={b:.4f} -> original b={b - w * x.mean():.4f}")
```

This prints `w=0.6000 b=3.9950 -> original b=2.1950`: almost the full answer in 30 steps instead of 2,000. With several features, put every one on a similar scale before training, for example by subtracting the mean and dividing by the standard deviation. scikit-learn's `StandardScaler` does exactly this.

## Questions for You

Try these before you read the answers. A pencil is better than a calculator for the first three.

1. Which of your two guessed numbers, w or b, were you less sure about, and why?
2. Using the average absolute error instead of squared error, which wins: guess P or guess Q?
3. At w = 0 and b = 0, are both gradients positive or negative?
4. From the table after step one, what is the next gradient for b?
5. Why use gradient descent when a formula gives the exact answer?
6. If every score in the table went up by exactly 1 point, which of w and b would change in the best line, and by how much?

## Answers to the Questions

1. Most people are less sure about b: no student studied zero hours, so the intercept is a guess about a place with no data. Gradient descent struggled with b too.
2. Guess P's absolute errors are 2, 0, 1, 0, 1, average 0.8. Guess Q's are 0, 1, 1, 1, 1, average 0.8. A tie. Squared error broke the tie because it punishes P's single big miss of 2.
3. Both negative. Every error is positive (the line is below every point), and the formulas have a minus sign in front.
4. The errors add to 15.64, so ∂L/∂b = −(2/5) × 15.64 = −6.256. That matches row 1 of the table.
5. The formula only exists for simple models like ours. A neural network has none, and for very large linear models the exact solve can be too slow. Gradient descent only needs the slope, which we can always compute.
6. Only b changes, by exactly 1, to 3.2. Shifting every y up shifts ȳ up by 1 but leaves every deviation yᵢ − ȳ unchanged, so w stays at 0.6.

## Common Mistakes and Troubleshooting

- **Loss goes up or becomes nan.** The learning rate is too big. Divide it by 10 and try again.
- **Loss stalls above zero.** Our best line still has a loss of 0.48 because the points do not lie on a line. Compare with a simple baseline before assuming something is broken.
- **Loss falls painfully slowly.** Learning rate too small, or features on very different scales. Centre and scale your inputs first.
- **Updating w and then using the new w to compute b's gradient.** Compute both gradients from the same old values, then update both. The tuple assignment in our loop does this for you.
- **Forgetting the minus sign.** Moving with the gradient instead of against it climbs the hill. If the loss rises steadily even with a tiny learning rate, check the sign.
- **Sum instead of mean.** If you add the errors instead of averaging them, the gradients grow with the size of the dataset, and a learning rate that worked on 5 rows will explode on 5,000.

## Action Checklist

- [ ] Compute the MSE of guesses P and Q by hand, then score your own guess.
- [ ] Derive ∂L/∂w and ∂L/∂b on paper without looking.
- [ ] Do step one of gradient descent by hand and check that the loss falls to 10.49.
- [ ] Run `gd.py` and confirm it prints your pencil numbers.
- [ ] Run `compare.py` with learning rates 0.001, 0.01, 0.05 and 0.1, and watch which one diverges.
- [ ] Centre x and see how many steps you save.
- [ ] Replace the five students with ten rows of your own data and fit a line.

## Key Takeaways

- A loss turns "how good is this line?" into one number. Mean squared error averages the squared errors.
- The gradient is the slope of the loss for each knob. Its formulas for a line are −(2/n) Σ xᵢ eᵢ for w and −(2/n) Σ eᵢ for b.
- Gradient descent repeats one rule: new value = old value − learning rate × gradient.
- Too big a learning rate overshoots and diverges; too small crawls. Test a few values spaced by 10.
- On our five points, 2,000 steps of gradient descent reach the same line as the exact least-squares formula: ŷ = 0.6x + 2.2.
- Stochastic and mini-batch versions use part of the data for each step; scaling features makes the valley round and training faster.

## Wrapping Up and Next Steps

You have now done, with a pencil, the procedure that trains the largest neural networks: measure the error, find the slope, take a small step downhill, repeat. Networks have far more knobs and compute their slopes automatically by backpropagation, but each update is our update rule.

Your next step is to add a second feature, say the number of practice quizzes each student took: one more weight, one more gradient, the same loop. When you can predict whether a learning rate will converge before running it, you understand gradient descent better than most people who use it daily.

Doucement, mais sûrement. And keep asking yourself the question we started with: how do I know this answer is the best one?
