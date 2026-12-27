## Introduction: The Robot That Kept Falling Off Its Rail

Picture a solar farm near Ouarzazate at seven in the morning. Along the top edge of a long row of panels, a small cleaning robot rolls on a narrow rail, brushing off the night's dust. A strip of dark tape runs down the rail, a bar of infrared sensors under the robot's nose watches it, and the robot's job while driving is simple: keep the tape in the middle.

Imagine a first version that does not manage it. On the straight it zig-zags like a nervous goat. Where the row bends around a pylon, it drifts wide and scrapes the rail guard. The motors and sensors are fine. The problem is the few lines of code between them: the controller.

That controller was a **PID controller**, the most widely used feedback controller there is. It steers line followers, holds drones level and keeps ovens at temperature. Every robot runs the same loop: it **senses**, it **decides**, it **acts**. PID is one of the simplest and most useful ways to do the "decide" part.

In this guide we build a line-following robot in a Python simulation and tune it one letter at a time, the way you would tune a real one. You will see P alone drift and then wobble, D calm the wobble, and I remove the last offset on the curve. Every number in the tables came from running the code below.

## Who This Guide Is for and What You Need

This guide is for beginners in robotics and control: students, makers with an Arduino or a Raspberry Pi Pico, and software or machine learning people who want to understand the loop under almost every robot. No control theory needed; if you can read a Python loop, you can follow along.

You need:

- **Python 3.10 or newer**, on your computer or in a free notebook such as Google Colab.
- **NumPy** and **Matplotlib** for the maths and the plots.
- About an hour. Later, if you have one, a small two-wheeled robot with a line sensor.

Install the two libraries:

```bash
pip install numpy matplotlib
```

## Sense, Decide, Act: The Loop Behind Every Robot

| Stage | On the solar-farm robot | In our simulation |
|---|---|---|
| Sense | Infrared sensor bar reads where the tape is | `line_error()` plus a little noise |
| Decide | Controller turns the error into a steering command | The `PID` class |
| Act | One wheel speeds up, the other slows down | Wheel speeds with motor limits |

The key word is **error**: the difference between where you want to be (the **setpoint**, here the tape under the middle of the sensor bar) and where you are. The controller's job is to drive the error to zero and keep it there.

A PID controller adds three reactions to the error:

- **P, proportional**: react to how big the error is **now**. Far off the line, steer hard; nearly on it, steer gently.
- **I, integral**: react to the error that has **built up over time**. If the robot has been a little off for a while, push harder until it is not.
- **D, derivative**: react to how fast the error is **changing**. If the robot is swinging quickly towards the line, ease off before it shoots past.

The output is the sum: `turn = Kp × error + Ki × (sum of past errors) + Kd × (rate of change of error)`. The three numbers Kp, Ki and Kd are the **gains**, and tuning means choosing them.

## Step 1: Build the Simulated Robot

Our robot is a shoebox-sized two-wheeler, like a typical hobby test rig. It drives at 0.3 m/s, its sensor bar sits 8 cm in front of the wheels and sees the tape up to 4 cm either side, and the track is straight for 2 metres, then bends left on a 1-metre radius.

Real machines are never instant, so the simulation has three honest imperfections: the motors take about 100 ms to reach a new speed, readings arrive 30 ms late, and each has half a millimetre of noise. Without these, almost any gains would look perfect.

Create a file called `pid_line.py` and start with the robot's settings and the line:

```python
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DT = 0.01            # control loop: 100 times a second
SPEED = 0.30         # base forward speed, m/s
TRACK = 0.15         # distance between the wheels, m
WHEEL_MAX = 0.50     # fastest a wheel can turn, m/s
MOTOR_TAU = 0.10     # motors take about 100 ms to reach a new speed
SENSOR_RANGE = 0.04  # the sensor bar sees the line up to 4 cm either side
SENSOR_AHEAD = 0.08  # and sits 8 cm in front of the wheels
R = 1.0              # radius of the curve, m
DELAY = 3            # readings arrive 3 steps (30 ms) late
X_BEND = 2.0         # the line is straight until x = 2 m, then curves left

def line_error(x, y):
    """Signed distance from the line: positive when the robot is left of it."""
    if x < X_BEND:
        return y
    return R - math.hypot(x - X_BEND, y - R)
```

## Step 2: Write the PID Controller

This is the "decide" part, and it is short. Add it under the settings:

```python
class PID:
    def __init__(self, kp, ki=0.0, kd=0.0, i_max=0.05):
        self.kp, self.ki, self.kd, self.i_max = kp, ki, kd, i_max
        self.integral = 0.0
        self.prev_error = None

    def update(self, error, dt):
        self.integral += error * dt
        if self.ki > 0:  # clamp so the I term can never ask for more than i_max
            limit = self.i_max / self.ki
            self.integral = max(-limit, min(limit, self.integral))
        d = 0.0 if self.prev_error is None else (error - self.prev_error) / dt
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * d
```

The integral is a running sum of error times time; the derivative is the change in error divided by the time step. The integral is also **clamped**: Step 6 shows why. The output, `turn`, is in metres per second: how much faster the right wheel goes than the base speed, and how much slower the left.

## Step 3: Close the Loop and Measure It

Now the loop itself: sense, decide, act, a hundred times a second. Add the `run()` function:

```python
def run(kp, ki=0.0, kd=0.0, seconds=14.0, noise=0.0005, seed=1, i_max=0.05, hold=0.0):
    rng = np.random.default_rng(seed)
    pid = PID(kp, ki, kd, i_max)
    x, y, heading = 0.0, 0.03, 0.0          # start 3 cm left of the line
    v_left = v_right = SPEED
    log, readings = [], [0.0] * DELAY
    for step in range(int(seconds / DT)):
        # SENSE: the sensor bar reads the error (with a little noise)
        sx = x + SENSOR_AHEAD * math.cos(heading)
        sy = y + SENSOR_AHEAD * math.sin(heading)
        true_error = line_error(sx, sy)
        reading = true_error + rng.normal(0, noise)
        readings.append(max(-SENSOR_RANGE, min(SENSOR_RANGE, reading)))
        reading = readings.pop(0)
        error = 0.0 - reading                 # setpoint: sit right on the line
        # DECIDE: the controller turns the error into a steering command
        turn = pid.update(error, DT)
        # ACT: speed up one wheel, slow the other, within the motor limits
        target_l = max(-WHEEL_MAX, min(WHEEL_MAX, SPEED - turn))
        target_r = max(-WHEEL_MAX, min(WHEEL_MAX, SPEED + turn))
        if step * DT >= hold:                 # (hold: robot lifted, wheels in the air)
            v_left += (target_l - v_left) * DT / MOTOR_TAU
            v_right += (target_r - v_right) * DT / MOTOR_TAU
            v = (v_left + v_right) / 2
            omega = (v_right - v_left) / TRACK
            heading += omega * DT
            x += v * math.cos(heading) * DT
            y += v * math.sin(heading) * DT
        log.append((step * DT, x, y, true_error))
    return np.array(log)
```

The robot starts 3 cm left of the tape, as when a technician puts it on the rail by hand. The `hold` setting lifts it off the ground for a while; we use it later. You cannot tune what you do not measure, so we score every run with three numbers:

- **Overshoot**: how far past the line the robot swings after its first correction, in centimetres.
- **Settling time**: when the error last leaves a band of ±0.5 cm on the straight. Lower is better.
- **Offset on the curve**: the average distance from the line over the last 3 seconds, deep in the bend.

Add the scoring function and a main block that runs several gain settings and plots them together:

```python
def score(log, band=0.005):
    t, err = log[:, 0], log[:, 3]
    straight = log[:, 1] < X_BEND
    overshoot = max(0.0, -err[straight].min()) * 100       # cm past the line
    outside = np.where(np.abs(err[straight]) > band)[0]
    if len(outside) and outside[-1] == straight.sum() - 1:
        settle = None                                       # still wobbling at the bend
    else:
        settle = t[outside[-1]] if len(outside) else 0.0
    curve_offset = np.abs(err[-300:]).mean() * 100          # last 3 s, cm
    return overshoot, settle, curve_offset

SETTINGS = {                       # name: (Kp, Ki, Kd)
    "P too small": (1, 0, 0),
    "P too big": (20, 0, 0),
    "P = 10": (10, 0, 0),
    "PD": (10, 0, 0.6),
    "PID": (10, 10, 0.6),
}

if __name__ == "__main__":
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8))
    a = np.linspace(-math.pi / 2, 0.7, 200)
    ax1.plot([0, X_BEND], [0, 0], "k--", lw=2, label="line")
    ax1.plot(X_BEND + R * np.cos(a), R + R * np.sin(a), "k--", lw=2)
    for name, gains in SETTINGS.items():
        log = run(*gains)
        o, s, c = score(log)
        s = "not settled" if s is None else f"{s:.1f} s"
        print(f"{name:12} {gains}: overshoot {o:.1f} cm, settling {s}, "
              f"offset on curve {c:.2f} cm")
        ax1.plot(log[:, 1], log[:, 2], label=name)
        ax2.plot(log[:, 0], log[:, 3] * 100, label=name)
    ax1.set_aspect("equal"); ax1.legend(); ax1.set_title("Path seen from above")
    ax2.axhline(0, color="k", lw=0.5); ax2.legend()
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("error at the sensor (cm)")
    fig.tight_layout()
    fig.savefig("pid_runs.png", dpi=120)
```

Run `python pid_line.py` and open `pid_runs.png`. The bottom plot, error against time, is the one to stare at.

## Step 4: P Only, Too Small and Too Big

Start with P alone, as you would on any real robot: P is the part that actually steers.

**Kp = 1 (too small).** The robot turns back so gently that it takes over 6 seconds to settle, and in the bend it drifts wide, on average 2.2 cm outside the tape. That is the robot scraping the rail guard. A small P is lazy.

**Kp = 20 (too big).** Now it reacts violently to every millimetre. Because the motors and sensor are a little late, each correction arrives after the robot has moved on, so it overshoots, corrects, overshoots again, and settles into a steady wobble of about 1.2 cm either side. That is the nervous goat from the introduction.

**Kp = 10 (about half the wobble gain).** Much better: settled in 1.5 seconds, 0.23 cm off in the curve. But after the first correction it swings 2.5 cm past the line and rings a few times.

A lesson worth remembering: **P alone can never sit exactly on the line in a curve.** To keep turning, the robot needs a turn command, and P only gives one when there is an error. A bigger Kp shrinks that offset but brings the wobble closer. D and I fix these two problems separately.

## Step 5: Add D to Damp the Wobble

D looks at how fast the error is changing. When the robot swings back towards the line, the error shrinks fast, so D pushes against the swing, like a shock absorber.

Keep Kp at 10 and add Kd = 0.6. The overshoot drops from 2.5 cm to 0.9 cm, and the settling time from 1.5 s to 0.5 s. The ringing is gone.

Why 0.6? With Kd = 0.3 the overshoot was 1.6 cm; with 1.0 it was 0.4 cm. More D damps harder but also amplifies sensor noise, and on a real machine you can hear it: the motors buzz. Pick the smallest D that removes the ringing. D did **not** fix the 0.23 cm offset on the curve: a steady error does not change, so D cannot see it.

## Step 6: Add I to Remove the Offset, and Clamp It

While the robot sits 0.23 cm outside the curve, that small error piles up in the integral, and the I term adds a little more turn until the error is gone.

Set Ki = 10. The offset falls from 0.23 cm to 0.01 cm, less than the sensor noise. The cost is a slightly bigger first overshoot (1.4 cm instead of 0.9), because the integral also built up during the first correction. Use as little I as gets rid of the offset.

### Integral wind-up: the robot that shot off the rail

Technicians lift the robot to move it to the next row, and sometimes the controller keeps running while the wheels spin in the air. The error stays at 3 cm and the integral grows and grows: **integral wind-up**. When the robot is put down, the giant integral steers hard long after the error has gone. Reproduce it by holding the robot in the air for 2 seconds:

```python
from pid_line import run, score

for i_max in (0.05, 10):      # clamped I, and effectively no clamp
    o, s, c = score(run(10, 10, 0.6, hold=2.0, i_max=i_max))
    print(f"i_max={i_max}: overshoot {o:.1f} cm, offset on curve {c:.2f} cm")
```

With the clamp, the robot swings 1.5 cm past the line and is back on it about 0.6 seconds later. Without it, it swings **38 cm** past, far out of the sensor's view, and never finds the tape again: a robot on the gravel. Clamping the I term to a small amount (here 0.05 m/s of steering) is the simplest fix. Also reset the integral when the robot stops or is lifted, and stop adding to it while the motors are at their limit.

## The Results Table

| Setting | Kp | Ki | Kd | Overshoot | Settling time | Offset on curve |
|---|---|---|---|---|---|---|
| P too small | 1 | 0 | 0 | 2.2 cm | 6.2 s | 2.21 cm |
| P too big | 20 | 0 | 0 | 2.7 cm | never (wobbles) | 0.72 cm |
| P = 10 | 10 | 0 | 0 | 2.5 cm | 1.5 s | 0.23 cm |
| PD | 10 | 0 | 0.6 | 0.9 cm | 0.5 s | 0.23 cm |
| PID | 10 | 10 | 0.6 | 1.4 cm | 0.6 s | 0.01 cm |
| Ziegler-Nichols | 11.4 | 47.5 | 0.68 | 1.4 cm | 0.7 s | 0.02 cm |

Read it from top to bottom and you have the whole story: P sets the strength, D removes the ringing, I removes the steady offset.

## A Tuning Recipe You Can Use on Any Robot

This is the order to follow, in simulation and on real machines. Shwiya b shwiya: little by little.

1. **Set Ki and Kd to zero.**
2. **Raise Kp** until the robot follows the line and responds briskly. Keep raising it until it starts to wobble steadily. Note that gain.
3. **Back Kp off to about half** the wobble gain.
4. **Raise Kd** in small steps until the overshoot and ringing after a disturbance are gone. Stop as soon as they are; listen for buzzing motors.
5. **Add a little Ki**, only if there is a steady offset, for example on curves or when one motor is weaker than the other. Raise it until the offset disappears, and no further.
6. **Clamp the integral** and reset it when the robot stops.
7. **Test the hard cases**: the tightest curve, a start far off the line, a push by hand, a low battery. Retune if needed.

Change one gain at a time and write every run down.

### Ziegler-Nichols in Two Minutes

Ziegler-Nichols, a rule of thumb from the 1940s, turns step 2 into gains. With I and D at zero, raise Kp until the system oscillates steadily: that is the **ultimate gain Ku**, and one full swing takes the **period Tu**. Then:

```python
Ku, Tu = 19, 0.48          # measured in our simulation: steady wobble at Kp of about 19
kp = 0.6 * Ku              # 11.4
ki = 1.2 * Ku / Tu         # 47.5
kd = 0.075 * Ku * Tu       # 0.68
```

These gains worked here (last row of the table), partly because the clamp kept the large Ki in check; with a much looser clamp the overshoot almost doubled to 2.7 cm. Ziegler-Nichols gains are aggressive: treat them as a starting point. And find Ku on a test track, not on a narrow rail.

## From Simulation to a Real Robot

### Keep the sample time steady

If your loop sometimes takes 10 ms and sometimes 40 ms, the I and D terms are wrong. Use the measured time since the last loop as `dt`, and keep the loop light: no serial printing every cycle. 100 Hz is plenty for a small line follower.

### Filter the D term

Noise hits D hardest. In the simulation with 2 mm of sensor noise, the steering command jumped about 0.33 m/s from step to step (root mean square) with a raw D term, and about 0.09 m/s with this filtered version:

```python
import pid_line as sim

class FilteredPID(sim.PID):
    """PID with a low-pass filter on the D term."""
    def __init__(self, *args, alpha=0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha, self.d_smooth = alpha, 0.0

    def update(self, error, dt):
        self.integral += error * dt
        if self.ki > 0:
            limit = self.i_max / self.ki
            self.integral = max(-limit, min(limit, self.integral))
        if self.prev_error is not None:
            d_raw = (error - self.prev_error) / dt
            self.d_smooth += self.alpha * (d_raw - self.d_smooth)
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * self.d_smooth
```

A smaller `alpha` smooths more but adds delay. If your setpoint ever changes, take the derivative of the **reading** instead of the error, to avoid a jolt known as derivative kick.

### Respect motor saturation

When the controller asks for more than full speed, the extra is lost while the integral keeps growing. Clamp the wheel commands and the integral; a lower base speed in tight curves leaves room for steering.

### Scale the sensor to a centred error

Many sensor bars report a position number, not centimetres. Subtract the reading for "tape in the middle" so the centre is zero, and decide which side is positive. A backwards sign is the classic first-day bug: the robot steers away from the line at full speed.

### MicroPython code for the real loop

The same loop in MicroPython, for a board such as a Raspberry Pi Pico. `read_line_error()` and `set_wheels()` stand in for your own sensor and motor code; retune the gains on your machine.

```python
import time

KP, KI, KD = 10.0, 10.0, 0.6
I_MAX = 0.05
BASE = 0.30

integral, prev_error, d_smooth = 0.0, None, 0.0
last = time.ticks_us()

while True:
    now = time.ticks_us()
    dt = time.ticks_diff(now, last) / 1_000_000
    if dt < 0.01:                     # run at about 100 Hz
        continue
    last = now

    error = -read_line_error()        # SENSE: metres, positive = robot left of line
    integral += error * dt            # DECIDE
    if KI > 0:
        integral = max(-I_MAX / KI, min(I_MAX / KI, integral))
    if prev_error is not None:
        d_smooth += 0.3 * ((error - prev_error) / dt - d_smooth)
    prev_error = error
    turn = KP * error + KI * integral + KD * d_smooth

    set_wheels(BASE - turn, BASE + turn)   # ACT: clamp inside set_wheels
```

On an Arduino the structure is identical: `micros()` for timing, `analogRead()` for sensors, `analogWrite()` for the motor PWM pins. Add a stop rule: if the sensor sees no line for more than a moment, stop the motors and reset the integral.

## When PID Is Not Enough

- **It only reacts.** A robot that knows a curve is coming can plan ahead. **Model predictive control** uses a model of the robot to plan the next moments of steering.
- **One set of gains for every situation.** Gains for a dry rail at 0.3 m/s may not suit a dusty one at 0.6 m/s. **Gain scheduling** switches gains by speed or conditions.
- **Hard-to-model machines.** A walking robot or a drone in gusty wind is hard to describe with equations. This is where **learning-based control** fits: a reinforcement learning agent learns a controller by trial and error, usually in simulation first. Start with [Train Your First Reinforcement Learning Agent](/guides/train-your-first-reinforcement-learning-agent-gymnasium-and-stable-baselines3).

Even learning-based robots usually keep PID loops at the bottom of the stack, holding motor speeds and joint angles. Learn PID first; it will be there whatever you build next.

## Common Mistakes

- **Tuning all three gains at once.** You cannot tell which one caused what.
- **A backwards error sign.** Flip the sign of the error, not of the gains.
- **Too much D on a noisy sensor.** Buzzing motors; filter D or lower Kd.
- **No integral clamp.** Perfect until someone lifts the robot.
- **An irregular loop time.** Prints and delays in the loop make I and D unreliable.
- **Tuning on one easy straight.** Test the tightest curve and an off-line start.
- **Trusting simulation gains on hardware.** Keep the method; retune the numbers.

## Checklist

- [ ] The error has the right sign and is zero when the line is centred.
- [ ] The loop runs at a steady rate and uses the measured `dt`.
- [ ] Kp was raised until wobble, then backed off to about half.
- [ ] Kd removes overshoot and ringing without buzzing motors.
- [ ] Ki is only as large as needed to remove the steady offset.
- [ ] The integral is clamped and reset when the robot stops or is lifted.
- [ ] The D term is filtered if the sensor is noisy.
- [ ] Wheel commands are clamped to what the motors can do.
- [ ] The robot stops if it loses the line.
- [ ] Overshoot, settling time and offset are written down for every change.
- [ ] Tested on the tightest curve, from an off-line start and with a push by hand.

## Next Steps

Change one thing at a time in the simulation: a tighter curve (`R = 0.5`), `DELAY = 8`, double the noise, and retune with the recipe. You will feel how delay and noise limit any controller. Then put the MicroPython loop on a real robot and fill in your own results table.

Tuned this way, a cleaning robot rolls down the panel rows as if on rails, which, in a way, it is. Shwiya b shwiya: little by little, every robot finds its line.
