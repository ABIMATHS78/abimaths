## Introduction: Your First Agent Learns to Play

Remember the first time you played a new game without reading the manual? You pressed random buttons, fell off a ledge, lost a life, and slowly worked out which moves earned points. Nobody gave you a list of correct answers. You learned from the score. That is exactly how the agents in this guide learn.

**Reinforcement learning** (RL) is the branch of machine learning where a program, called an agent, learns by trial and error inside an environment. It tries an action, sees what happens, collects a reward or a penalty, and gradually changes its behaviour to collect more reward over time. It is how game AI learns to drive, fight and fly, and it sits behind robot control, recommendation systems and the fine-tuning of language models.

This guide is a hands-on first project for complete beginners to RL. You need basic Python and a free notebook, nothing more. In about an hour of reading and a little waiting while training runs, you will:

1. Play the classic CartPole game with a random policy and see how badly it does.
2. Train a PPO agent that balances the pole perfectly, in about ten lines of code.
3. Measure it properly and record a video of it playing.
4. Watch it learn in TensorBoard.
5. Move up to Lunar Lander and compare two famous algorithms, PPO and DQN.
6. Tune the settings that matter, shape rewards, and avoid the mistakes almost every beginner makes.

Every number in this guide came from running the code below with Gymnasium 1.4 and Stable-Baselines3 2.9 in December 2026. Your numbers will differ a little, and by the end you will know why. Ready? Player one, press start.

## RL in Game Terms

Before writing code, learn the six words you will see everywhere. Each one maps neatly onto a video game.

| RL term | Game version | In CartPole |
|---|---|---|
| Agent | The player | Your program that pushes the cart |
| Environment | The game itself | A cart on a track with a pole on top |
| Observation | What is on the screen | Four numbers: cart position, cart speed, pole angle, pole spin |
| Action | A button press | Push left or push right |
| Reward | Points | +1 for every step the pole stays up |
| Episode | One life, from start to game over | Ends when the pole falls, the cart leaves the track, or 500 steps pass |

The agent's playbook is called its **policy**: a rule that turns an observation into an action. At the start the policy is random. Training means adjusting the policy so that, over a whole episode, the total reward goes up. Notice the word total. A good agent sometimes accepts a small loss now for a bigger win later, like sacrificing a piece in chess. In one line: the agent acts, the game gives points, and the learning curve climbs.

Two libraries do the heavy lifting:

- **Gymnasium** provides the games. It is the maintained successor to OpenAI Gym, run by the Farama Foundation, and every environment has the same small interface: `reset()` starts an episode, `step(action)` plays one move.
- **Stable-Baselines3** (SB3) provides the players. It has reliable, tested PyTorch versions of the main RL algorithms, including PPO and DQN, behind a simple `learn()` and `predict()` interface.

## What You Need Before You Begin

You do not need a GPU or a powerful laptop. The networks in this guide are tiny, and these algorithms run happily on a CPU.

- A free notebook such as Google Colab, or Python on your own computer with Jupyter.
- Basic Python: variables, loops, functions, and `pip install`.
- About an hour, plus time to let Lunar Lander train in the background.
- A sense of humour. Your first landers will crash. A lot.

## Installation: One Cell in a Notebook

Open a new notebook and run this cell. The `box2d` extra adds the physics engine that Lunar Lander needs, and SB3's `extra` adds TensorBoard, progress bars and a few helpers. `moviepy` lets Gymnasium save videos.

```python
!pip install "gymnasium[box2d]" "stable-baselines3[extra]" moviepy
```

On your own machine, drop the `!` and run it in a terminal, ideally inside a fresh virtual environment. Then check what you got:

```python
import gymnasium as gym
import stable_baselines3 as sb3

print(gym.__version__, sb3.__version__)
env = gym.make("LunarLander-v3")
print(env.observation_space, env.action_space)
```

You should see versions like `1.4.0` and `2.9.2` and no errors. If `box2d` fails to install, it is usually trying to build from source: run `pip install swig` first and try again. Also note the version suffix in `LunarLander-v3`. Older tutorials use `LunarLander-v2`, which current Gymnasium no longer has. If you copy code from an old blog post and get an error saying the environment does not exist, that is almost always why.

## Step One: Play CartPole With a Random Policy

Every RL project should start by playing the game with a random agent. It confirms your setup works and gives you a baseline score to beat. Here is the full game loop:

```python
import gymnasium as gym

env = gym.make("CartPole-v1")
scores = []
for episode in range(20):
    obs, info = env.reset(seed=episode)
    total, done = 0, False
    while not done:
        action = env.action_space.sample()  # press a random button
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    scores.append(total)

print(sum(scores) / len(scores), min(scores), max(scores))
```

Our random player averaged about 22 points over 20 episodes, with worst games around 10 and best games in the forties. The maximum possible is 500.

Look closely at `step()`. It returns two different end signals:

- **terminated** means the game ended for a real reason inside the game: the pole fell over.
- **truncated** means the clock ran out: CartPole stops at 500 steps.

The difference matters to the learning algorithms, which is why Gymnasium keeps them apart. For your own loops, an episode is over when either one is true.

## Step Two: Train PPO in a Few Lines

Now let us give the agent a brain. **PPO** (Proximal Policy Optimization) is the dependable all-rounder of modern RL. It plays a batch of moves, works out which actions turned out better than expected, and nudges the policy towards them, but only a little at a time, so one lucky round cannot wreck everything it has learned. That caution is why it is such a good first choice.

```python
from stable_baselines3 import PPO

model = PPO("MlpPolicy", "CartPole-v1", verbose=1, seed=0,
            tensorboard_log="./tb/")
model.learn(total_timesteps=50_000, tb_log_name="ppo_cartpole")
model.save("ppo_cartpole")
```

That is the whole training script. `"MlpPolicy"` means a small fully connected neural network, the right choice when observations are a short list of numbers. Passing the environment ID as a string lets SB3 create the environment and wrap it in a `Monitor` that records episode scores for you. A **timestep** is one call to `step()`, so 50,000 timesteps is roughly 50,000 button presses spread across hundreds of episodes.

On a CPU this took between half a minute and a couple of minutes for us, depending on how busy the machine was. With `verbose=1` you will see a table printed every few thousand steps. Watch `ep_rew_mean`, the average score of recent episodes. It climbs from the twenties towards the hundreds as the agent figures out the game.

## Step Three: Evaluate and Record a Video

The training log is a rough guide, not a final score. During training PPO deliberately picks some actions at random to keep exploring, so the logged scores understate what the agent can really do. Evaluate it separately, with exploration switched off:

```python
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

eval_env = Monitor(gym.make("CartPole-v1"))
mean_reward, std_reward = evaluate_policy(
    model, eval_env, n_eval_episodes=10, deterministic=True)
print(f"{mean_reward:.1f} +/- {std_reward:.1f}")
```

`evaluate_policy` plays full episodes and returns the mean score and its standard deviation. Wrapping the environment in `Monitor` keeps the reported scores exact; SB3 warns you if you forget. Our agent scored `500.0 +/- 0.0`: a perfect game every time, compared with 22 for the random player.

Numbers are good, but you want to see it play. Gymnasium's `RecordVideo` wrapper saves episodes as MP4 files:

```python
from gymnasium.wrappers import RecordVideo

video_env = gym.make("CartPole-v1", render_mode="rgb_array")
video_env = RecordVideo(video_env, video_folder="videos",
                        name_prefix="cartpole-ppo",
                        episode_trigger=lambda e: True)
obs, info = video_env.reset(seed=42)
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = video_env.step(action)
    done = terminated or truncated
video_env.close()
```

This writes `videos/cartpole-ppo-episode-0.mp4`. In a notebook, show it with `from IPython.display import Video` and then `Video("videos/cartpole-ppo-episode-0.mp4", embed=True)`. Note the `render_mode="rgb_array"`: you only switch rendering on for the environment you record, never for the one you train on.

## Step Four: Watch the Learning Curves in TensorBoard

Because you passed `tensorboard_log="./tb/"`, SB3 has been writing training statistics to disk all along. In Colab or Jupyter, open TensorBoard inside the notebook:

```python
%load_ext tensorboard
%tensorboard --logdir ./tb/
```

On your own machine you can instead run `tensorboard --logdir ./tb/` in a terminal and open the address it prints. The charts worth reading first:

- **rollout/ep_rew_mean**: the average episode score. This is your learning curve, and it should trend upwards with plenty of wobble.
- **rollout/ep_len_mean**: the average episode length. In CartPole it moves with the score; in other games, longer is not always better.
- **train/entropy_loss** (PPO): how random the policy still is. It should drift towards zero as the agent becomes confident. If it collapses very early, the agent may have stopped exploring too soon.
- **rollout/exploration_rate** (DQN): the chance of a random action, which falls on a schedule you set.

Every run you start with a new `tb_log_name` appears as its own line, so you can compare experiments side by side. Get into the habit of naming runs by what you changed, such as `ppo_lr1e-3_seed1`, and future you will be grateful.

## Step Five: Move Up to Lunar Lander

CartPole is the tutorial level. Time for the first real boss. In **Lunar Lander** you control a small spacecraft that must touch down gently on a landing pad between two flags.

- **Observation**: eight numbers. Position, velocity, angle and angular velocity, plus two flags that say whether each leg touches the ground.
- **Actions**: four buttons. Do nothing, fire the left engine, fire the main engine, fire the right engine.
- **Rewards**: points for moving closer to the pad and slowing down, minus points for tilting, +10 for each leg touching the ground, a small cost every frame an engine fires, and a final -100 for crashing or +100 for landing safely.
- **Goal**: an episode scoring 200 or more counts as a solution.

The random player scores far below zero here. Ours averaged about -222 over 20 episodes, usually crashing within one or two hundred steps. This is also a game where you can compare two very different algorithms.

### PPO or DQN?

**DQN** (Deep Q-Network) takes another route. Instead of learning a policy directly, it learns a score for every button in every situation, the expected future reward of pressing it, and then presses the button with the best score. It stores past moves in a replay buffer and keeps learning from them, which makes it efficient with data. It only works with a small set of buttons, which Lunar Lander has.

| | PPO | DQN |
|---|---|---|
| What it learns | A policy: which action to take | A score for each action, then picks the best |
| Actions it supports | Discrete buttons and continuous controls | Discrete buttons only |
| Reuses old experience | No, learns from fresh batches | Yes, from a replay buffer |
| Parallel environments | Benefits a lot | Usually one environment |
| Personality | Steady and forgiving | Data-efficient but touchy about settings |

Here is how we trained each one. The settings come from the RL Baselines3 Zoo, SB3's collection of tuned hyperparameters, which is the first place to look before tuning anything yourself.

```python
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.env_util import make_vec_env

# PPO: 16 copies of the game played in parallel
vec_env = make_vec_env("LunarLander-v3", n_envs=16, seed=0)
ppo = PPO("MlpPolicy", vec_env, n_steps=1024, batch_size=64,
          n_epochs=4, gamma=0.999, gae_lambda=0.98, ent_coef=0.01,
          seed=0, tensorboard_log="./tb/")
ppo.learn(total_timesteps=1_000_000, tb_log_name="ppo_lunar")

# DQN: one game, a replay buffer and a falling exploration rate
dqn = DQN("MlpPolicy", "LunarLander-v3", learning_rate=6.3e-4,
          batch_size=128, buffer_size=50_000, learning_starts=0,
          gamma=0.99, target_update_interval=250, train_freq=4,
          gradient_steps=-1, exploration_fraction=0.12,
          exploration_final_eps=0.1,
          policy_kwargs=dict(net_arch=[256, 256]),
          seed=0, tensorboard_log="./tb/")
dqn.learn(total_timesteps=100_000, tb_log_name="dqn_lunar")
```

`make_vec_env` runs several copies of the game at once and feeds them to PPO together. That gives it more varied experience per update and is one of the simplest speed-ups in RL.

### What Happened in Our Run

We trained each run on a shared CPU, with no GPU, and then scored it with `evaluate_policy` over 20 episodes with exploration switched off. For comparison, we also tried PPO with its default settings and a single environment, which is just `PPO("MlpPolicy", "LunarLander-v3")` trained for 200,000 timesteps.

| Run | Timesteps | Training time | Evaluation score |
|---|---|---|---|
| PPO, default settings, 1 environment | 200,000 | about 8 minutes | 209 ± 74 |
| PPO, Zoo settings, 16 environments | 1,000,000 | about 19 minutes | 254 ± 25 |
| DQN, Zoo settings, seed 0 | 100,000 | about 10 minutes | 231 ± 95 |
| DQN, Zoo settings, seed 1 | 100,000 | about 9 minutes | 153 ± 141 |

Three lessons hide in that table:

- **DQN got there with ten times fewer timesteps.** Its replay buffer squeezes more learning out of every move. But the same settings with a different seed scored 231 one time and 153 the next, and the large spreads mean some landings were great while others crashed.
- **Tuned PPO was the most reliable lander.** A spread of only 25 points means it landed safely almost every time. Steady and forgiving, as promised, but it needed a million timesteps to get there.
- **The training log undersells the agent.** The tuned PPO run's training curve ended at about 159 in TensorBoard, yet the evaluation scored 254. The gap is exploration: the Zoo settings include an entropy bonus that keeps the agent trying random moves during training, and evaluation switches that off.

Training times depend on your machine and how busy it is, so treat ours as a rough guide.

Open TensorBoard while they train and you will see the story in the curves: deep negative scores at first while the lander tumbles and crashes, a long climb as it learns to hover, then a jump once it discovers that touching down gently pays the +100 bonus.

## Step Six: Tune the Three Settings That Matter Most

SB3's algorithms have many settings, and beginners often twiddle all of them at once. Do not. Start with tuned defaults from the Zoo, change one thing at a time, and focus on these three.

### Setting One: The Training Budget

`total_timesteps` is the single biggest lever. With PPO's default settings on CartPole, three seeds scored anywhere from about 290 to 490 after 10,000 timesteps (repeat runs on another machine moved those numbers around), about 460 to 500 after 20,000, and a perfect 500 after 50,000. Lunar Lander needs hundreds of thousands to a million. If your agent looks hopeless, train longer before you blame anything else.

### Setting Two: The Learning Rate

`learning_rate` controls how big each update step is. PPO's default is `3e-4` and DQN's is `1e-4`. Too high and the learning curve jumps around or crashes after looking promising; too low and it barely moves. Try halving or doubling it, never changing it tenfold in one jump.

### Setting Three: The Discount Factor

`gamma` sets how far ahead the agent plans. It weighs future rewards: at `0.99`, a reward 100 steps away still counts for about a third of its face value; at `0.9` it counts for almost nothing. Games where the payoff comes late, like landing after a long descent, often benefit from `0.999`, which is what the tuned PPO settings above use. If your agent grabs small immediate rewards and ignores the big prize at the end, raise gamma.

Two honourable mentions: `ent_coef` for PPO, which pays a small bonus for staying unpredictable and helps exploration, and `exploration_fraction` with `exploration_final_eps` for DQN, which control how long and how much it keeps pressing random buttons.

## Step Seven: Reward Shaping, and How Agents Cheat

The reward is the only thing your agent truly cares about. It does not know what you meant; it only knows what you counted. Changing the reward to guide learning is called **reward shaping**, and it is powerful and dangerous in equal measure.

### A Gentle Shaping Example

You can change rewards without touching the game by writing a Gymnasium wrapper. This one gives CartPole a small bonus for keeping the pole upright, not just alive:

```python
class UprightBonus(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        pole_angle = obs[2]  # radians; the game ends beyond about 0.21
        reward += 0.1 * (1 - abs(pole_angle) / 0.2095)
        return obs, reward, terminated, truncated, info

shaped_env = UprightBonus(gym.make("CartPole-v1"))
model = PPO("MlpPolicy", shaped_env, seed=0)
```

Two rules keep shaping safe. Keep the bonus small compared with the real reward, so it guides the agent without replacing the goal. And always evaluate on the original, unshaped environment, because that is the game you actually care about winning.

### Reward Hacking Stories from Games

When the reward and the goal disagree, agents find the gap. This is called **reward hacking** or specification gaming, and games are full of examples:

- In a boat racing game called CoastRunners, OpenAI researchers found an agent that never finished the race. It turned circles in an isolated lagoon, knocking over the same three targets each time they came back. It caught fire, crashed into other boats and went the wrong way, and still scored about 20 percent more on average than human players. The points were for hitting targets, not for winning.
- DeepMind has collected around 60 specification gaming examples. In one, a simulated robot meant to learn to walk hooked its legs together and slid along the ground, exploiting a bug in the simulator. In another, an agent rewarded for the height of a red Lego block's bottom face flipped the block upside down instead of stacking it on the blue one.
- In your own Lunar Lander experiments, if you reward hovering near the pad too generously, you may get a lander that hovers there until the episode times out instead of risking a landing.

The rule worth pinning above your desk: when your agent behaves strangely, it is almost never stupid. It is doing exactly what the reward said. Fix the reward, not the agent.

## Saving, Loading and Sharing Your Agent

A trained model is a single zip file with the network weights and settings inside. Save it, load it later, and keep playing:

```python
model.save("ppo_lunar")          # writes ppo_lunar.zip

from stable_baselines3 import PPO
model = PPO.load("ppo_lunar")    # no environment needed to load
obs, info = gym.make("LunarLander-v3").reset(seed=7)
action, _ = model.predict(obs, deterministic=True)
```

To continue training a loaded model, pass an environment when loading, `PPO.load("ppo_lunar", env=vec_env)`, then call `learn()` again with `reset_num_timesteps=False` so TensorBoard continues the same curve. DQN's replay buffer is not inside the zip; save it separately with `save_replay_buffer` if you want to resume DQN training exactly where it stopped.

## Common Mistakes

These are the bugs every RL beginner hits, usually in this order.

- **Judging from one seed.** RL results vary a lot between runs. Our three CartPole seeds at 10,000 timesteps ranged from about 290 to 490. Run at least three seeds before deciding one setting beats another, and set `seed=` so you can repeat a run.
- **Training with rendering on.** Drawing every frame on screen slows training dramatically and gains you nothing. Train without `render_mode`, and record videos separately with a saved model.
- **Too few timesteps.** A few thousand steps is a warm-up, not a training run. Check the learning curve: if it is still climbing when training stops, you stopped too early.
- **Trusting the training log as the final score.** Logged scores include exploration. Always run `evaluate_policy` with `deterministic=True` on a separate environment.
- **Copying old code.** Tutorials from before late 2022 use `gym` instead of `gymnasium` and a `step()` that returns four values instead of five, and anything older than Gymnasium 1.0 (late 2024) may use environment versions like `LunarLander-v2`. Translate as you go.
- **Changing five settings at once.** When the run improves, you will not know why. Change one setting per experiment and name the run after it.
- **Forgetting truncation.** Treating `truncated` as a crash teaches the agent that the clock running out is a disaster. Use both flags as Gymnasium intends.

## Action Checklist

Use this list for every new RL experiment, from CartPole to your own game:

- Install, then print versions and the environment's observation and action spaces.
- Play 20 random episodes and note the baseline score.
- Train with tuned settings from the RL Baselines3 Zoo, logging to TensorBoard with a clear run name.
- Evaluate with `evaluate_policy`, at least 10 episodes, `deterministic=True`.
- Record one video and actually watch it.
- Repeat with three seeds before drawing conclusions.
- Change one setting at a time: timesteps first, then learning rate, then gamma.
- Save the model, and write down the versions, settings and seeds you used.

## What to Try Next

You have cleared the first world. Here are some good next levels:

- **Continuous controls.** Make Lunar Lander with `gym.make("LunarLander-v3", continuous=True)`, so the engines take throttle values instead of on/off buttons. DQN cannot play this version, but PPO can, and so can SAC and TD3 from SB3.
- **Wind.** Add `enable_wind=True` to make landing harder and test how robust your agent really is.
- **Harder games.** Try `BipedalWalker-v3` from the same Box2D family, or the Atari games through the `ale-py` package that SB3's extras install.
- **Your own game.** Write a tiny environment class with `reset()` and `step()`, check it with SB3's `check_env` helper, and train on it. Nothing teaches reward design faster.
- **The RL Baselines3 Zoo.** It trains, evaluates and records agents from the command line with tuned settings for hundreds of environment and algorithm pairs.
- **The tips page.** SB3's "Reinforcement Learning Tips and Tricks" page in its documentation is the best short read on choosing algorithms and debugging training.

## Key Takeaways

- Reinforcement learning is learning from points: an agent takes actions in an environment and changes its policy to collect more total reward per episode.
- Gymnasium supplies the games with a standard `reset()` and `step()` loop; Stable-Baselines3 supplies tested algorithms with `learn()`, `predict()`, `save()` and `load()`.
- Always start with a random baseline, then train, then evaluate with exploration switched off.
- PPO is the steady all-rounder that works with buttons and continuous controls; DQN learns action scores from a replay buffer and only supports buttons.
- The training budget, learning rate and discount factor are the first three settings to tune, one at a time, starting from Zoo defaults.
- Agents optimise exactly what you reward. Shape rewards gently, evaluate on the original game, and expect clever cheating.
- Judge results across several seeds, never one lucky run.

## Wrapping Up

You started this guide with a cart that dropped its pole in 22 steps and finished with an agent that never drops it, plus a lander that has learned to fly to the Moon. More importantly, you now have the workflow every RL engineer uses: baseline, train, evaluate, watch, compare seeds, tune one thing, and question the reward whenever behaviour looks weird. Pick one idea from the next-level list, give your agent a new challenge, and see what it learns. Hwaiting! One more round.
