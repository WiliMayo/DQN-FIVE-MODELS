# Crowd navigation with five value networks

A robot learns to drive through an S-shaped track, from a start point to a goal, without hitting the walls or the
other agents ("humans"). The project trains and compares five networks on the same task:

| `--policy` | Network | How it reads the humans |
|---|---|---|
| `cadrl` | MLP | One human at a time; the worst case decides |
| `lstm_rl` | LSTM | As a sequence, from the farthest to the closest |
| `sarl` | Attention | All together, weighted by importance |
| `gru` | Bidirectional GRU + attention | As a sequence, then weighted by importance |
| `st2` | Spatial-temporal transformer | The last 3 observations of all humans |

It builds on [CrowdNav / SARL](https://github.com/vita-epfl/CrowdNav) ([paper](https://arxiv.org/pdf/1809.08835)) and
[SARL*](https://github.com/LeeKeyu/sarl_star) ([paper](https://ieeexplore.ieee.org/abstract/document/8961764)).
The previous README, with the demo videos, is in [old_readme.md](old_readme.md).

**Contents:** [How it works](#how-it-works) · [Installation](#installation) · [Quick check](#quick-check) ·
[Training](#training) · [Testing](#testing) · [Generating GIFs](#generating-gifs) ·
[Adjusting the rewards](#adjusting-the-rewards) · [Project structure](#project-structure) ·
[Troubleshooting](#troubleshooting)

## How it works

**The task.** The robot starts at (9, -11) and must reach (-10, 31). A* finds the shortest path once, and 40 way points
taken from it guide the robot: its current goal is always the next way point. An episode ends when the robot reaches
the goal, hits a human, hits a wall or runs out of time.

**Choosing an action.** The networks do not output actions. They estimate the value of a state, V(s). At every step
(0.25 s) the robot tries its 57 possible actions (speed and turn) in a one-step simulation and takes the one with the
highest `reward + discount * V(next state)`. The reward therefore matters twice: it trains the network, and it also
decides each action.

**Training** has two phases:

1. *Imitation learning (IL)*: the ORCA planner drives the robot and the network learns the value of the states it visits.
   Saved as `il_model.pth`.
2. *Reinforcement learning (RL)*: the network drives, with some random actions (epsilon) that decrease over time.
   Saved as `rl_model.pth` every 1000 episodes.

**Scenarios.** The episode number selects the scenario, so all three are always mixed:

| Case number % 3 | Scenario | Humans |
|---|---|---|
| 0 | `no` | None nearby (placed far away) |
| 1 | `circle_crossing` | All moving |
| 2 | `circle_static` | 2 still, the rest moving |

## Installation

Checked with Python 3.10 on Ubuntu 22.04. You need `git`, `cmake` and a C++ compiler
(`sudo apt install git cmake g++ python3-venv`).

```bash
git clone https://github.com/WiliMayo/DQN-FIVE-MODELS.git
cd DQN-FIVE-MODELS
python3 -m venv ../dqn-venv
source ../dqn-venv/bin/activate

pip install torch
pip install "numpy<2" scipy matplotlib pandas sympy pillow gitpython "gym==0.19.0" "cython<3" setuptools

# ORCA simulator
git clone https://github.com/sybrenstuvel/Python-RVO2.git
cd Python-RVO2 && python setup.py build && python setup.py install && cd ..

# this project (--no-deps: the versions above replace the ones in setup.py)
pip install --no-deps -e .
```

An NVIDIA GPU is optional: add `--gpu` to use it. Without it everything runs on the CPU, including the models saved on a
GPU.

**Run every command below from the `crowd_nav/` folder**, because the paths are relative to it:

```bash
cd crowd_nav
```

## Quick check

A real training takes days. To confirm that everything works, run a tiny one first (a few minutes):

```bash
mkdir -p configs/quick && cp configs/*.config configs/quick/
sed -i 's/^time_limit.*/time_limit = 30/; s/^val_size.*/val_size = 3/; s/^test_size.*/test_size = 3/; s/^human_num.*/human_num = 3/' configs/quick/env.config
sed -i 's/^il_episodes.*/il_episodes = 30/; s/^il_epochs.*/il_epochs = 5/; s/^train_episodes.*/train_episodes = 2/; s/^checkpoint_interval.*/checkpoint_interval = 1/' configs/quick/train.config

python train.py --policy gru --output_dir trained_models/train_0_2000ed_gru \
  --env_config configs/quick/env.config --policy_config configs/quick/policy.config --train_config configs/quick/train.config
python test.py --policy gru --model_dir trained_models/train_0_2000ed_gru
```

Both must finish without errors. The robot will drive badly: this only checks the installation.

## Training

```bash
python train.py --policy sarl    --output_dir trained_models/train_13_2000ed_sarl --gpu
python train.py --policy cadrl   --output_dir trained_models/train_14_2000ed_cadrl --gpu
python train.py --policy lstm_rl --output_dir trained_models/train_15_2000ed_lstm --gpu
python train.py --policy gru     --output_dir trained_models/train_16_2000ed_gru --gpu

# ST2 needs its own training configuration (AdamW and other learning rates)
python train.py --policy st2     --output_dir trained_models/train_17_2000ed_st2 --train_config configs/train_st2.config --gpu
```

- **Always give `--policy` and `--output_dir`.** The defaults do not match each other.
- **Name the folder `train_<number>_<epsilon_decay>ed_<network>`.** GIFs only work with this pattern, and it reminds you
  of the `epsilon_decay` you used (`2000ed` = 2000 episodes).
- **Use a new folder for every experiment.** The three configuration files are copied into it, and testing reads those
  copies, not the ones in `configs/`.

If the folder already exists, the script asks `Overwrite the folder? (y/n)`:

| Answer | Result |
|---|---|
| `y` | **Deletes the folder** and starts from zero |
| `n` | Keeps the configuration *saved in the folder*, reuses `il_model.pth` if it exists and starts RL again. `output.log` is overwritten |
| any, with `--resume` | Continues from `rl_model.pth` with the minimum epsilon. The episode counter starts again at 0 |

### Settings you may want to change

| File | Setting | Meaning |
|---|---|---|
| `configs/train.config` | `il_episodes`, `il_epochs` | Amount of imitation learning |
| | `train_episodes`, `sample_episodes` | RL iterations and episodes simulated in each one (keep `sample_episodes` at 3 or more) |
| | `epsilon_start`, `epsilon_end`, `epsilon_decay` | Random exploration |
| | `il_learning_rate`, `rl_learning_rate` | Learning rates |
| | `evaluation_interval`, `checkpoint_interval` | How often it validates and saves |
| `configs/env.config` | `human_num`, `time_limit` | Difficulty of the episodes |
| | `val_size`, `test_size` | Episodes per validation and per test (3 or more) |
| | `[reward]` | See [Adjusting the rewards](#adjusting-the-rewards) |
| `configs/policy.config` | one section per network | Layer sizes |
| | `[state]` | Corrections to the network input; keep them all `true` for new models |

These settings are read but **have no effect** on this track: `train_val_sim`, `test_sim` (the case number selects the
scenario), `square_width` and `circle_radius`.

The track itself is not in the configuration files. Its geometry is written in `crowd_sim/envs/crowd_sim.py`,
`crowd_sim/envs/policy/orca.py`, `crowd_sim/envs/utils/env.py` and `crowd_sim/envs/utils/Astar.py`, and all four must
change together.

### Following the progress

Every 1000 episodes the network is validated on 300 episodes:

```bash
grep "VAL" trained_models/train_13_2000ed_sarl/output.log | grep -v "In each"
```

```
VAL   in episode 4000 has success rate: 0.99, collision rate: 0.01, timeout rate: 0.00, collisionwall rate: 0.00, nav time: 26.16, average speed: 3.75, path length: 98.22, total reward: 1.0364
```

As a reference, this is how the included SARL model `train_11_4000ed_sarl` evolved:

| Episode | Success | Hits a human | Timeout | Hits a wall | Time (s) |
|---|---|---|---|---|---|
| 0 | 0.00 | 0.03 | 0.07 | 0.90 | 62.9 |
| 1000 | 0.32 | 0.03 | 0.31 | 0.35 | 51.5 |
| 2000 | 0.76 | 0.05 | 0.15 | 0.03 | 36.4 |
| 4000 | 0.99 | 0.01 | 0.00 | 0.00 | 26.2 |
| 8000 | 0.96 | 0.01 | 0.02 | 0.00 | 20.7 |

The line `In each scenarios, VAL ...` gives the same numbers for each scenario, in the order `no`, `circle_crossing`,
`circle_static`.

To plot one or two logs:

```bash
python utils/plot.py --plot_sr --plot_val trained_models/train_13_2000ed_sarl/output.log   # success rate
python utils/plot.py --plot_cr --plot_val trained_models/train_13_2000ed_sarl/output.log   # collisions with humans
python utils/plot.py --plot_time --plot_val trained_models/train_13_2000ed_sarl/output.log # duration of the episodes
python utils/plot.py --plot_reward --plot_val trained_models/train_13_2000ed_sarl/output.log # total reward
```

Use `--plot_train` instead of `--plot_val` for the training episodes. The names in the legend are fixed in the script
(`models = [...]`).

## Testing

```bash
python test.py --policy sarl --model_dir trained_models/train_11_4000ed_sarl --gpu | tee test_sarl.txt
```

It runs `test_size` episodes, always the same ones, and prints the same summary as the validation, plus the case numbers
that failed. The included models have `test_size = 3000`, which takes many hours. For a shorter test, lower `test_size`
in **the `env.config` of the model folder**.

| Option | Use |
|---|---|
| `--il` | Test the model as it was after imitation learning |
| `--visualize --test_case N` | Run one case and save a GIF |
| `--no_query_env` | Choose actions with a simplified reward and humans that keep their velocity |

### Included models

All of them are SARL. There are no fully trained weights of the other four networks yet.

| Folder in `trained_models/` | Last validation (success rate) |
|---|---|
| `train_11_4000ed_sarl` | 0.96 at episode 8000 |
| `train_12_2000ed_sarl` | 0.97 at episode 7000 |
| `train_2_2000ed` | 0.71 at episode 2000 |
| `train_1_4000ed` | 0.34 at episode 2000 |
| `train_3_4000ed` | Not validated after episode 0 |

The other folders there have no `rl_model.pth`.

## Generating GIFs

```bash
python test.py --policy sarl --model_dir trained_models/train_11_4000ed_sarl --visualize --test_case 1
```

This saves `trained_models/train_11_4000ed_sarl/gifs/SARL_4000_dyn_1.gif`. It takes a few minutes, almost all of them
writing the file. The message about `imagemagick` not being available is normal: Pillow is used instead.

- **Choose the scenario with the case number**: multiples of 3 have no humans (`no`), 1, 4, 7... have moving humans
  (`dyn`) and 2, 5, 8... mix still and moving ones (`stat`).
- **Another folder**: `--video_file path/to/folder`.
- **The model path must be relative and follow the pattern** `trained_models/train_<number>_<number>ed_<network>`,
  because the title is taken from it. With another name the script fails at the end, after running the episode.
- `python run_tests.py` generates three GIFs for each of the two best SARL models. Edit the lists at the top of the file
  to use yours.

**Reading the GIF**

| Element | Meaning |
|---|---|
| Magenta line | Shortest path (A*) |
| Black points on it / cyan points | Way points left / already passed |
| Numbered circles | Humans |
| Dotted trails | Where each agent has been |
| Dashed orange line | Goal |
| `Dist(v) wp` | Distance to the next way point along the axis being followed (`h` or `v`) |

## Adjusting the rewards

The reward of every step is a sum, computed at the end of `step()` in `crowd_sim/envs/crowd_sim.py`:

```
reward = R_danger + R_goal + R_collision + R_km + R_col_wall + R_wall_min_dist + R_way_point_dist + R_wp + timeout
```

### What each term does and where to change it

| Term (name in the log) | Value | When | Where |
|---|---|---|---|
| `R_goal` | +10 | Reaches the goal | `env.config`: `success_reward` |
| `R_collision` (`R_col`) | -25 | Hits a human | `env.config`: `collision_penalty` |
| `R_col_wall` | -25 | Hits a wall | `env.config`: `collision_wall_penalty` |
| `timeout` | -25 | Time runs out | `crowd_sim.py` |
| `R_danger` (`R_dan`) | +0.05 or -0.03 per step | Negative if a moving human is closer than `R_min` (0.3 m) or a still one is within `R_safe` (0.1 m) | Distances in `env.config`, values in `crowd_sim.py` |
| `R_km` | +0.05 or -0.5 per step | Negative if it moves 0.2 m or less in the step (slower than 0.8 m/s) | `crowd_sim.py` |
| `R_wall_min_dist` | -0.21 to 0 per step | Below 1.5 m, falls as the wall gets closer; +0.0025 farther away | `crowd_sim.py`: `r_wall_dist_reward` |
| `R_way_point_dist` | +0.03 or -0.04 per step | Gets closer to the next way point, or not | `crowd_sim.py` |
| `R_wp` | +0.015 to +0.585 | Each way point passed; the last ones are worth more (11.7 in total) | `crowd_sim.py`: `value_per_wp` |

These options of `[reward]` **do nothing** in training: `standard_variation`, `heading_reward`, `maintaining_reward` and
`discomfort_penalty_factor` (this last one is only used with `--no_query_env`). Do not delete them, the program needs to
find them. `discomfort_dist` only changes the space between the agents when they are placed. `R_stop_t` and
`R_way_point_dir` are computed in the code but are not part of the sum.

### Three things to know first

1. **The robot only sees about 5 seconds ahead.** The discount is 0.86 per step, so a reward 20 steps away counts 5 %.
   The goal cannot guide the robot from the start: the way points and the per-step terms do.
2. **The timeout penalty does not train the network.** Episodes that end in timeout are not stored
   (`crowd_nav/utils/explorer.py`), so making it larger will not fix timeouts.
3. **A robot that wanders still earns points.** `R_dan` and `R_km` give up to +0.10 per step just for moving safely.

### Procedure

**1. Find the main failure** in the last `VAL` line: hits humans, hits walls, or timeout. Look at the
`In each scenarios` line too, since the failure may happen in only one scenario.

**2. See which terms dominate.** Every episode logs its total per term:

```bash
grep "Timeout!" trained_models/train_13_2000ed_sarl/output.log | tail -5     # or "Collision!", "Collision Wall!", "Success!"
```

Two real examples from `train_11_4000ed_sarl`:

```
Success!  Total Reward: 28.718, R_dan: 3.7,   R_goal: 10.0, R_km: 2.6, R_wall_min_dist: -1.314, R_way_point_dist: 2.01,  R_wp: 11.7, timeout: 0
Timeout!  Total Reward: -3.747, R_dan: 12.85, R_goal: 0,    R_km: 7.9, R_wall_min_dist: 0.42,   R_way_point_dist: -0.34, R_wp: 0.42, timeout: -25
```

The second robot passed almost no way points (`R_wp` 0.42) but collected 20.75 points for moving safely.

**3. Watch it.** Generate a GIF of a failed case; `test.py` lists them at the end.

**4. Change one thing**, using this table as a starting point. These are suggestions derived from the formula, not
tested results:

| Result | Try |
|---|---|
| Timeouts, wanders or goes in circles | Lower the positive value of `R_danger` or `R_km`; raise `value_per_wp`; make the -0.04 of `R_way_point_dist` larger |
| Timeouts, stays still | It is afraid: soften the collision penalties, or make the -0.5 of `R_km` larger |
| Hits humans | Raise `R_min` and `R_safe` so it reacts earlier; make the -0.03 of `R_danger` larger; then `collision_penalty` |
| Hits walls or cuts the curves too close | Start `R_wall_min_dist` farther than 1.5 m or make it steeper; then `collision_wall_penalty` |
| Arrives, but slowly | Raise the 0.2 m threshold of `R_km`; raise `R_way_point_dist` |
| Keeps too far from everyone, long paths | Lower `R_min`; make the wall term softer |

Keep the per-step terms small compared with the final ones: an episode has 70 to 260 steps, so +0.05 per step becomes
3.5 to 13 points.

**5. Train again from zero in a new folder.** Imitation learning uses the reward too, so the old `il_model.pth` does not
match the new one. Then compare the `VAL` lines at the same episode. **Compare success, collisions and time, not
`total reward`**: its scale changes with the reward.

> **Careful with old models.** Values in `env.config` are saved with each model, but the ones written in `crowd_sim.py`
> are shared by all. Since the reward also chooses the actions, changing them alters how *already trained* models
> behave. Commit before changing them and note which version trained each model.

### Adding a new term

1. In `step()`, compute it (for example `R_new`) for both real and simulated steps: do not put it inside `if update:`.
2. Add it to the `reward = ...` sum and to `reward_values`, just below.
3. To see it in the log, add it to `rewards_dict` and to the `logging.info` lines in `crowd_nav/utils/explorer.py`.

## Project structure

```
DQN-FIVE-MODELS/
├── README.md, old_readme.md
├── setup.py
├── videos/                     GIFs of earlier environments
├── crowd_nav/                  Networks, training and testing
│   ├── train.py                Trains a network
│   ├── test.py                 Tests a model or generates a GIF
│   ├── run_tests.py            Generates several GIFs at once
│   ├── configs/                Configuration for new trainings
│   │   ├── env.config          Rewards, humans, robot, time limit
│   │   ├── policy.config       Networks, actions and state options
│   │   ├── train.config        Training of cadrl, lstm_rl, sarl and gru
│   │   └── train_st2.config    Training of st2
│   ├── policy/                 The networks
│   │   ├── cadrl.py            CADRL and what all share: actions, state rotation, prediction
│   │   ├── multi_human_rl.py   Action selection with several humans
│   │   ├── lstm_rl.py, sarl.py, gru_rl.py, st2.py
│   │   └── policy_factory.py   Names accepted by --policy
│   ├── utils/
│   │   ├── explorer.py         Runs episodes, writes the log, fills the memory
│   │   ├── trainer.py          Optimizer and loss
│   │   ├── memory.py           Replay memory
│   │   └── plot.py             Plots from output.log
│   ├── trained_models/         ★ Trained models (put yours here)
│   └── data/, curvepath/       Models from earlier versions
└── crowd_sim/envs/             Simulator
    ├── crowd_sim.py            ★ Track, scenarios, REWARD (step) and GIF drawing (render)
    ├── policy/orca.py          ORCA: moves the humans and gives the IL demonstrations
    └── utils/                  A*, robot, human, states, distances
```

Each model folder contains:

| File | Content |
|---|---|
| `rl_model.pth` | **Final weights**, used by `test.py` |
| `il_model.pth` | Weights after imitation learning |
| `env.config`, `policy.config`, `train.config` | Exact configuration it was trained with |
| `output.log` | Whole training history: every episode and validation |
| `gifs/` | GIFs, if you generated any |

**About `crowd_nav/data/` and `crowd_nav/curvepath/`:** these SARL models come from earlier versions. Most were trained
before the distance to the wall was a network input; `test.py` detects it and loads them anyway. Loading is not the same
as driving well: many were trained on other tracks or with a robot of 0.1 to 0.8 m/s, too slow to finish the current
track in time. To make a GIF with one of them, copy its folder to a name that follows the pattern of
[Generating GIFs](#generating-gifs). To continue training one with `--resume`, add `legacy_input = true` to a `[state]`
section in its `policy.config`. Files with `(사본)` ("copy"), `(old)`, `(here)`, `(lstm)` or
`.old` in the name are old copies that the program does not use.

### Adding another network

Create it in `crowd_nav/policy/` inheriting from `MultiHumanRL` (`gru_rl.py` is a short example), register its name in
`policy_factory.py` and add its section to `configs/policy.config`.

## Troubleshooting

| Problem | Solution |
|---|---|
| `No module named 'crowd_nav'` | Run `pip install --no-deps -e .` in the root folder, or `export PYTHONPATH=/path/to/DQN-FIVE-MODELS` |
| `No module named 'rvo2'` | Install Python-RVO2 (see [Installation](#installation)) |
| `size mismatch` or `Missing key(s) in state_dict` | Wrong `--policy` for that model. With `--resume` and a model of `data/`, `legacy_input` is missing (see [Project structure](#project-structure)) |
| `IndexError: list index out of range` with `--visualize` | The folder name does not follow the pattern (see [Generating GIFs](#generating-gifs)) |
| `ZeroDivisionError` in `explorer.py` | `sample_episodes`, `val_size` or `test_size` is lower than 3 |
| Changes in `configs/` do nothing | Tests read the copies in the model folder; train in a new one |
| `FileNotFoundError: ... rl_model.pth` | The training has not reached the first checkpoint (1000 episodes) |
