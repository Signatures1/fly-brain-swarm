# Week 2: Environment and baselines

## Goal

Build the goal-collection environment and both baselines from the proposal:
B2 (PID + scripted rule, the lower bound) and B1 (MAPPO + MLP, the main comparison).
Measure both the same way on the same layouts, before the fly brain is added in week 3.

## Done

- `envs/goal_env.py`: GoalEnv, N drones collect G goals as a team in a walled 4 x 4 m arena
- `baselines/pid_rule.py`: B2 rule baseline (each drone uses only its own observation)
- `train/networks.py`: shared actor (18 -> 64 -> 64 -> 4, Gaussian) + centralized critic (N x 18 -> 64 -> 64 -> 1)
- `train/mappo.py`: MAPPO (collect -> GAE -> PPO update), lr decay, KL early stopping, TensorBoard logging, checkpoints, `--self_test`
- `train/evaluate.py`: shared evaluation for every controller on fixed unseen layouts (seed 1000)
- Set up a second PC (Ottawa) with the same environment

## Environment

| Part                        | Design                                                                               |
| --------------------------- | ------------------------------------------------------------------------------------ |
| Arena                       | 4 x 4 m (-2..2 m), flight height 1 m, random drone/goal positions every episode      |
| Control                     | 48 Hz control, 240 Hz physics, 20 s episodes                                         |
| Action (per drone)          | forward, sideways, up/down speed + turn rate in -1..1, tracked by PID                |
| Observation (per drone, 18) | 7 goal rays + 7 obstacle rays (40 deg, 1.5 m), altitude, forward/side/vertical speed |
| Reward (team)               | +10 per goal, -10 per crash (ends episode), -0.01 per step, small energy cost        |

## Results

All numbers from `train/evaluate.py`: 100 episodes, 20 s, fixed unseen layouts (seed 1000).

### 1 drone, 1 goal

| Controller                                  | Success       | Crashes | Avg time |
| ------------------------------------------- | ------------- | ------- | -------- |
| B2: PID + rule                              | 35%           | 0%      | 15.7 s   |
| B1: MAPPO + MLP (`1d1g_s0_fix`, ckpt 500) | 95% | 1%      | 7.7 s    |

### 2 drones, 3 goals

| Controller                                      | Success       | Goals (of 3) | Crashes | Avg time |
| ----------------------------------------------- | ------------- | ------------ | ------- | -------- |
| B2: PID + rule                                  | 19%           | 1.53         | 16%     | 17.2 s   |
| B1: MAPPO + MLP (`2d3g_s0`, ckpt 450, best)   | 91% | 2.81         | 7%      | 8.9 s    |
| B1: MAPPO + MLP (`2d3g_s0`, ckpt 1500, final) | 72%           | 2.27         | 28%     | 6.8 s    |

### 2d3g checkpoints (B1)

| ckpt    | 300 | 350 | 400 | 450           | 500 | 600 | 1000 | 1500 |
| ------- | --- | --- | --- | ------------- | --- | --- | ---- | ---- |
| Success | 76% | 81% | 87% | 91% | 74% | 68% | 61%  | 72%  |
| Crashes | 17% | 17% | 11% | 7%  | 24% | 30% | 36%  | 28%  |

### B2 tuning
(from `baselines/pid_rule.py`: seed 0 layouts, 100 episodes; the circle-search row is from 3 episodes)

| Version                         | 1 drone/1 goal | 2 drones/3 goals |
| ------------------------------- | -------------- | ---------------- |
| Search in slow circles          | 0%(0/3)        | -                |
| Fly straight + gentle curve     | 22%            | 7%               |
| + nose scanning while searching | 42%            | 20%              |

### Timing

- 1 drone, 1 goal (Toronto PC, i7-10700KF): ~6.3 s/iter (4096 steps), 500 iters in 53 min
- 2 drones, 3 goals (Ottawa PC): ~13 s/iter, 1500 iters in 5 h 24 min
- Both PCs give identical evaluation results for the same checkpoint (1d1g ckpt 500: 95% / 1% / 7.7 s on both; rule 35% vs 36%)

## Decisions

- Separate goal & obstacle rays: one dist alone can't identify a goal from a wall.
- Rays use 2D geometry: the drones fly at fixed height.
- Observations normalized to ~0..1: helps the network learn.
- B2 nose scanning: the 40 deg view missed most goals, sweeping the nose left/right ~2x success.
- Shared evaluation on unseen layouts (seed 1000): every controller is measured with same code on same layouts, -> fair comparison.
- MAPPO instability fix:

  - The first runs (lr 3e-4, steps 2048, entropy bonus 0.01) peaked at 86% (1d1g), then fell to 44%.
  - Learning-rate decay alone didn't fix it (39%, 31% crashes).
  - Cause: the entropy bonus made the action noise grow (std 0.6 -> 1.08) instead of shrink.
  - Fix: no entropy bonus, KL early stopping (target 0.02), steps 4096, lr 1e-4, lr decay. 1d1g then reached 95%, stable to the end.
- Windows OpenMP clash (pip PyTorch vs conda packages): set `KMP_DUPLICATE_LIB_OK=TRUE` in the conda environment (in README).

## Notes / limitations

- 2d3g checkpoint choice: ckpt 450 is the best of 8 checkpoints evaluated on seed-1000 layouts. Choosing on test layouts slightly biases the result, so ckpt 1500 is also reported.
- 2d3g late instability: after ~450 iters, crashes rose to 24-36%. This is likely drone-drone collisions, but not confirmed (crash type isn't logged yet). Future 2-drone runs will stop at ~500-600 iters.
- One seed per setting so far: more seeds are needed for confidence intervals (protocol: 3-5).
- Obstacles (cylinders) aren't in the environment yet.
- No messages yet: B1 currently has no communication; (added with brain week 4).

## Next (week 3)

- Pick real input neurons (ray sensors) and output neurons (decoder), rebuild the ~2000-neuron subcircuit
- Validate `lif_numpy.py` against Brian2 (similar firing rates on same input)
- Fly-brain actor: encoder -> FlyBrainLIF -> decoder, trained with the same MAPPO code
- Train curriculum stages 1-2 (hover, one goal) with short episodes; long runs overnight
- Log the crash type (wall / floor / drone) in the environment