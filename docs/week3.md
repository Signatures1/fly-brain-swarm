# Week 3: Fly brain pipeline + first brain results

## Goal

Built the full brain pipeline (encoder -> fixed fly brain -> fixed decoder) & verified that it can learn the 1 drone / 1 goal task.
I also applied TA's feedback (on proposal) to the environment first (about 10 Hz decisions, 3 actions, global-state critic), then retrained B1 so the baselines match.

## Done

- `scripts/select_neurons.py` -> `configs/neurons.json`: 16 input neurons (top 8 visual projection types x 2 sides) and 32 output DNs (top 16 per side), scored by direct + two-step reach to the DNs (FlyWire 783 data)
- `scripts/build_subcircuit.py`: `io_n2000` subcircuit, 2000 neurons, 202,337 connections, all 16 inputs and 32 outputs inside
- `scripts/spike_test.py`: checks the subcircuit responds to its inputs (left/right)
- `scripts/validate_lif.py`: NumPy LIF vs Brian2 on the same input; picked dt 0.2 ms
- `scripts/rate_brain.py`: FlyBrainRate, a rate version of the same model (no spikes) for faster training
- `envs/goal_env.py` (TA feedback): action held for 5 control steps (~9.6 decisions/s), 3 actions [forward, sideways, turn] (PID holds altitude), obs 20 (own x, y, heading added), `global_state()` for the critic, crash type in info
- `train/mappo.py`, `train/evaluate.py`: critic on the global state, steps 1024 decisions, `--brain spike|rate`, `--seed`
- `envs/brain_env.py`: BrainEnv, the actor outputs 16 input rates (0-200 Hz) -> brain runs ~104 ms -> 32 DN rates -> fixed decoder -> 3 actions -> GoalEnv
- `scripts/calibrate_decoder.py`: fixed linear decoder from DN rates under random inputs; `--match` fits the spike decoder to copy the rate decoder
- `scripts/control_test.py`: checks which actions the brain + decoder can produce (no training)
- Retrained B1 and B2 on the new environment

## Brain pipeline

| Part              | Design                                                                                                                          |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Inputs            | 16 neurons: OCG01a/b/c/d/e/f, OCG02a, MTe19, left + right (mostly ocellar)                                                      |
| Outputs           | 32 descending neurons (16 left, 16 right)                                                                                       |
| Subcircuit        | 2000 neurons, 202,337 connections, greedy from the inputs, outputs kept from the start                                          |
| Encoder (trained) | actor network: obs (20) -> 16 values in -1..1 -> 0..200 Hz input rates                                                          |
| Brain (fixed)     | spiking LIF (Shiu et al.), dt 0.2 ms, or rate model, dt 1 ms; ~104 ms per decision                                              |
| Decoder (fixed)   | rate: z-score + top 3 PCs (forward = PC1, sideways = PC3, turn = PC2); spike: least squares copy of the rate decoder; then tanh |
| Training          | MAPPO on the rate brain, evaluation on both                                                                                     |

## Results

All evaluations: `train/evaluate.py`, 100 episodes, 20 s, unseen layouts (seed 1000; seed 2000 as a check). School PC.

### Brain check (no RL)

Spike test (1 s, 150 Hz):

| Inputs on  | Left DNs active | Right DNs active | Note                          |
| ---------- | --------------- | ---------------- | ----------------------------- |
| none       | 0/16            | 0/16             | 0 Hz                          |
| all        | 8/16 (23.5 Hz)  | 10/16 (15.9 Hz)  |                               |
| left only  | 7/16            | 10/16            | mostly crossed sides          |
| right only | 11/16           | 4/16             | -> left/right signal to steer |

Validation (5 s, all inputs at 150 Hz, io_n2000):

| Run          | Mean Hz | Active neurons | DN mean Hz | r vs Brian2 | DN r        | s per brain-second |
| ------------ | ------- | -------------- | ---------- | ----------- | ----------- | -------------- |
| Brian2       | 1.75    | 72             | 16.8       | 1           | 1           | 7.1-11.4       |
| NumPy dt 0.1 | 1.85    | 82             | 18.9       | 0.997       | 0.998       | 1.26           |
| NumPy dt 0.2 | 1.82    | 76             | 18.4       | 0.995-0.997 | 0.994-0.998 | 0.42-0.83      |
| Rate dt 1    | 2.68    | 45             | 39.3       | 0.88-0.95   | 0.976-0.98  | 0.23-0.24      |

Decoder calibration (2000 random input samples):

| Model | Live DNs | PC variance (1, 2, 3) | PC1 vs overall DN activity | PC2 vs left - right |
| ----- | -------- | --------------------- | -------------------------- | ------------------- |
| Rate  | 22/32    | 0.22, 0.17, 0.13      | 0.93                       | 0.81                |
| Spike | 25/32    | 0.21, 0.17, 0.14      | 0.63                       | 0.68                |

Matched spike decoder vs rate decoder (same inputs): corr 0.84 forward, 0.79 sideways, 0.83 turn.

Controllability (`control_test.py`: best inputs found per target action, re-tested on 64 fresh brains; error = distance to target):

| Target        | Rate error | Spike error (matched decoder) |
| ------------- | ---------- | ----------------------------- |
| forward       | 0.07       | 0.06                          |
| turn left     | 0.06       | 0.21                          |
| turn right    | 0.02       | 0.52                          |
| forward+left  | 0.01       | 0.54                          |
| forward+right | 0.01       | 0.33                          |
| stop          | 0.09       | 0.42                          |

Rate reaches every target; Spike only reaches forward well (0.06) and turn left roughly (0.21); turn right, the combos and stop are off (0.33-0.54), with sideways noise ~0.4-0.5 (std) from spikes.

### 1 drone, 1 goal

| Controller                                                      | Success (seed 1000 / 2000) | Crashes | Avg time |
| --------------------------------------------------------------- | -------------------------- | ------- | -------- |
| B2: PID + rule                                                  | 35%                        | 0%      | -        |
| B1: MAPPO + MLP (`1d1g_w3_s0`, ckpt 500)                      | 91%                        | 0%      | 8.4 s    |
| Brain, 300 iters (`1d1g_brain_rate_s0`, ckpt 300), rate       | 25%                        | 0%      | 17.1 s   |
| Brain, 1000 iters (`1d1g_brain_rate_s0_long`, ckpt 900), rate | 82% / 83%                  | 1% / 0% | 9.1 s    |
| same, ckpt 1000, rate                                           | 77%                        | 0%      | 9.9 s    |
| same, ckpt 900, spike (matched decoder)                         | 82% / 74%                  | 0% / 0% | 11.6 s   |

Brain training curve (`1d1g_brain_rate_s0_long`, training stats, avg per 100 iters):

| Iters   | 1-100 | 101-200 | 201-300 | 301-400 | 401-500 | 501-600 | 601-700 | 701-800 | 801-900 | 901-1000 |
| ------- | ----- | ------- | ------- | ------- | ------- | ------- | ------- | ------- | ------- | -------- |
| Success | 6%    | 11%     | 21%     | 30%     | 43%     | 57%     | 63%     | 69%     | 72%     | 77%      |

Rate -> spike transfer (rate-trained ckpt 900, evaluated on spike):

| Spike decoder                                    | Success | Crashes |
| ------------------------------------------------ | ------- | ------- |
| own PCA fit                                      | 0%      | 100%    |
| own PCA fit, sideways sign flipped (30 episodes) | 53%     | 20%     |
| least squares copy of rate decoder               | 82%     | 0%      |

Trained directly on spike (`1d1g_brain_spike_s0`, ckpt 300, own PCA decoder): 13% success, 37% crashes.

### 2 drones, 3 goals

| Controller                                   | Success (seed 1000 / 2000) | Goals (of 3) | Crashes | Avg time |
| -------------------------------------------- | -------------------------- | ------------ | ------- | -------- |
| B2: PID + rule                               | 21%                        | -            | -       | -        |
| B1: steps 1024 (`2d3g_w3_s0`, ckpt 600)    | 75%                        | 2.70         | 12%     | -        |
| B1: steps 2048 (`2d3g_w3_s2048`, ckpt 700) | 87%                        | 2.82         | 8%      | 8.6 s    |
| B1: steps 2048 (`2d3g_w3_s2048`, ckpt 800) | 91% / 86%                  | 2.85 / 2.79  | 7% / 9% | 8.1 s    |

Training stats, same number of samples: steps 2048 at iters 301-400 averaged 77% vs steps 1024 at iters 701-800 69% (crashes 13% vs 16%).

### Timing (Ottawa PC, 2 runs at once, `OMP_NUM_THREADS=2`)

- B1 1d1g, steps 1024: 500 iters in 48 min
- B1 2d3g: steps 1024, 800 iters in 2.1 h; steps 2048, 800 iters in 4.3 h (~20 s/iter)
- Brain, rate model: ~35 s/iter (1024 decisions), 1000 iters in 9.3 h
- Brain, spike model: ~85 s/iter, 300 iters in ~7 h (~2.4x slower than rate)

## Decisions

- Neuron selection by reach to the DNs: the inputs need a short path to the outputs, or stimulating them does nothing within ~104 ms.
- 2000-neuron subcircuit (from week 1 speed test) built from the chosen inputs, with the outputs kept from the start.
- dt 0.2 ms for the spiking brain: matches Brian2 (r 0.995) at ~2x the speed of dt 0.1.
- Train on the rate brain, evaluate on spike: rate is ~2.4x faster per iter, and the spike-trained policy only reached 13% (37% crashes) in 300 iters.
- Decoder fixed after calibration (TA feedback): forward = overall DN activity (PC1), turn = left - right DNs (PC2), sideways = PC3. Fit once from random inputs, not trained with RL.
- Spike decoder copies the rate decoder (least squares on the same random inputs): PCs have no fixed sign, and the separate spike fit had sideways flipped, so a rate-trained policy crashed 100% on spike.
- B1 2d3g uses steps 2048 from now on: 91% (matches week 2) vs 75% with steps 1024, better even at the same number of samples.
- Brain checkpoint 900 (not the final 1000): best on seed 1000, confirmed on seed 2000 (83%).
- Run 2 jobs at once with `OMP_NUM_THREADS=2`: ~10% slower each, about 2x the throughput on the 8-thread Ottawa PC.

## Notes / limitations

- One seed per setting so far: 3 seeds + 95% CIs are planned for week 5.
- Checkpoints chosen on seed 1000 layouts, so slightly optimistic; seed 2000 numbers are reported as a check.
- Spike is about the same as rate or a bit lower (82% vs 82% on seed 1000, 74% vs 83% on seed 2000).
- The earlier 300-iter result (25% on rate, 25% on spike) transferred only by chance: that policy had barely learned, so the flipped sideways action didn't matter yet.
- The rate model fires ~1.5-2x faster than the spiking model (2.68 vs 1.82 Hz overall, 39.3 vs 18.4 Hz DNs) (no reset after a spike) and silences weak DNs (no noise); the decoders are fit per model for this reason.
- Only ~76 of the 2000 neurons fire with all inputs on; the inputs have strong direct wiring to the DNs (up to 425 synapses), so the path is short.
- The inputs are mostly ocellar neurons (light level / horizon for flight stabilization), not goal or obstacle detectors; the encoder learns what to feed them.
- The brain run was still slowly improving at 1000 iters.
- Spike noise makes sideways and "stop" hard to hold exactly (control test).
- No batched envs or per-brain reset yet: each brain run is one drone, one env.

## Next (week 4)

- Message channel for B1: 4 values from the actor, receivers get the average of arrived messages + the count, random drop probability p
- Crash-type logging in eval (drone / wall / floor)
- B1 communication vs no communication (2d3g, steps 2048)
- Message-drop eval at p = 0, 0.25, 0.5, 0.75, 1 (no retraining)
- IPPO critic ablation
- Brain runs in parallel
