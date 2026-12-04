# Week 5: Fly brain runs + brain with messages + random-wiring control

## Goal

Finish the brain experiments on 2 drones / 3 goals: brain without messages (3 seeds), brain with messages (3 seeds), a random-wiring control brain (3 seeds), and test every run on the spiking brain + the lost-message test.

## Done

- `envs/brain_env.py`: `messages=True` (encoder outputs 16 brain inputs + 4 message values; the message skips the brain and goes to the GoalEnv channel), `wiring="real"/"shuffled"` (picks the brain folder and its own decoder)
- `train/mappo.py`: `--messages` now works with `--brain`; new `--wiring`; both saved in checkpoint config
- `train/evaluate.py`: reads `wiring` from the checkpoint config, so shuffled checkpoints load the shuffled brain + decoder
- `scripts/shuffle_wiring.py` (new): builds the random-wiring brain (`data/subcircuits/io_n2000_shuffled`)
- `scripts/calibrate_decoder.py`: `--wiring shuffled` fits decoders for the random brain (`configs/decoder_rate_shuffled.json`, `decoder_spike_shuffled.json`)
- Trained on the SCS VM (rate brain, MAPPO, steps 2048, 1000 iters, lr 1e-4 decaying): brain no messages seeds 1-2 (seed 0 = week 4 pilot), brain + messages seeds 0-2, random wiring seeds 0-2
- Evaluated every run on rate and spike, lost-message test for brain + messages

## Random-wiring brain

| Part           | Real brain (`io_n2000`)              | Random wiring (`io_n2000_shuffled`)      |
| -------------- | ------------------------------------ | ---------------------------------------- |
| Neurons        | 2,000 (same list, same order)        | same                                     |
| Connections    | 202,337                              | same number, same weights                |
| Who sends      | FlyWire                              | same (each neuron keeps its outputs)     |
| Who receives   | FlyWire                              | shuffled at random (`rng(0)`), 114 self-connections by chance |
| Inputs/outputs | 16 inputs, 32 descending outputs     | same neurons                             |
| Decoder        | PCA, spike decoder matched to rate   | own PCA decoder, fitted the same way     |

Decoder checks (same tests as week 3):

| Check                                   | Real              | Random wiring     |
| --------------------------------------- | ----------------- | ----------------- |
| PC2 vs left-right output (turn axis)    | 0.81              | 0.31              |
| Spike vs rate match corr (fwd/side/turn)| 0.84 / 0.79 / 0.83 | 0.12 / 0.27 / 0.38 |
| Alive outputs, rate / spike (of 32)     | 22 / 25           | 22 / 19           |
| Mean output rate, rate / spike          | 33.6 / 16.3 Hz    | 64.4 / 5.0 Hz     |

On spike, the random brains outputs are almost silent (5 Hz vs 16 Hz), while on rate they run very high (64 Hz).

So the random brains spike and rate versions behave very differently, and its outputs don't split cleanly into left/right.

## Results

All evaluations: `train/evaluate.py`, 100 episodes, 20 s, 2 drones / 3 goals. Best checkpoint per run picked on seed 1000 (ckpts 700 / 800 / 900 / 1000), then re-tested on seed 2000; "Avg" = both seeds. Policies are trained on the rate brain and tested on both rate and spike (same checkpoint).

### Brain, no messages

| Run                              | Ckpt | Rate (1000 / 2000) | Rate avg | Spike (1000 / 2000) | Spike avg | Crash rate / spike |
| -------------------------------- | ---- | ------------------ | -------- | ------------------- | --------- | ------------------ |
| s0 (`2d3g_brain_rate_pilot`)     | 900  | 71% / 71%          | 71%      | 69% / 74%           | 71.5%     | 17% / 20%          |
| s1 (`2d3g_brain_rate_s1`)        | 800  | 63% / 63%          | 63%      | 59% / 65%           | 62%       | 19.5% / 23.5%      |
| s2 (`2d3g_brain_rate_s2`)        | 1000 | 79% / 82%          | 80.5%    | 73% / 69%           | 71%       | 13% / 15%          |
| **Mean**                         |      |                    | **71.5%**|                     | **68.2%** | 16.5% / 19.5%      |

Seed 2 was bad at ckpts 700-800 (28-38%, mostly wall crashes) and only got good by 900-1000.

### Brain + messages

| Run                        | Ckpt | Rate (1000 / 2000) | Rate avg | Spike (1000 / 2000) | Spike avg |
| -------------------------- | ---- | ------------------ | -------- | ------------------- | --------- |
| s0 (`2d3g_brain_msg_s0`)   | 700  | 66% / 68%          | 67%      | 73% / 77%           | 75%       |
| s1 (`2d3g_brain_msg_s1`)   | 700  | 68% / 65%          | 66.5%    | 69% / 74%           | 71.5%     |
| s2 (`2d3g_brain_msg_s2`)   | 900  | 59% / 48%          | 53.5%    | 61% / 60%           | 60.5%     |
| **Mean**                   |      |                    | **62.3%**|                     | **69.0%** |

s0: ckpts 700 and 1000 tied on seed 1000 (66%); 700 kept (fewer crashes).

### Lost-message test (brain + messages, no retraining)

Success, avg of seeds 1000 + 2000. Spike was only tested at p = 0 and p = 1.

| Run              | p = 0 | 0.25  | 0.5   | 0.75  | 1     |
| ---------------- | ----- | ----- | ----- | ----- | ----- |
| s0 rate          | 67%   | 70.5% | 72%   | 70.5% | 75.5% |
| s1 rate          | 66.5% | 68%   | 65%   | 65.5% | 62%   |
| s2 rate          | 53.5% | 52.5% | 52.5% | 55.5% | 54.5% |
| **Mean rate**    | 62.3% | 63.7% | 63.2% | 63.8% | 64.0% |
| s0 spike         | 75%   | -     | -     | -     | 69.5% |
| s1 spike         | 71.5% | -     | -     | -     | 68.5% |
| s2 spike         | 60.5% | -     | -     | -     | 62%   |
| **Mean spike**   | 69.0% | -     | -     | -     | 66.7% |

The mean stays flat: losing messages doesn't hurt the brain drones (s0 even gets better, s1 a bit worse). Compare B1 (week 4): 77.3% -> 72.3%.

### Random-wiring control

| Run                              | Ckpt | Rate (1000 / 2000) | Rate avg | Spike (1000 / 2000) | Spike avg |
| -------------------------------- | ---- | ------------------ | -------- | ------------------- | --------- |
| s0 (`2d3g_brain_shuf_s0`)        | 800  | 65% / 65%          | 65%      | 1% / 0%             | 0.5%      |
| s1 (`2d3g_brain_shuf_s1`)        | 1000 | 78% / 76%          | 77%      | 10% / 8%            | 9%        |
| s2 (`2d3g_brain_shuf_s2`)        | 1000 | 35% / 28%          | 31.5%    | 0% / 0%             | 0%        |
| **Mean**                         |      |                    | **57.8%**|                     | **3.2%**  |

- Rate: crash rate ~14% (real 16.5%), so random wiring fails by reaching fewer goals, not by crashing more. Seed 2 never learned well (23-35% at every ckpt).
- Spike: only 0.5-1.5 goals per episode (real ~2.5). Most episodes just time out; seeds 0 and 2 also hit walls in 14-21% of episodes.
- At ckpt 700 on rate (seed 1000) the two brains are about even (54% random vs 52% real); the gap shows up in the best checkpoints and on spike.

### Summary: 2 drones / 3 goals (mean of 3 seeds, avg of both eval seeds)

| Controller                  | No messages | Messages | All messages lost |
| --------------------------- | ----------- | -------- | ----------------- |
| B2 rule-based               | 21%         | -        | -                 |
| B1 MLP, MAPPO               | 68.7%       | 77.3%    | 72.3%             |
| B1 MLP, IPPO                | 76.3%       | 84.7%    | -                 |
| Brain (rate)                | 71.5%       | 62.3%    | 64.0%             |
| Brain (spike)               | 68.2%       | 69.0%    | 66.7%             |
| Random-wiring brain (rate)  | 57.8%       | -        | -                 |
| Random-wiring brain (spike) | 3.2%        | -        | -                 |

### Timing

- SCS VM, 5-6 runs at once (`OMP_NUM_THREADS=2`): brain rate 2d3g ~230 s/iter, 1000 iters ~63 h per run
- Spike evals are slower than rate evals (full spiking simulation), so they were run in parallel (`xargs -P`)

## Decisions

- Train on the rate brain, test on spike: rate is ~2x faster; the real brain only loses ~3 points on spike.
- Message skips the brain (encoder -> GoalEnv channel): the brains 16 inputs are light sensors, so there is no natural place to put a message inside it.
- Random wiring: shuffle only who receives each connection, keep senders and weights. This keeps neuron count, connection count and weight sizes the same, so only the structure changes.
- Random brain gets its own decoders (fitted the same way): otherwise it would lose just because the real brains decoder doesn't fit it.
- Brain + messages and random wiring use the same settings as the no-message brain runs (MAPPO, 1000 iters, steps 2048).
- s0 no-message brain = the week 4 pilot at ckpt 900 (chosen in week 4; ckpt 700 was 1 point higher on seed 1000, 72% vs 71%).
- No 95% confidence intervals: with 3 seeds they would be very wide, so per-seed numbers and means are reported instead.

## Notes / limitations

- 3 seeds per setting; seeds vary a lot (ex; brain no messages 63-80.5%), so differences of a few points are trends, not proof.
- Brain vs B1 (no messages): 71.5% vs 68.7% on rate, 68.2% on spike. About the same.
- Brain + messages is lower than brain alone on rate (62.3% vs 71.5%) and the lost-message test is flat, so the brain drones don't seem to use messages. 1,000 updates may be too few to learn the 4 extra outputs on top of the brain.
- On spike, brain + messages (69.0%) is a bit higher than on rate (62.3%). Not explained; could be noise from 3 seeds.
- Random wiring: worse on rate (57.8% vs 71.5%) and falls apart on spike (3.2% vs 68.2%). The rate result alone is a trend (random s1, 77%, beat two of the three real-brain seeds); the spike result is clear. Likely reason: the random brains rate and spike versions behave differently (match corr 0.12-0.38), so a policy trained on rate doesn't transfer.
- Brain crashes are almost all drone-drone, like B1.
- What the 4 message values mean was not analysed.
- No obstacles: planned in the proposal, dropped to spend the time on 3 seeds per setting.