# Week 4: Message channel + communication study (B1)

## Goal

Add a learned message channel between drones & run full communication study on MAPPO + MLP baseline (B1), as planned: with vs without messages, a lost-message test, and a critic ablation (IPPO).

## Done

- `envs/goal_env.py`: `messages=True` adds message channel (off by default -> old runs/checkpoints unchanged); `drop_p` = chance each message is lost (uses `msg_rng`, separate from layout rng)
- `train/mappo.py`: `--messages` (B1 only for now), `--ippo` (critic sees each drones own obs instead of global state); both saved in checkpoint config
- `train/evaluate.py`: `--drop_p` (lost-message test, no retraining), loads message checkpoints, counts crash types (drone / wall / floor)
- Moved training to an SCS OpenStack VM (16 vCPU, 32 GB RAM, Ubuntu): 5-6 runs at once
- Trained B1 2d3g with messages (3 seeds) and without (2 new seeds + week 3 run), plus IPPO with/without messages (3 seeds each)
- Brain 2d3g pilot (no messages, 1000 iters) finished + evaluated on rate & spike

## Message channel

| Part      | Design                                                                                            |
| --------- | ------------------------------------------------------------------------------------------------- |
| Sender    | actor outputs 7 values: 3 actions + 4 message values (-1,..,1); meaning is learned, not hand-made |
| Delivery  | each message reaches each other drone with probability 1 - p (`drop_p`)                         |
| Receiver  | average of the messages arrived (4) + count of arrived / (N - 1) (1)                              |
| Timing    | sent at decision t, seen at decision t+1                                                          |
| Obs / act | obs 20 -> 25, actions 3 -> 7; energy penalty only on the 3 flying actions                         |
| Critic    | MAPPO: global state (unchanged, 22); IPPO: own obs (25)                                           |

Checks:

- Messages off: same rewards as before week 4 (-2.91, -2.83, -2.87), so old runs aren’t affected.
- Messages on: after reset() the message slots are all 0. After one step where both drones send [0.5, 0.5, 0.5, 0.5], each drone sees that message plus a count of 1.
- All messages lost (p = 1): each drone sees all 0s and a count of 0.

## Results

All evaluations: `train/evaluate.py`, 100 episodes, 20 s, 2 drones / 3 goals. Best checkpoint per run picked on seed 1000 (ckpts 600 / 700 / 750 / 800), then re-tested on seed 2000; "Avg" = both seeds. Training: steps 2048, 800 iters, lr 1e-4 decaying.

### MAPPO: messages vs no messages

| Run                                | Ckpt | Seed 1000 (crash) | Seed 2000 (crash) | Avg   |
| ---------------------------------- | ---- | ----------------- | ----------------- | ----- |
| messages s0 (`2d3g_msg_s0`)      | 750  | 84% (8%)          | 74% (13%)         | 79%   |
| messages s1 (`2d3g_msg_s1`)      | 600  | 80% (7%)          | 76% (11%)         | 78%   |
| messages s2 (`2d3g_msg_s2`)      | 800  | 75% (18%)         | 75% (16%)         | 75%   |
| no messages s0 (`2d3g_w3_s2048`) | 800  | 91% (7%)          | 86% (9%)          | 88.5% |
| no messages s1 (`2d3g_nomsg_s1`) | 750  | 69% (11%)         | 58% (8%)          | 63.5% |
| no messages s2 (`2d3g_nomsg_s2`) | 800  | 57% (12%)         | 51% (6%)          | 54%   |

Mean of 3 seeds: messages 77.3%, no messages 68.7%.

Crash types: almost all drone-drone in every run (e.g. B1 week 3 run: 7 drone, 0 wall, 0 floor out of 100), with a few wall crashes (0-5).

### Lost-message test (MAPPO + messages, no retraining)

Success, avg of seeds 1000 + 2000 (200 episodes per value):

| Run            | p = 0 | 0.25  | 0.5   | 0.75  | 1     |
| -------------- | ----- | ----- | ----- | ----- | ----- |
| s0             | 79%   | 74.5% | 76.5% | 75.5% | 72%   |
| s1             | 78%   | 77%   | 75.5% | 75%   | 76.5% |
| s2             | 75%   | 74%   | 73%   | 69.5% | 68.5% |
| **Mean** | 77.3% | 75.2% | 75.0% | 73.3% | 72.3% |

Crash rates stayed about the same (7-19%) at every p.

### Critic ablation: IPPO vs MAPPO

IPPO = same shared actor, team reward and settings, but each drones critic only sees its own obs (no global state).

| Run              | Ckpt | Seed 1000 (crash) | Seed 2000 (crash) | Avg   |
| ---------------- | ---- | ----------------- | ----------------- | ----- |
| IPPO messages s0 | 700  | 87% (10%)         | 76% (17%)         | 81.5% |
| IPPO messages s1 | 750  | 87% (9%)          | 86% (10%)         | 86.5% |
| IPPO messages s2 | 700  | 84% (9%)          | 88% (7%)          | 86%   |
| IPPO no msg s0   | 750  | 89% (8%)          | 91% (6%)          | 90%   |
| IPPO no msg s1   | 600  | 62% (17%)         | 59% (16%)         | 60.5% |
| IPPO no msg s2   | 600  | 80% (9%)          | 77% (18%)         | 78.5% |

Summary (mean of 3 seeds, avg of both eval seeds):

| Critic               | No messages | Messages | Gain from messages |
| -------------------- | ----------- | -------- | ------------------ |
| MAPPO (global state) | 68.7%       | 77.3%    | +8.6               |
| IPPO (own obs)       | 76.3%       | 84.7%    | +8.4               |

### Brain, 2 drones / 3 goals (pilot, no messages)

`2d3g_brain_rate_pilot`: rate brain, MAPPO, steps 2048, 1000 iters, seed 0 (~45 h).

| Checkpoint | Model | Success (seed 1000 / 2000) | Crashes   | Goals (of 3) |
| ---------- | ----- | -------------------------- | --------- | ------------ |
| 700        | rate  | 72%                        | 18%       | 2.54         |
| 900        | rate  | 71% / 71%                  | 16% / 18% | 2.58 / 2.51  |
| 1000       | rate  | 63%                        | 24%       | 2.44         |
| 900        | spike | 69% / 74%                  | 25% / 15% | 2.51 / 2.59  |

Training curve (training stats, avg per 100 iters): 3%, 28%, 41%, 54%, 63%, 64%, 71%, 71%, 74%, 74%.

2d3g so far: B1 91% (week 3 run), brain 71%, B2 21%.

### Timing

- 1080ti Ottawa PC: B1 2d3g ~18 s/iter (800 iters ~4 h); brain rate 2d3g ~163 s/iter (1000 iters ~45 h)
- SCS VM, 5-6 runs at once (`OMP_NUM_THREADS=2`): B1 2d3g ~24 s/iter (800 iters ~5.4 h); brain rate 2d3g ~230 s/iter (~63 h per 1000 iters)
- One eval (100 episodes, B1): ~2-3 min

## Decisions

- Message = 4 learned values, receiver gets average + count: works for any number of drones & any number of arrived messages, and the count tells the drone when messages were lost.
- Messages arrive one decision later (~104 ms): a drone can't react to a message in the same step it was sent.
- Energy penalty only on the 3 flying actions: talking shouldn't cost reward.
- Lost-message test without retraining (trained at p = 0): shows how much trained drones rely on messages.
- Pick checkpoint on seed 1000, report the seed 2000 number also: picking on the test seed is slightly optimistic.
- No-messages seed 0 = the week 3 run (`2d3g_w3_s2048`, same settings); all other runs were trained new on the VM.
- IPPO keeps shared actor & team reward, only change was what critic sees.
- Brain runs stay on MAPPO: matches the pilot (seed 0).
- Moved long runs to the SCS VM: slower per run (~1.3x) but runs 5-6 jobs at once.
- Brain pilot: ckpt 900 kept over 700 (71% vs 72% on seed 1000, within noise); 900 was also tested on seed 2000 (71%).

## Notes / limitations

- 3 seeds per setting and one no-message run (88.5%) beats every message run, so "messages help on average and make results more consistent (75-79% vs 54-88.5%)", not "always better".
- Even with all messages lost (72.3%), message-trained drones match or beat the no-message mean (68.7%): messages seem to help more during training than during flying.
- Messages don't clearly reduce crashes; almost all crashes are drone-drone with or without messages. They may help the drones split the goals instead.
- IPPO was not worse than MAPPO here (+7-8 points). Papers also find IPPO is often competitive (de Witt et al. 2020; Yu et al. 2022). Possible reasons: only 2 drones, so a drone's own obs already says a lot; per-drone advantages help credit assignment. Not tested further.
- Different machines give slightly different numbers for the same seed (PyBullet build), so seed 0 without messages (school PC) is not an exact match to the VM runs.
- What the 4 message values mean was not analysed yet.
- Brain 2d3g has more crashes than B1 (16-25% vs 7-9%).

## Next (week 5)

- Brain, no messages: seeds 1 and 2 (running now; seed 0 = this weeks pilot)
- Brain + messages: the encoder sends 16 brain inputs + a 4-value message, 3 seeds
- Random-wiring brain: same neurons, connections shuffled; tests whether real fly wiring matters
- Test all brain runs on spiking brain, with lost-message test
- Report averages over seeds with 95% confidence intervals
