# fly-brain-swarm

COMP 4900I project: a fixed fruit-fly brain model (Shiu et al.) controls a small drone swarm. Each drone: learned encoder -> fixed brain -> fixed decoder (calibrated once), trained with MAPPO (CTDE). Drones share learned messages (4 values from the encoder; receivers get the average of arrived messages + how many arrived, with random message drops). The full communication + message-drop study is done first with the MAPPO + MLP baseline, then the brain is swapped in. A random-wiring brain (same neurons and connections, targets shuffled) tests whether the real fly wiring matters.

## Setup

### 1. Environment

    conda create -n flyswarm python=3.12 -y
    conda activate flyswarm
    conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE
    conda deactivate
    conda activate flyswarm
    conda install -c conda-forge pybullet -y
    pip install --upgrade pip

### 2. Drone simulator (gym-pybullet-drones)

    git clone --depth 1 https://github.com/utiasDSL/gym-pybullet-drones.git external/gym-pybullet-drones
    pip install -e external/gym-pybullet-drones --no-deps
    pip install numpy scipy gymnasium transforms3d matplotlib stable-baselines3 tensorboard pillow
    # test: python external/gym-pybullet-drones/gym_pybullet_drones/examples/pid.py

### 3. Fly brain model (Shiu et al., Brian2) + FlyWire annotations

    git clone --depth 1 https://github.com/philshiu/Drosophila_brain_model.git external/Drosophila_brain_model
    git clone --depth 1 https://github.com/flyconnectome/flywire_annotations.git external/flywire_annotations
    pip install brian2 pandas pyarrow joblib
    # build the 2000-neuron subcircuit (data/ is gitignored, rebuild on each PC):
    # python scripts/build_subcircuit.py   -> 2000 neurons, 202337 connections, 16/16 inputs, 32/32 outputs
    # test: run the example notebook in external/Drosophila_brain_model

### 4. RL libraries

    pip install torch

### Quick install (alternative to the pip lines in steps 2–4)

After step 1 and all 3 git clones:

    pip install -e external/gym-pybullet-drones --no-deps
    pip install -r requirements.txt

## Reproduce the main results

All commands run from the repo root inside the `flyswarm` env. Use `python -m` for `train/` (it imports `envs/` and `baselines/` from the repo root). All runs: 2 drones, 3 goals, 20 s episodes, steps 2048. Seeds 0, 1, 2. Replace `<s>` with the seed.

    # B1 MLP (MAPPO), with / without messages; add --ippo for the IPPO critic
    python -m train.mappo --drones 2 --goals 3 --seconds 20 --iters 800 --steps 2048 --seed <s> --run 2d3g_msg_s<s> --messages --save_every 50
    python -m train.mappo --drones 2 --goals 3 --seconds 20 --iters 800 --steps 2048 --seed <s> --run 2d3g_nomsg_s<s> --save_every 50

    # Fly brain (trained on the rate model), with / without messages
    python -m train.mappo --drones 2 --goals 3 --seconds 20 --iters 1000 --steps 2048 --seed <s> --brain rate --run 2d3g_brain_rate_s<s> --save_every 100
    python -m train.mappo --drones 2 --goals 3 --seconds 20 --iters 1000 --steps 2048 --seed <s> --brain rate --messages --run 2d3g_brain_msg_s<s> --save_every 100

    # Random-wiring brain: build it + fit its decoders once, then train
    python scripts/shuffle_wiring.py
    python scripts/calibrate_decoder.py --model rate --wiring shuffled
    python scripts/calibrate_decoder.py --match --wiring shuffled
    python -m train.mappo --drones 2 --goals 3 --seconds 20 --iters 1000 --steps 2048 --seed <s> --brain rate --wiring shuffled --run 2d3g_brain_shuf_s<s> --save_every 100

    # Evaluate a checkpoint (100 episodes). Pick the best checkpoint on --seed 1000, re-test on --seed 2000.
    # --brain spike tests a brain checkpoint on the spiking model; --drop_p 0..1 = lost-message test
    python -m train.evaluate --policy mappo --ckpt results/mappo/<run>/ckpt_<iter>.pt --seed 1000
    python -m train.evaluate --policy mappo --ckpt results/mappo/<run>/ckpt_<iter>.pt --seed 2000 --brain spike --drop_p 1
    python -m train.evaluate --policy rule --drones 2 --goals 3 --seed 1000

Timing: B1 ~4-5 h per run, brain ~45-63 h per run (1000 iters). Results are in the week docs below.

## Demo

    python demo/fly_brain_demo.py

About 1 minute, one PyBullet window, the same unseen layout (test seed 1000) each time:

1. Real fly brain, rate model (what the encoder was trained on): collects all 3 goals.
2. Same trained encoder on the real spiking brain (never trained on): still collects all 3.
3. Random-wiring brain on spikes: collects 2 of 3 goals, then runs out of time.

The circuit, neuron IDs, decoders and the two trained encoders are embedded in the file, so it needs no `data/`, `results/` or checkpoints (and no torch). It still needs gym-pybullet-drones and the packages in `requirements.txt`.

## Report to code

Where each part of the R&D report lives in this repo.

| Report section | What | Code |
|---|---|---|
| 3.2 Environment | Arena, goals, sensors, reward, crashes, critic global state | `envs/goal_env.py` (`_reward_and_done`, `global_state`) |
| 3.3 Fly brain | Pick the 16 inputs and 32 outputs | `scripts/select_neurons.py` -> `configs/neurons.json` |
| 3.3 Fly brain | Build the 2,000-neuron subcircuit | `scripts/build_subcircuit.py` |
| 3.3 Fly brain | Spiking (LIF) brain and rate brain | `scripts/lif_numpy.py`, `scripts/rate_brain.py` |
| 3.3 Fly brain | Checks: vs Brian2, input response, speed | `scripts/validate_lif.py`, `scripts/spike_test.py`, `scripts/brain_speedtest.py` |
| 3.3 Decoder | PCA decoder; spike decoder copies rate decoder (`--match`) | `scripts/calibrate_decoder.py` -> `configs/decoder_*.json` |
| 3.3 Decoder | 6-action controllability check | `scripts/control_test.py` |
| 3.4 Messages | Message channel (drop chance p, one-decision delay, average + count) | `envs/goal_env.py` (`_send`) |
| 3.5 Learning | Encoder -> brain -> decoder -> drone, one decision | `envs/brain_env.py` (`step`) |
| 3.5 Learning | MAPPO / IPPO training (`--brain`, `--messages`, `--ippo`, `--wiring`, `--seed`) | `train/mappo.py` |
| 3.5 Learning | Actor and critic networks | `train/networks.py` |
| 3.6 Baselines | B2 hand-written rule | `baselines/pid_rule.py` |
| 4 Experiments | Evaluation, lost-message test (`--drop_p`), crash types | `train/evaluate.py` |
| 4.2 RQ4 | Random-wiring brain | `scripts/shuffle_wiring.py` |
| 4.3 Process | Week-by-week log, results tables and decisions | `docs/week1.md` to `docs/week5.md` |
| Demo | Self-contained 3-part demo (data embedded) | `demo/fly_brain_demo.py` |

## Credits

- Schlegel et al. (2024), Nature: FlyWire cell type annotations
- Shiu et al. (2024), Nature: Drosophila brain model
- Dorkenwald et al. (2024), Nature: FlyWire connectome
- Panerati et al. (2021), IROS: gym-pybullet-drones
- AI use: Claude (Anthropic) used for code walkthroughs (explaining & suggesting code part by part), reviewing code/results and feedback on my planning. In weeks 3-5 it also wrote some code and docs directly (e.g. decoder fix, random-wiring scrip), which I reviewed and edited.

## Progress

- [Week 1: setup and speed test](docs/week1.md)
- [Week 2: environment + baselines](docs/week2.md)
- [Week 3: fly brain pipeline + first brain results](docs/week3.md)
- [Week 4: message channel + communication study (B1)](docs/week4.md)
- [Week 5: brain runs, brain + messages, random-wiring control](docs/week5.md)
