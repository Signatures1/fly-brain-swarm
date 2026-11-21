# fly-brain-swarm

COMP 4900I project: a fixed fruit-fly brain model (Shiu et al.) controls a small drone swarm. Each drone: learned encoder -> fixed brain -> fixed decoder (calibrated once), trained with MAPPO (CTDE). Drones share learned messages (4 values from the encoder; receivers get the average of arrived messages + how many arrived, with random message drops). The full communication + message-drop study is done first with the MAPPO + MLP baseline, then the brain is swapped in.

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

## Credits

- Schlegel et al. (2024), Nature: FlyWire cell type annotations
- Shiu et al. (2024), Nature: Drosophila brain model
- Dorkenwald et al. (2024), Nature: FlyWire connectome
- Panerati et al. (2021), IROS: gym-pybullet-drones
- AI use: Claude (Anthropic) used for code walkthroughs (explaining & suggesting code part by part), reviewing code/results and feedback on my planning. In week 3 it also wrote some code and docs directly (decoder fix, week 3 draft), which I reviewed and edited.

## Progress

- [Week 1: setup and speed test](docs/week1.md)
- [Week 2: environment + baselines](docs/week2.md)
- [Week 3: fly brain pipeline + first brain results](docs/week3.md)
- [Week 4: message channel + communication study (B1)](docs/week4.md)