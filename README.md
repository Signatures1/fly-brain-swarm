# fly-brain-swarm
COMP 4900I project: a fixed fruit-fly brain model (Shiu et al.) controls a small drone swarm through a learned encoder/decoder and learned communication, trained with MAPPO (CTDE).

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

### 3. Fly brain model (Shiu et al., Brian2)
    git clone --depth 1 https://github.com/philshiu/Drosophila_brain_model.git external/Drosophila_brain_model
    pip install brian2 pandas pyarrow joblib
    # test: run the example notebook in external/Drosophila_brain_model

### 4. RL libraries
    pip install torch

### Quick install (alternative to the pip lines in steps 2–4)
After step 1 and both git clones:

    pip install -e external/gym-pybullet-drones --no-deps
    pip install -r requirements.txt

## Credits
- Shiu et al. (2024), Nature: Drosophila brain model
- Dorkenwald et al. (2024), Nature: FlyWire connectome
- Panerati et al. (2021), IROS: gym-pybullet-drones
- AI use: Claude (Anthropic) assisted with coding/engineering & some parts of planning

## Progress
- [Week 1: setup and speed test](docs/week1.md)
- [Week 2: environment + baselines](docs/week2.md)