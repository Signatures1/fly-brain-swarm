"""
Week 1 speed test: how big can the fly-brain subcircuit be?
Runs the brain like the drone loop will (2 brains, paused every control step)
& estimates the time for one 20 s training episode. Target (week 1): under ~60 s per episode;
replaced in week 3 by a budget from the total training steps.
"""
import sys                                   
import time 
import argparse                                     
from pathlib import Path                                
import numpy as np                                      

ROOT = Path(__file__).resolve().parents[1]              #project root folder (fly-brain-swarm)
sys.path.insert(0, str(ROOT / "scripts"))               #lets python find files in scripts/

from build_subcircuit import build, load_connectome, SEEDS_SUGAR    #file 1: make/load subcircuits + the placeholder inputs
from lif_numpy import FlyBrainLIF                                   #file 2: the fast brain simulator

CTRL_HZ = 48                    #drone control steps per second
STEP_MS = 1000 / CTRL_HZ        #one control step in ms (~20)
EPISODE_S = 20                  #episode length (s)
N_DRONES = 2                    #one brain per drone
RATE_HZ = 150.0                 #input rate in Hz (same default as Shiu et al.)

def time_numpy(folder, seeds, brain_s=1.0):
    """Time the NumPy brain on one subcircuit, stepped like the drone loop.

    Args:
        folder: subcircuit folder (from build_subcircuit)
        seeds: FlyWire IDs of the input neurons
        brain_s: how many seconds of brain time to run for the measurement

    Returns:
        setup: seconds to load the subcircuit (once per run)
        per_s: wall seconds per 1 s of brain time (both drones together)
        episode: estimated wall seconds for one 20 s episode
    """
    t0 = time.time()                                    #start timer for setup
    brain = FlyBrainLIF(folder, n_brains=N_DRONES)      #load subcircuit, one brain per drone
    brain.set_inputs(seeds)                             #tell brains which neurons are inputs
    setup = time.time() - t0                            #how long loading took (once per run)

    rates = np.full((N_DRONES, len(seeds)), RATE_HZ)    #input rate for every input neuron, shape (2 drones, 21 inputs)
    t0 = time.time()                                    #start timer for simulation
    for _ in range(int(brain_s * CTRL_HZ)):             #48 control steps = 1 s of brain time
        brain.run(STEP_MS, rates)                       #run both brains for one control step (~20 ms)
    per_s = (time.time() - t0) / brain_s                #wall time for 1 s of brain time (divide in case brain_s isn't 1)
    return setup, per_s, per_s * EPISODE_S              #episode = 20 s (both brains run together -> x20)

if __name__ == "__main__":
    """Why these sizes (1000, 2000, 5000):
    - full brain (~127k neurons, 630 data) in Brian2 = ~16 min per episode, way too slow
    - 1000 neurons in numpy = ~43 s per episode
    - 2000 & 5000 to see where it crosses the week 1 60 s budget
    - 10000 skipped: time grows with size => over budget anyway
    """
    parser = argparse.ArgumentParser(description="time the numpy brain at different subcircuit sizes")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 5000])  #subcircuit sizes to test
    args = parser.parse_args()

    df_comp, df_con = load_connectome("630")                               #630 data: SEEDS_SUGAR ids are from this version
    for size in args.sizes:                                                #sizes to test
        folder, n, m = build(size, SEEDS_SUGAR, df_comp, df_con)           #make this size's subcircuit
        setup, per_s, episode = time_numpy(folder, SEEDS_SUGAR)            #time it like the drone loop
        print(f"{n} neurons, {m} connections: episode ~{episode:.1f} s", "OK" if episode < 60 else "too slow")