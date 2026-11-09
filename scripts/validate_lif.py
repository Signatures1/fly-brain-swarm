"""
Week 3 step 3: does lif_numpy match the original Brian2 model, & how fast is it?
Runs io_n2000 for 5 s with all inputs at 150 Hz in Brian2, lif_numpy (dt 0.2 ms) & the rate brain (dt 1 ms),
then compares the firing rate of every non-input neuron & of the output DNs.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                              
sys.path.insert(0, str(ROOT / "scripts"))                               #files in scripts/
sys.path.insert(0, str(ROOT / "external" / "Drosophila_brain_model"))   #model.py (Brian2)

from lif_numpy import FlyBrainLIF
from rate_brain import FlyBrainRate                                     

FOLDER = ROOT / "data" / "subcircuits" / "io_n2000"     #subcircuit from build_subcircuit.py
RUN_S = 5.0                                             #brain time per run (longer = less random noise)
RATE_HZ = 150.0                                         #input rate (Brian2 default r_poi is also 150 Hz)

def rates_brian2(inputs):
    """Run the original Brian2 model & return the firing rate of every neuron.

    Args:
        inputs: FlyWire IDs of the input neurons

    Returns:
        rates: firing rate (Hz) per neuron, shape (n_neurons,)
        wall: wall seconds for the run
    """
    from brian2 import Network, ms                          #only imported here so numpy runs don't need brian2
    from model import create_model, poi, default_params     #Shiu et al. code

    params = dict(default_params)                           #copy default settings 
    neu, syn, mon = create_model(FOLDER / "completeness.csv", FOLDER / "connectivity.parquet", params)  #neurons, synapses, spike recorder
    flyid2i = {f: i for i, f in enumerate(pd.read_csv(FOLDER / "completeness.csv", index_col=0).index)} #FlyWire ID -> subcircuit index
    pois, neu = poi(neu, [flyid2i[i] for i in inputs], [], params)      #150 Hz poisson input on every input neuron
    net = Network(neu, syn, mon, *pois)                     #combine all into a network

    t0 = time.time()                                        #start timer
    net.run(RUN_S * 1000 * ms)                              #run 5 s of brain time
    wall = time.time() - t0                                 #how long it actually took

    return np.array(mon.count) / RUN_S, wall                #spikes -> Hz

def rates_numpy(inputs, dt):
    """Run lif_numpy & return the firing rate of every neuron.

    Args:
        inputs: FlyWire IDs of the input neurons
        dt: time step in ms

    Returns:
        rates: firing rate (Hz) per neuron, shape (n_neurons,)
        wall: wall seconds for the run
    """
    brain = FlyBrainLIF(FOLDER, n_brains=1, dt=dt)      #one brain, given time step
    brain.set_inputs(inputs)                            #tell brain which neurons are inputs
    brain.reset()                                       #fresh start (all neurons at rest)
    rates = np.full((1, len(inputs)), RATE_HZ)          #150 Hz on every input, shape (1 brain, 16 inputs)

    t0 = time.time()                                    #start timer
    counts = brain.run(RUN_S * 1000, rates)             #run 5 s of brain time (in ms), returns spike counts
    wall = time.time() - t0                             #how long it really took

    return counts[0] / RUN_S, wall                      #spikes -> Hz

def rates_rate(inputs, dt=1.0):
    """Run the rate brain & return the firing rate of every neuron.

    Args:
        inputs: FlyWire IDs of the input neurons
        dt: time step in ms

    Returns:
        rates: firing rate (Hz) per neuron, shape (n_neurons,)
        wall: wall seconds for the run
    """
    brain = FlyBrainRate(FOLDER, n_brains=1, dt=dt)                     #one brain, given time step
    brain.set_inputs(inputs)                                            #tell it which neurons are inputs
    rates = np.full((1, len(inputs)), RATE_HZ)                          #150 Hz on every input

    t0 = time.time()                                                    #start timer
    counts = brain.run(RUN_S * 1000, rates)                             #run 5 s of brain time
    wall = time.time() - t0                                             #how long it actually took

    return counts[0] / RUN_S, wall                                      #expected spikes -> Hz

if __name__ == "__main__":
    with open(ROOT / "configs" / "neurons.json") as f:
        io = json.load(f)                                               #chosen inputs/outputs (select_neurons.py)
    inputs = [i for ids in io["inputs"].values() for i in ids]          #all 16 input groups -> one list
    outputs = io["outputs"]["left"] + io["outputs"]["right"]            #16 left + 16 right DNs
    ids = pd.read_csv(FOLDER / "completeness.csv", index_col=0).index   #FlyWire IDs in subcircuit order
    out_idx = np.array([list(ids).index(o) for o in outputs])           #output DNs as subcircuit indices
    in_idx = np.array([list(ids).index(i) for i in inputs])             #input neurons as subcircuit indices
    other = np.ones(len(ids), dtype=bool)
    other[in_idx] = False                                               #True = not an input (inputs are fixed at 150 Hz, would inflate r)

    runs = {"brian2": rates_brian2(inputs),                             #original model (reference)
            "numpy dt0.2": rates_numpy(inputs, 0.2),                    #our brain, 2x bigger step (~2x faster)
            "rate dt1": rates_rate(inputs, 1.0)}                        #rate brain (no spikes, dt 1 ms = 5x bigger than dt 0.2)
    ref = runs["brian2"][0]                                             #brian2 rates, everything gets compared to this

    #r = correlation (inputs left out): 1 = same pattern of rates as brian2, 0 = no relation
    print(f"{'run':>12} {'mean Hz':>8} {'active':>7} {'DN mean Hz':>11} {'r vs brian2':>12} {'DN r':>6} {'s per brain-s':>14}")
    for name, (r, wall) in runs.items():
        corr = np.corrcoef(r[other], ref[other])[0, 1]                  #how similar every non-input neurons rate is to brian2
        dn_corr = np.corrcoef(r[out_idx], ref[out_idx])[0, 1]           #same, only the output DNs
        print(f"{name:>12} {r[other].mean():>8.2f} {(r[other] > 0).sum():>7} {r[out_idx].mean():>11.1f} "
              f"{corr:>12.3f} {dn_corr:>6.3f} {wall / RUN_S:>14.2f}")   #mean rate, active neurons, DN rate, match, speed