"""
Week 3 step 2 part 3: do the output DNs spike when the inputs are driven?
Runs io_n2000 for 1 s in 4 cases (no input, all, left only, right only)
& prints the firing rate of the left & right output DNs.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]              #project root folder (fly-brain-swarm)
sys.path.insert(0, str(ROOT / "scripts"))               #lets python find files in scripts/

from lif_numpy import FlyBrainLIF                       #the fast brain simulator

FOLDER = ROOT / "data" / "subcircuits" / "io_n2000"     #subcircuit from build_subcircuit.py
RATE_HZ = 150.0                                         #input rate (same default as Shiu et al.)
RUN_MS = 1000.0                                         #1 s of brain time per case

def all_rates(brain, rates):
    """Run the brain once for 1 s & return the firing rate of every neuron.

    Args:
        brain: FlyBrainLIF with inputs already set
        rates: input rate for every input neuron, shape (n_inputs,)

    Returns:
        firing rate (Hz) of every neuron, shape (n_neurons,)
    """
    brain.reset()                                       #fresh start for every case
    counts = brain.run(RUN_MS, rates[None, :])          #spike counts, shape (1 brain, n neurons)
    return counts[0] / (RUN_MS / 1000)                  #spikes -> Hz

if __name__ == "__main__":
    with open(ROOT / "configs" / "neurons.json") as f:
        io = json.load(f)

    groups = list(io["inputs"].keys())                                  #16 input groups, ex: OCG01a_left
    inputs = [i for g in groups for i in io["inputs"][g]]               #flat list of input IDs
    is_left = np.array([("left" in g) for g in groups for _ in io["inputs"][g]])   #True for left-side inputs

    brain = FlyBrainLIF(FOLDER, n_brains=1)
    brain.set_inputs(inputs)
    out_left = np.array([brain.flyid2i[o] for o in io["outputs"]["left"]])    #left DNs as subcircuit indices
    out_right = np.array([brain.flyid2i[o] for o in io["outputs"]["right"]])  #right DNs as subcircuit indices

    cases = {
        "no input": np.zeros(len(inputs)),
        "all inputs": np.full(len(inputs), RATE_HZ),
        "left only": np.where(is_left, RATE_HZ, 0.0),
        "right only": np.where(~is_left, RATE_HZ, 0.0),
    }
    for name, rates in cases.items():
        hz = all_rates(brain, rates)                                    #one run per case
        l, r = hz[out_left], hz[out_right]                              #left & right DNs from the same run
        print(f"{name:>10}: left DNs {l.mean():6.1f} Hz ({(l > 0).sum():>2}/16 active) | "
              f"right DNs {r.mean():6.1f} Hz ({(r > 0).sum():>2}/16 active)")